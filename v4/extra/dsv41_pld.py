# SPDX-License-Identifier: Apache-2.0
"""Prompt-Lookup / Suffix-Automaton Hybrid Speculator & Rate-Aware Smart-Gate
for DeepSeek-V4.1-Flash-1214.

Opt-in via VLLM_DSV41_PLD_HYBRID=1 (default 0 = completely OFF, byte-identical to v3).
Combines:
  1. Prompt-only native C++17 n-gram index (_dsv41_pld.so, <5 us query on 100K-512K prompts,
     built once per request at add_request, zero decode-time mutation).
  2. Live-TP4-calibrated Rate-Aware Smart-Gate + Proven-Streak Ramp (default K in {16, 32}):
     - Restricted strictly to B=1 pure-decode steps with prompt_len >= 128, non-structured
       output, and no manual vllm_xargs.spec_k override.
     - Cold entry requires >= entry_min_n (default 14; +8 when request non-PLD speed is
       already >= 0.77 tok/ms) matched tokens across consec_hits (default 2) consecutive
       steps, and avail >= 16 continuation tokens.
     - Cold wide probe ALWAYS starts at the smallest wide tier (K=16, never jumping cold
       to K=32). Escalation to K=32 requires a proven rate-beating wide win.
     - On a cold wide probe failure (short-span workload such as json_tf/fix_text/edit_data),
       req.entry_n escalates (+18 up to 60) with escalating cooldown (12, 32, 96). Normal
       exits after a proven copy streak only apply a brief exit cooldown (2) without
       penalizing req.entry_n.
  3. Zero-host-sync GPU prompt-window matcher (default 64K direct GPU scan covering all
     long coding-agent sessions with zero CPU hint lag, plus C++ hint window for >64K).
"""
from __future__ import annotations

import collections
import ctypes
import os
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np


# Measured live TP4 BYPASS_DSPARK=0 step latency anchors (ms) on 4x A100
_LIVE_TP4_MS_BY_K: dict[int, float] = {
    0: 7.45,
    1: 8.15,
    2: 8.48,
    3: 8.80,
    4: 9.12,
    5: 9.42,
    6: 9.80,
    7: 10.16,
    8: 10.81,
    9: 11.19,
    12: 13.15,
    16: 15.10,
    24: 17.20,
    32: 19.05,
}


def est_tp4_step_ms(k: int) -> float:
    """Piecewise-linear live TP4 step latency model (ms) for draft width k."""
    ki = int(k)
    if ki in _LIVE_TP4_MS_BY_K:
        return _LIVE_TP4_MS_BY_K[ki]
    if ki <= 0:
        return 7.45
    if ki <= 9:
        return 7.45 + 0.415 * ki
    if ki <= 16:
        return 11.19 + (15.10 - 11.19) * (ki - 9) / 7.0
    if ki <= 24:
        return 15.10 + (17.20 - 15.10) * (ki - 16) / 8.0
    return 17.20 + (19.05 - 17.20) * (ki - 24) / 8.0


def pld_hybrid_enabled() -> bool:
    return os.environ.get("VLLM_DSV41_PLD_HYBRID", "0").strip().lower() in (
        "1",
        "true",
        "on",
        "yes",
    )


def pld_bypass_dspark_enabled() -> bool:
    return os.environ.get("VLLM_DSV41_PLD_BYPASS_DSPARK", "0").strip().lower() in (
        "1",
        "true",
        "on",
        "yes",
    )


def pld_dspark_max_k(default_spec_k: int) -> int:
    """Upper cap on DSpark's own neural draft block length when PLD hybrid is active."""
    raw = os.environ.get("VLLM_DSV41_DSPARK_MAX_K", "").strip()
    if raw:
        v = int(raw)
        if v > 0:
            return min(v, default_spec_k)
    if pld_hybrid_enabled():
        ext_k = int(os.environ.get("VLLM_DSV41_EXT_K", "9") or 9)
        return min(max(5, ext_k), default_spec_k)
    return default_spec_k


def pld_discrete_widths(max_k: int | None = None) -> tuple[int, ...]:
    """Discrete B=1 verify widths (number of draft tokens k) available to PLD."""
    raw = os.environ.get("VLLM_DSV41_PLD_WIDTHS", "16,32").strip()
    cap = (
        int(max_k)
        if max_k is not None
        else int(os.environ.get("VLLM_DSV41_PLD_MAX_K", "32") or 32)
    )
    out: list[int] = []
    for tok in raw.split(","):
        tok = tok.strip()
        if not tok:
            continue
        v = int(tok)
        if 1 <= v <= cap:
            out.append(v)
    return tuple(sorted(set(out)))


def _parse_int_tuple(env_val: str, default: tuple[int, ...]) -> tuple[int, ...]:
    raw = env_val.strip()
    if not raw:
        return default
    out = []
    for part in raw.split(","):
        part = part.strip()
        if part:
            out.append(max(0, int(part)))
    return tuple(out) if out else default


# =============================================================================
# 1. Native C++17 Prompt-Only Index Wrapper (_dsv41_pld.so + pure-Python fallback)
# =============================================================================
_CLIB: ctypes.CDLL | None = None
_CLIB_TRIED = False


def _load_clib() -> ctypes.CDLL | None:
    global _CLIB, _CLIB_TRIED
    if _CLIB_TRIED:
        return _CLIB
    _CLIB_TRIED = True
    if os.environ.get("VLLM_DSV41_PLD_FORCE_PY", "0") == "1":
        return None
    candidates = [
        os.environ.get("VLLM_DSV41_PLD_LIB", "").strip(),
        "/pld/_dsv41_pld.so",
        os.path.join(os.path.dirname(os.path.abspath(__file__)), "_dsv41_pld.so"),
    ]
    for path in candidates:
        if not path or not os.path.exists(path):
            continue
        try:
            lib = ctypes.CDLL(path)
            lib.pld_index_create.argtypes = [
                ctypes.POINTER(ctypes.c_int32),
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_int32,
            ]
            lib.pld_index_create.restype = ctypes.c_void_p
            lib.pld_index_destroy.argtypes = [ctypes.c_void_p]
            lib.pld_index_destroy.restype = None
            lib.pld_index_prompt_len.argtypes = [ctypes.c_void_p]
            lib.pld_index_prompt_len.restype = ctypes.c_int32
            lib.pld_index_query.argtypes = [
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_int32),
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.POINTER(ctypes.c_int32),
                ctypes.POINTER(ctypes.c_int32),
                ctypes.POINTER(ctypes.c_int32),
            ]
            lib.pld_index_query.restype = ctypes.c_int32
            _CLIB = lib
            return lib
        except OSError:
            continue
    return None


class PromptLookupIndex:
    """Immutable per-request prompt-only suffix matcher (longest-suffix-first, recency-biased)."""

    __slots__ = (
        "_lib",
        "_handle",
        "_py_tokens",
        "_py_index",
        "prompt_len",
        "index_n",
        "max_n",
        "max_probe",
        "_draft_buf",
    )

    def __init__(
        self,
        prompt_tokens: Sequence[int] | np.ndarray,
        *,
        index_n: int = 5,
        max_n: int = 64,
        max_probe: int = 32,
    ) -> None:
        arr = np.ascontiguousarray(prompt_tokens, dtype=np.int32)
        self.prompt_len = int(arr.shape[0])
        self.index_n = max(3, min(int(index_n), 8))
        self.max_n = max(self.index_n, min(int(max_n), 128))
        self.max_probe = max(4, int(max_probe))
        self._lib = _load_clib()
        self._handle: int | None = None
        self._py_tokens: np.ndarray | None = None
        self._py_index: dict[tuple[int, ...], list[int]] | None = None
        self._draft_buf = np.empty(64, dtype=np.int32)

        if self.prompt_len <= self.index_n:
            return

        if self._lib is not None:
            ptr = arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))
            self._handle = self._lib.pld_index_create(
                ptr, self.prompt_len, self.index_n, self.max_n, self.max_probe
            )
        else:
            self._py_tokens = arr
            tbl: dict[tuple[int, ...], list[int]] = collections.defaultdict(list)
            n = self.index_n
            toks = arr.tolist()
            for j in range(n - 1, self.prompt_len - 1):
                key = tuple(toks[j - n + 1 : j + 1])
                if all(x >= 0 for x in key):
                    tbl[key].append(j)
            self._py_index = tbl

    @property
    def using_native(self) -> bool:
        return self._handle is not None and self._lib is not None

    def close(self) -> None:
        if self._handle is not None and self._lib is not None:
            self._lib.pld_index_destroy(self._handle)
            self._handle = None
        self._py_tokens = None
        self._py_index = None

    def __del__(self) -> None:
        self.close()

    def query(
        self,
        query_tail: Sequence[int] | np.ndarray,
        *,
        min_n: int = 5,
        max_k: int = 32,
    ) -> tuple[int, int, int, list[int]]:
        """Query trailing context tokens against the prompt.

        Returns:
            (match_len, match_end_pos, avail_len, draft_tokens)
            where match_len == 0 means no match >= min_n.
        """
        eff_min = max(int(min_n), self.index_n)
        qlen = len(query_tail)
        if qlen < eff_min or self.prompt_len <= self.index_n:
            return 0, -1, 0, []

        if self._handle is not None and self._lib is not None:
            if qlen > self.max_n:
                q_arr = np.ascontiguousarray(query_tail[-self.max_n :], dtype=np.int32)
            else:
                q_arr = np.ascontiguousarray(query_tail, dtype=np.int32)
            if max_k > self._draft_buf.shape[0]:
                self._draft_buf = np.empty(max_k, dtype=np.int32)
            out_pos = ctypes.c_int32(-1)
            out_avail = ctypes.c_int32(0)
            ml = int(
                self._lib.pld_index_query(
                    self._handle,
                    q_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                    int(q_arr.shape[0]),
                    eff_min,
                    int(max_k),
                    ctypes.byref(out_pos),
                    ctypes.byref(out_avail),
                    self._draft_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                )
            )
            if ml < eff_min or out_pos.value < 0:
                return 0, -1, 0, []
            copy_k = min(int(max_k), int(out_avail.value))
            return ml, int(out_pos.value), int(out_avail.value), self._draft_buf[:copy_k].tolist()

        if self._py_tokens is None or self._py_index is None:
            return 0, -1, 0, []

        n = self.index_n
        qt = [int(x) for x in (query_tail[-self.max_n :] if qlen > self.max_n else query_tail)]
        q_n = len(qt)
        key = tuple(qt[q_n - n : q_n])
        if any(x < 0 for x in key):
            return 0, -1, 0, []
        cands = self._py_index.get(key)
        if not cands:
            return 0, -1, 0, []

        toks = self._py_tokens
        best_len = 0
        best_j = -1
        probes = 0
        q_end = q_n - 1
        for j in reversed(cands):
            probes += 1
            if probes > self.max_probe:
                break
            L = n
            lim = min(self.max_n, j + 1, q_n)
            while L < lim and int(toks[j - L]) == qt[q_end - L] and int(toks[j - L]) >= 0:
                L += 1
            if L > best_len:
                best_len = L
                best_j = j
                if L >= self.max_n:
                    break

        if best_len < eff_min or best_j < 0:
            return 0, -1, 0, []
        avail = max(0, self.prompt_len - 1 - best_j)
        copy_k = min(int(max_k), avail)
        draft = toks[best_j + 1 : best_j + 1 + copy_k].tolist()
        return best_len, best_j, avail, draft


# =============================================================================
# 2. Scheduler-Side Rate-Aware Smart-Gate & Proven-Streak Controller
# =============================================================================
@dataclass
class _ReqPLDState:
    index: PromptLookupIndex | None
    prompt_len: int
    entry_n: int = 14
    nonpld_rate: float = 0.55  # EMA tok/ms observed on non-PLD DSpark steps
    nonpld_obs: int = 0
    consec_hits: int = 0
    cooldown: int = 0
    cold_fails: int = 0
    streak: int = 0
    wide_wins: int = 0
    last_k: int = 0
    last_match_pos: int = -1
    active_k: int = 0  # >0 when PLD selected a verify width > dspark_max_k


class PLDSmartController:
    """Rate-aware Smart-Gate + Proven-Streak Width Ramp for FixedHistoryPolicy.

    Only activates on B=1 pure decode steps for requests with prompt_len >= min_prompt_len,
    non-structured output, and no explicit vllm_xargs.spec_k.
    """

    def __init__(
        self,
        *,
        dspark_max_k: int = 9,
        max_k: int = 32,
        discrete_widths: Sequence[int] | None = None,
        min_prompt_len: int | None = None,
        min_n: int | None = None,
        entry_min_n: int | None = None,
        entry_step_n: int | None = None,
        entry_max_n: int | None = None,
        max_n: int | None = None,
        min_avail: int | None = None,
        consec_hits: int | None = None,
        rate_margin: float | None = None,
        min_rate_tok_ms: float | None = None,
        min_acc_abs: int | None = None,
        high_rate_thr: float | None = None,
        high_rate_extra_n: int | None = None,
        cold_cooldowns: Sequence[int] | None = None,
        exit_cooldown: int | None = None,
    ) -> None:
        self.dspark_max_k = int(dspark_max_k)
        self.max_k = int(max_k)
        self.min_prompt_len = (
            int(min_prompt_len)
            if min_prompt_len is not None
            else int(os.environ.get("VLLM_DSV41_PLD_MIN_PROMPT_LEN", "128") or 128)
        )
        # cont_min_n (used once streak >= 1)
        self.min_n = (
            int(min_n)
            if min_n is not None
            else int(os.environ.get("VLLM_DSV41_PLD_MIN_N", "6") or 6)
        )
        # Cold-entry minimum suffix match length before widening past dspark_max_k
        self.entry_min_n = (
            int(entry_min_n)
            if entry_min_n is not None
            else int(os.environ.get("VLLM_DSV41_PLD_ENTRY_MIN_N", "18") or 18)
        )
        self.entry_step_n = (
            int(entry_step_n)
            if entry_step_n is not None
            else int(os.environ.get("VLLM_DSV41_PLD_ENTRY_STEP_N", "18") or 18)
        )
        self.entry_max_n = (
            int(entry_max_n)
            if entry_max_n is not None
            else int(os.environ.get("VLLM_DSV41_PLD_ENTRY_MAX_N", "60") or 60)
        )
        self.max_n = (
            int(max_n)
            if max_n is not None
            else int(os.environ.get("VLLM_DSV41_PLD_MAX_N", "64") or 64)
        )
        self.min_avail = (
            int(min_avail)
            if min_avail is not None
            else int(os.environ.get("VLLM_DSV41_PLD_MIN_AVAIL", "16") or 16)
        )
        self.consec_hits = (
            int(consec_hits)
            if consec_hits is not None
            else int(os.environ.get("VLLM_DSV41_PLD_CONSEC_HITS", "2") or 2)
        )
        self.rate_margin = (
            float(rate_margin)
            if rate_margin is not None
            else float(os.environ.get("VLLM_DSV41_PLD_RATE_MARGIN", "1.08") or 1.08)
        )
        self.min_rate_tok_ms = (
            float(min_rate_tok_ms)
            if min_rate_tok_ms is not None
            else float(os.environ.get("VLLM_DSV41_PLD_MIN_RATE", "0.68") or 0.68)
        )
        self.min_acc_abs = (
            int(min_acc_abs)
            if min_acc_abs is not None
            else int(os.environ.get("VLLM_DSV41_PLD_MIN_ACC_ABS", "12") or 12)
        )
        self.high_rate_thr = (
            float(high_rate_thr)
            if high_rate_thr is not None
            else float(os.environ.get("VLLM_DSV41_PLD_HIGH_RATE_THR", "0.77") or 0.77)
        )
        self.high_rate_extra_n = (
            int(high_rate_extra_n)
            if high_rate_extra_n is not None
            else int(os.environ.get("VLLM_DSV41_PLD_HIGH_RATE_EXTRA_N", "14") or 14)
        )
        self.cold_cooldowns = (
            tuple(max(0, int(x)) for x in cold_cooldowns)
            if cold_cooldowns is not None
            else _parse_int_tuple(
                os.environ.get("VLLM_DSV41_PLD_COLD_CD", "12,32,96"),
                (12, 32, 96),
            )
        )
        self.exit_cooldown = (
            int(exit_cooldown)
            if exit_cooldown is not None
            else int(os.environ.get("VLLM_DSV41_PLD_EXIT_CD", "2") or 2)
        )
        raw_w = (
            tuple(sorted(set(int(w) for w in discrete_widths if 1 <= int(w) <= self.max_k)))
            if discrete_widths is not None
            else pld_discrete_widths(self.max_k)
        )
        # Only keep PLD widths strictly above dspark_max_k so draft_budget > dspark_max_k
        # is an unambiguous zero-RPC signal to GPUModelRunner/DSparkSpeculator!
        self.pld_widths = tuple(w for w in raw_w if w > self.dspark_max_k)
        self.reqs: dict[str, _ReqPLDState] = {}
        self.steps_triggered = 0
        self.steps_hit = 0

    def ensure_request(self, req_id: str, prompt_token_ids: Sequence[int] | None) -> _ReqPLDState:
        st = self.reqs.get(req_id)
        if st is not None:
            return st
        if prompt_token_ids is None:
            st = _ReqPLDState(index=None, prompt_len=0, entry_n=self.entry_min_n)
            self.reqs[req_id] = st
            return st
        plen = len(prompt_token_ids)
        if plen >= self.min_prompt_len:
            idx = PromptLookupIndex(
                prompt_token_ids,
                index_n=min(self.min_n, 5),
                max_n=self.max_n,
                max_probe=32,
            )
            st = _ReqPLDState(index=idx, prompt_len=plen, entry_n=self.entry_min_n)
        else:
            st = _ReqPLDState(index=None, prompt_len=plen, entry_n=self.entry_min_n)
        self.reqs[req_id] = st
        return st

    def remove_request(self, req_id: str) -> None:
        st = self.reqs.pop(req_id, None)
        if st is not None and st.index is not None:
            st.index.close()

    def prune_requests(self, active_req_ids: set[str]) -> None:
        stale = [rid for rid in self.reqs if rid not in active_req_ids]
        for rid in stale:
            self.remove_request(rid)

    def _select_width(
        self,
        avail: int,
        st: _ReqPLDState,
        graph_ok_fn=None,
    ) -> int:
        if not self.pld_widths or avail < self.min_avail:
            return 0
        # Proven-streak width ramp: NEVER jump cold to K=32 on streak==0.
        # Cold entry always probes the smallest wide tier (e.g., K=16), then escalates
        # through pld_widths (e.g., 16 -> 32) once a rate-beating wide win is proven.
        tier_idx = min(st.streak, len(self.pld_widths) - 1)
        target_k = self.pld_widths[tier_idx]

        cap = min(target_k, avail, self.max_k)
        chosen = 0
        for w in self.pld_widths:
            if w <= cap and (graph_ok_fn is None or graph_ok_fn(w)):
                chosen = w
        return chosen

    def evaluate_b1(
        self,
        req_id: str,
        prompt_token_ids: Sequence[int] | None,
        output_token_ids: Sequence[int] | None,
        *,
        graph_ok_fn=None,
    ) -> int:
        """Evaluate whether a B=1 decode request should use a PLD width (> dspark_max_k).
        Returns chosen PLD k (> dspark_max_k), or 0 to stay on live v3 DSpark."""
        st = self.ensure_request(req_id, prompt_token_ids)
        st.active_k = 0
        if st.index is None or st.prompt_len < self.min_prompt_len or not self.pld_widths:
            return 0
        if st.cooldown > 0:
            st.cooldown -= 1
            st.consec_hits = 0
            return 0
        if output_token_ids is None or len(output_token_ids) == 0:
            return 0

        if st.streak > 0:
            eff_n = self.min_n
        else:
            eff_n = st.entry_n
            if (
                self.high_rate_thr > 0.0
                and st.nonpld_obs >= 3
                and st.nonpld_rate >= self.high_rate_thr
            ):
                eff_n = min(self.entry_max_n, eff_n + self.high_rate_extra_n)

        # Build trailing window [prompt tail + output tail] up to max_n tokens
        out_len = len(output_token_ids)
        if out_len >= self.max_n:
            tail = output_token_ids[-self.max_n :]
        elif prompt_token_ids is not None:
            need_p = self.max_n - out_len
            tail = list(prompt_token_ids[-need_p:]) + list(output_token_ids)
        else:
            tail = output_token_ids

        ml, mpos, avail, _ = st.index.query(tail, min_n=eff_n, max_k=self.max_k)
        if ml < eff_n or avail < self.min_avail:
            st.consec_hits = 0
            if st.streak > 0:
                st.streak = 0
            st.last_match_pos = -1
            return 0

        st.consec_hits += 1
        if st.streak == 0 and st.consec_hits < self.consec_hits:
            return 0

        k_pld = self._select_width(avail, st, graph_ok_fn=graph_ok_fn)
        if k_pld <= self.dspark_max_k:
            return 0

        st.active_k = k_pld
        st.last_match_pos = mpos
        self.steps_triggered += 1
        return k_pld

    def observe_feedback(self, req_id: str, drafted: int, accepted: int) -> bool:
        """Observe verification feedback.

        Returns True iff this step was a wide PLD step (drafted > dspark_max_k) so
        FixedHistoryPolicy isolates it from DSpark's ext_r/ext_s and 1..5 cost model.
        On non-PLD steps (drafted <= dspark_max_k), updates the per-request non-PLD
        throughput EMA and returns False so DSpark policy runs completely unchanged.
        """
        st = self.reqs.get(req_id)
        if st is None:
            return False
        d = int(drafted)
        acc = max(0, min(int(accepted), d))
        rate = (1.0 + acc) / max(1e-6, est_tp4_step_ms(d))

        if d <= self.dspark_max_k:
            if st.nonpld_obs == 0:
                st.nonpld_rate = rate
            else:
                st.nonpld_rate = 0.80 * st.nonpld_rate + 0.20 * rate
            st.nonpld_obs += 1
            st.streak = 0
            return False

        # Wide PLD step feedback: check empirical rate gain against request's non-PLD EMA!
        self.steps_hit += 1
        was_cold = st.streak == 0
        target_rate = self.rate_margin * max(self.min_rate_tok_ms, st.nonpld_rate)
        is_win = (acc >= self.min_acc_abs) and (rate >= target_rate)
        st.last_k = d
        if is_win:
            st.streak += 1
            st.wide_wins += 1
        else:
            if was_cold:
                # Cold wide probe failed to beat DSpark -> short-span regime!
                # Escalate per-request entry threshold and cooldown.
                st.cold_fails += 1
                st.entry_n = min(self.entry_max_n, st.entry_n + self.entry_step_n)
                cd_idx = min(st.cold_fails - 1, len(self.cold_cooldowns) - 1)
                st.cooldown = self.cold_cooldowns[cd_idx]
            else:
                # Normal end of a proven long copy streak -> brief exit cooldown only.
                st.cooldown = self.exit_cooldown
            st.streak = 0
            st.active_k = 0
        return True

    def draft_budget(self, req_id: str) -> int:
        st = self.reqs.get(req_id)
        if st is None:
            return 0
        return st.active_k


# =============================================================================
# 3. Worker-Side Zero-Host-Sync GPU Prompt-Window Matcher
# =============================================================================
def pld_match_tensor_window(
    all_token_ids,  # torch.Tensor [max_num_reqs, max_model_len] int32
    slot_idx: int,
    total_len_t,  # torch.Tensor [max_num_reqs] int32 (GPU scalar)
    prompt_len: int,
    win_lo: int,
    win_hi: int,
    k_pld: int,
    min_n: int = 6,
    max_n: int = 32,
):
    """Zero-host-sync, TP-deterministic tensor prompt-window suffix matcher.

    Reads the ACTUAL post-verify anchor suffix all_token_ids[slot, total_len-max_n:total_len]
    directly on device (zero host sync!) and searches prompt slice [win_lo, win_hi).
    Finds the longest suffix match >= min_n (breaking ties by most recent position) and
    returns:
        draft_row: torch.Tensor [k_pld] int64 (safe token 0 for masked slots)
        live_k:    torch.Tensor [] int32 (number of valid PLD draft tokens, 0 on miss)
    """
    import torch

    device = all_token_ids.device
    row = all_token_ids[slot_idx]
    win_lo = max(0, int(win_lo))
    win_hi = min(int(prompt_len), int(win_hi))
    wlen = win_hi - win_lo
    eff_min = max(3, int(min_n))
    eff_max = max(eff_min, min(int(max_n), 64))

    if wlen <= eff_min or k_pld <= 0:
        return (
            torch.zeros(k_pld, dtype=torch.int64, device=device),
            torch.zeros((), dtype=torch.int32, device=device),
        )

    # Current sequence length on device (no host sync!)
    tlen = total_len_t[slot_idx].to(torch.int64)
    # Extract suffix [tlen - eff_max .. tlen - 1]
    s_offs = torch.arange(eff_max, dtype=torch.int64, device=device)
    s_pos = tlen - eff_max + s_offs
    s_valid = (s_pos >= 0) & (s_pos < tlen)
    suffix = row[s_pos.clamp(min=0, max=row.shape[0] - 1)]
    suffix = torch.where(s_valid, suffix, torch.full_like(suffix, -2))

    # Candidate match end positions j in [win_lo + eff_min - 1 .. win_hi - 2]
    # (need at least 1 continuation token inside prompt: j + 1 < prompt_len)
    c_start = win_lo + eff_min - 1
    c_end = min(win_hi - 1, prompt_len - 1)  # exclusive upper bound for j
    if c_end <= c_start:
        return (
            torch.zeros(k_pld, dtype=torch.int64, device=device),
            torch.zeros((), dtype=torch.int32, device=device),
        )

    cand_j = torch.arange(c_start, c_end, dtype=torch.int64, device=device)
    num_cands = int(c_end - c_start)

    # Single contiguous copy of the prompt window from UVA/HBM (zero repeated PCIe reads!)
    lo_tok = c_start - (eff_max - 1)
    p_lo = max(0, lo_tok)
    p_hi = min(int(prompt_len), c_end + int(k_pld))
    p_buf = row[p_lo:p_hi].contiguous()
    p_need = int(c_end - p_lo)
    if lo_tok < 0:
        pad_l = torch.full((-lo_tok,), -3, dtype=p_buf.dtype, device=device)
        p_ext = torch.cat([pad_l, p_buf[:p_need]], dim=0)
    else:
        p_ext = p_buf[:p_need]

    # Vectorized 2D suffix match (O(1) kernel launches, no Python loop!)
    # windows[i] = tokens[cand_j[i] - (eff_max - 1) .. cand_j[i]]
    windows = p_ext.unfold(0, eff_max, 1)[:num_cands]  # [num_cands, eff_max]
    suf_invalid = (~s_valid) | (suffix < 0)
    mm = (windows != suffix[None, :]) | suf_invalid[None, :]
    mm_rev = mm.flip(1)  # index 0 = trailing token (r=0)
    has_mm = mm_rev.any(dim=1)
    first_mm = mm_rev.to(torch.int8).argmax(dim=1)
    best_len = torch.where(has_mm, first_mm, torch.full_like(first_mm, eff_max))

    # Pack score = match_len * (prompt_len + 1) + cand_j + 1 so argmax picks
    # longest-suffix-first, breaking ties by largest j (most recent)!
    Lp1 = int(prompt_len) + 1
    scores = torch.where(
        best_len >= eff_min,
        best_len * Lp1 + cand_j + 1,
        torch.zeros_like(cand_j),
    )
    max_score, best_idx = torch.max(scores, dim=0)
    has_match = max_score > 0
    best_j = cand_j[best_idx]

    avail = torch.where(
        has_match,
        (int(prompt_len) - 1 - best_j).clamp(min=0, max=k_pld),
        torch.zeros((), dtype=torch.int64, device=device),
    )
    k_offs = torch.arange(k_pld, dtype=torch.int64, device=device)
    copy_rel = (best_j + 1 - p_lo + k_offs).clamp(min=0, max=max(0, p_buf.shape[0] - 1))
    valid_mask = has_match & (k_offs < avail)
    draft_row = torch.where(
        valid_mask,
        p_buf[copy_rel].to(torch.int64),
        torch.zeros(k_pld, dtype=torch.int64, device=device),
    )
    live_k = avail.to(torch.int32)
    return draft_row, live_k


class PLDWorkerHelper:
    """Worker-side helper owned by GPUModelRunner / DSparkSpeculator (opt-in only)."""

    def __init__(self, max_num_reqs: int) -> None:
        self.max_num_reqs = int(max_num_reqs)
        self.min_prompt_len = int(os.environ.get("VLLM_DSV41_PLD_MIN_PROMPT_LEN", "128") or 128)
        self.min_n = int(os.environ.get("VLLM_DSV41_PLD_MIN_N", "6") or 6)
        self.max_n = int(os.environ.get("VLLM_DSV41_PLD_MAX_N", "32") or 32)
        # 64K default covers typical long coding-agent prompts directly on GPU
        # (~256 KiB UVA read + 2 MiB compare = ~45 us on A100, zero CPU hint lag!)
        self.gpu_window = int(os.environ.get("VLLM_DSV41_PLD_GPU_WINDOW", "65536") or 65536)
        self.bypass_dspark = pld_bypass_dspark_enabled()
        self.slot_index: dict[int, PromptLookupIndex] = {}
        self.slot_plen: dict[int, int] = {}
        self.slot_hint: dict[int, tuple[int, int]] = {}
        self.steps_bypassed = 0

    def on_add_request(self, req_idx: int, prefill_token_ids: Sequence[int] | None, prompt_len: int) -> None:
        self.on_remove_request(req_idx)
        plen = int(prompt_len)
        self.slot_plen[req_idx] = plen
        if prefill_token_ids is None or plen < self.min_prompt_len:
            return
        # Build native C++ index only when prompt exceeds direct GPU scan window (>64K)
        # to avoid unnecessary per-request worker build cost on <=64K prompts.
        if plen > self.gpu_window:
            self.slot_index[req_idx] = PromptLookupIndex(
                prefill_token_ids[:plen],
                index_n=min(self.min_n, 5),
                max_n=min(self.max_n, 64),
                max_probe=32,
            )

    def on_remove_request(self, req_idx: int) -> None:
        idx = self.slot_index.pop(req_idx, None)
        if idx is not None:
            idx.close()
        self.slot_plen.pop(req_idx, None)
        self.slot_hint.pop(req_idx, None)

    def compute_window_hint(
        self,
        req_idx: int,
        all_token_ids_np: np.ndarray | None,
        settled_len: int,
    ) -> tuple[int, int]:
        """Compute focused GPU scan window [win_lo, win_hi) in < 3 us on CPU (zero sync!)."""
        plen = self.slot_plen.get(req_idx, 0)
        if plen <= 0:
            return 0, 0
        if plen <= self.gpu_window:
            return 0, plen
        # Long prompt (>64K, up to 1M): query C++ index on settled CPU tokens (<5 us).
        # Under async_scheduling, num_computed_tokens_np is an optimistic upper bound
        # (ahead by at most 1 verify step <= 33 tokens); probe a small backoff ladder on miss.
        idx = self.slot_index.get(req_idx)
        if idx is not None and all_token_ids_np is not None and settled_len >= self.min_n:
            max_col = int(all_token_ids_np.shape[1])
            base_end = min(int(settled_len), max_col)
            for shift in (0, 4, 8, 12, 16, 20, 24, 28, 32, 36):
                end = base_end - shift
                if end < self.min_n:
                    break
                lo = max(0, end - self.max_n)
                tail = all_token_ids_np[req_idx, lo:end]
                ml, mpos, _av, _ = idx.query(tail, min_n=self.min_n, max_k=1)
                if ml >= self.min_n and mpos >= 0:
                    back = self.gpu_window // 4
                    fwd = self.gpu_window - back
                    wlo = max(0, mpos - back)
                    whi = min(plen, mpos + fwd)
                    self.slot_hint[req_idx] = (wlo, whi)
                    return wlo, whi
        # Reuse last known hint window if available, else tail of prompt
        prev = self.slot_hint.get(req_idx)
        if prev is not None:
            return prev
        return max(0, plen - self.gpu_window), plen

    def match_b1_gpu(
        self,
        req_idx: int,
        all_token_ids,
        total_len_gpu,
        k_pld: int,
        all_token_ids_np: np.ndarray | None = None,
        settled_len: int = 0,
    ):
        """Run zero-host-sync GPU prompt-window match for a B=1 request."""
        plen = self.slot_plen.get(req_idx, 0)
        win_lo, win_hi = self.compute_window_hint(req_idx, all_token_ids_np, settled_len)
        return pld_match_tensor_window(
            all_token_ids,
            req_idx,
            total_len_gpu,
            plen,
            win_lo,
            win_hi,
            k_pld,
            min_n=self.min_n,
            max_n=self.max_n,
        )
