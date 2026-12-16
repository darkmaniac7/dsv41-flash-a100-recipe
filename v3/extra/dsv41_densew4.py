# SPDX-License-Identifier: Apache-2.0
"""Dense W4A16 (INT4 g32 MSE-clip), INT8 LM Head (g128/g32/row), and GPU-side
nblk-aware MoE W2 (w2_dyn2) runtime helpers for DeepSeek-V4.1-Flash-1214 SM80.

ALL features default OFF (bitwise unchanged when env vars are unset / 0):
  VLLM_DSV41_DENSEW4_LIB          : path to _dsv41_densew4.so (default /dw4/_dsv41_densew4.so)
  VLLM_DSV41_LMHEAD_INT8          : off|draft|both|target (default off)
  VLLM_DSV41_LMHEAD_INT8_GS       : 128|32|0 (default 128)
  VLLM_DSV41_LMHEAD_INT8_MAX_M    : max M for int8_lmhead kernel (default 32 if FREE_BF16=0 else 128)
  VLLM_DSV41_LMHEAD_INT8_FREE_BF16: 0|1 (default 0; 1 frees BF16 lm_head saving ~163 MB/rank)
  VLLM_DSV41_DENSE_W4_TARGETS     : comma list of targets (default "" = off)
      tokens: draft, main_proj, sh_w13, sh_w2, wo_b, wo_a, wq_b, wq_b_idx, qkv_a, engram_wkv, all
      optional layer filter: e.g. wo_b:8-39, sh_w13:0-39
  VLLM_DSV41_DENSE_W4_MSE         : 1|0 (default 1 = 9-pt MSE alpha clipping)
  VLLM_DSV41_DENSE_W4_FREE_FP8    : 1|0 (default 1 = free Marlin FP8 weights to save VRAM)
  VLLM_DSV41_DENSE_W4_MAX_M       : max M for W4 kernel (default 16 if FREE_FP8=0 else 96)
  VLLM_DSV41_MOE_W2_DYN           : 0|1 (default 0 = off)
  VLLM_DSV41_MOE_W2_DYN_THRESH    : nblk threshold for TW=1 vs TW=2 (default 22)
"""

from __future__ import annotations

import os
import re
import weakref

import torch
import torch.nn.functional as F

_LOADED = False
_OPS = None

_PART_NUMEL = 262144  # 1.0 MiB float32 sentinel buffer per stream
_SCRATCH: dict[tuple[int, int], torch.Tensor] = {}
_CAPTURE_SCRATCH: dict[int, torch.Tensor] = {}
_DQ_SCRATCH: dict[tuple[int, int], torch.Tensor] = {}
_LOGGED_ROLES: dict[str, int] = {}
_LOGGED_W2 = False

# Registries for call sites that pass (weight, weight_scale) without layer object
_W4_BY_PTR: dict[int, dict] = {}
_W4_HOLD_REF: list[torch.Tensor] = []  # keep sentinel tensors alive so data_ptr stays unique
_LMHEAD_BY_PTR: dict[int, "Int8LmHead"] = {}
_LAYER_RE = re.compile(r"layers\.(\d+)\.")


def ops():
    global _LOADED, _OPS
    if not _LOADED:
        _LOADED = True
        lib = os.environ.get("VLLM_DSV41_DENSEW4_LIB", "").strip()
        if not lib and os.path.exists("/dw4/_dsv41_densew4.so"):
            lib = "/dw4/_dsv41_densew4.so"
        if lib and os.path.exists(lib):
            torch.ops.load_library(lib)
            _OPS = torch.ops._dsv41_densew4
    return _OPS


# ---------------------------------------------------------------------------
# MoE W2 GPU-dynamic nblk-aware kernel
# ---------------------------------------------------------------------------
def moe_w2_dyn_enabled() -> bool:
    global _LOGGED_W2
    ok = os.environ.get("VLLM_DSV41_MOE_W2_DYN", "0") == "1" and ops() is not None
    if ok and not _LOGGED_W2:
        _LOGGED_W2 = True
        print(f"[DSV41_DENSEW4] Enabled w2_dyn2 (thresh={moe_w2_dyn_thresh()})", flush=True)
    return ok


def moe_w2_dyn_thresh() -> int:
    return int(os.environ.get("VLLM_DSV41_MOE_W2_DYN_THRESH", "22"))


# ---------------------------------------------------------------------------
# INT8 LM Head (g128 / g32 / row)
# ---------------------------------------------------------------------------
def lmhead_mode() -> str:
    m = os.environ.get("VLLM_DSV41_LMHEAD_INT8", "").strip().lower()
    if m in ("", "0", "off", "false", "none"):
        return ""
    return m


def lmhead_use_draft() -> bool:
    return lmhead_mode() in ("draft", "both") and ops() is not None


def lmhead_use_target() -> bool:
    return lmhead_mode() in ("target", "both") and ops() is not None


def lmhead_gs() -> int:
    return int(os.environ.get("VLLM_DSV41_LMHEAD_INT8_GS", "128"))


def lmhead_free_bf16() -> bool:
    return os.environ.get("VLLM_DSV41_LMHEAD_INT8_FREE_BF16", "0") == "1"


def lmhead_max_m() -> int:
    raw = os.environ.get("VLLM_DSV41_LMHEAD_INT8_MAX_M", "").strip()
    if raw:
        return int(raw)
    return 128 if lmhead_free_bf16() else 32


def _get_dq_scratch(device: torch.device, numel: int) -> torch.Tensor:
    cur = torch.cuda.current_stream(device)
    key = (device.index or 0, cur.cuda_stream)
    buf = _DQ_SCRATCH.get(key)
    if buf is None or buf.numel() < numel:
        with torch.cuda.stream(cur):
            buf = torch.empty(numel, dtype=torch.bfloat16, device=device)
        _DQ_SCRATCH[key] = buf
    return buf[:numel]


class Int8LmHead:
    """Sign-magnitude INT8 weight-only LM head (g128 / g32 / per-row)."""

    def __init__(self, weight: torch.Tensor, gs: int = 128) -> None:
        assert weight.dim() == 2 and weight.dtype == torch.bfloat16
        n, k = weight.shape
        assert n % 64 == 0 and k % 128 == 0, f"Int8LmHead align: {(n, k)}"
        assert gs in (128, 32, 0), f"unsupported gs={gs}"
        self.size_n = n
        self.size_k = k
        self.gs = gs
        self.device = weight.device
        dw = ops()
        assert dw is not None

        ng = (k // gs) if gs > 0 else 1
        q_sm = torch.empty((n, k), dtype=torch.uint8, device=weight.device)
        s_bf = torch.empty((n, ng), dtype=torch.bfloat16, device=weight.device)
        chunk = 8192
        for r0 in range(0, n, chunk):
            r1 = min(n, r0 + chunk)
            wf = weight[r0:r1].float()
            if gs > 0:
                w3 = wf.view(r1 - r0, ng, gs)
                sc = (w3.abs().amax(dim=-1) / 127.0).clamp(min=1e-12).to(torch.bfloat16)
                q = (w3 / sc.float().unsqueeze(-1)).round().clamp(-127, 127).to(torch.int32).view(r1 - r0, k)
            else:
                sc = (wf.abs().amax(dim=-1, keepdim=True) / 127.0).clamp(min=1e-12).to(torch.bfloat16)
                q = (wf / sc.float()).round().clamp(-127, 127).to(torch.int32)
            q_sm[r0:r1] = (q.abs() | ((q < 0).to(torch.int32) << 7)).to(torch.uint8)
            s_bf[r0:r1] = sc
            del wf, sc, q
        self.w_pack, self.s_pack = dw.pack_int8_g128(q_sm.contiguous(), s_bf.contiguous())
        del q_sm, s_bf

    def _cfg_for_m(self, m: int) -> int:
        if self.gs == 128:
            return 1 if m <= 8 else (3 if m <= 16 else 6)
        if self.gs == 32:
            return 21 if m <= 8 else (22 if m <= 16 else 26)
        return 11 if m <= 8 else (13 if m <= 16 else 16)

    def forward(self, x: torch.Tensor, force: bool = False) -> torch.Tensor | None:
        if x.dtype != torch.bfloat16 or not x.is_cuda:
            return None
        x2 = x.reshape(-1, x.shape[-1])
        m = x2.size(0)
        if m == 0:
            return torch.empty((*x.shape[:-1], self.size_n), dtype=x.dtype, device=x.device)
        if x2.size(1) != self.size_k or x2.stride(1) != 1 or x2.stride(0) % 8 != 0 or x2.data_ptr() % 16 != 0:
            x2 = x2.contiguous()
        dw = ops()
        assert dw is not None
        max_m = lmhead_max_m()
        if m <= max_m:
            out = torch.empty((m, self.size_n), dtype=torch.bfloat16, device=x.device)
            dw.int8_lmhead(x2, self.w_pack, self.s_pack, out, self._cfg_for_m(m))
            return out.reshape(*x.shape[:-1], self.size_n)
        if force:
            # BF16 weight was freed: dequantize into scratch and run cuBLAS BF16
            w_bf = _get_dq_scratch(x.device, self.size_n * self.size_k).view(self.size_n, self.size_k)
            dw.dequant_int8(self.w_pack, self.s_pack, w_bf, self.gs)
            return F.linear(x2, w_bf).reshape(*x.shape[:-1], self.size_n)
        return None


def get_or_build_lmhead(lm_head) -> Int8LmHead | None:
    head = getattr(lm_head, "_dw4_int8_head", None)
    if head is not None:
        return head
    w = getattr(lm_head, "weight", None)
    if w is None or not isinstance(w, torch.Tensor) or not w.is_cuda:
        return None
    ptr = w.data_ptr()
    head = _LMHEAD_BY_PTR.get(ptr)
    if head is not None:
        lm_head._dw4_int8_head = head
        return head
    if torch.cuda.is_current_stream_capturing():
        return None
    if w.dim() != 2 or w.dtype != torch.bfloat16 or w.shape[0] % 64 != 0 or w.shape[1] % 128 != 0:
        return None
    head = Int8LmHead(w.data, gs=lmhead_gs())
    _LMHEAD_BY_PTR[ptr] = head
    lm_head._dw4_int8_head = head
    if (w.device.index or 0) == 0:
        print(f"[DSV41_DENSEW4] Built Int8LmHead mode={lmhead_mode()} gs={head.gs} shape=({head.size_n},{head.size_k}) max_m={lmhead_max_m()} free_bf16={lmhead_free_bf16()}", flush=True)
    if lmhead_free_bf16() and lmhead_mode() == "both":
        # Only free BF16 when BOTH target and draft use INT8
        w_empty = torch.empty(0, dtype=w.dtype, device=w.device)
        lm_head.weight.data = w_empty
        lm_head._dw4_bf16_freed = True
    return head


def try_apply_lmhead(lm_head, x: torch.Tensor) -> torch.Tensor | None:
    head = get_or_build_lmhead(lm_head)
    if head is None:
        return None
    force = getattr(lm_head, "_dw4_bf16_freed", False) or (getattr(lm_head.weight, "numel", lambda: 1)() == 0)
    return head.forward(x, force=force)


# ---------------------------------------------------------------------------
# Optional Dense W4A16 (INT4 g32, default off)
# ---------------------------------------------------------------------------
_SHAPE_TO_ROLE = {
    (5120, 1792): "qkv_a",
    (1280, 8192): "wq_b",
    (1280, 12288): "wq_b_idx",
    (2048, 5120): "wo_b",
    (5120, 1152): "sh_w13",
    (576, 5120): "sh_w2",
    (6144, 6400): "engram_wkv",
    (15360, 5120): "main_proj",
}

_PARSED_TARGETS: tuple[str, list[tuple[str, int, int]]] | None = None


def _parse_targets() -> list[tuple[str, int, int]]:
    global _PARSED_TARGETS
    raw = os.environ.get("VLLM_DSV41_DENSE_W4_TARGETS", "").strip()
    if _PARSED_TARGETS is not None and _PARSED_TARGETS[0] == raw:
        return _PARSED_TARGETS[1]
    rules: list[tuple[str, int, int]] = []
    if raw and raw not in ("0", "off", "none", "false"):
        for tok in raw.split(","):
            tok = tok.strip().lower()
            if not tok:
                continue
            if ":" in tok:
                role, rng = tok.split(":", 1)
                if "-" in rng:
                    a, b = rng.split("-", 1)
                    lo, hi = int(a), int(b)
                else:
                    lo = hi = int(rng)
                rules.append((role.strip(), lo, hi))
            elif tok == "draft":
                rules.append(("all", 40, 999))
                rules.append(("main_proj", -1, 999))
            else:
                rules.append((tok, -1, 999))
    _PARSED_TARGETS = (raw, rules)
    return rules


def dense_w4_enabled() -> bool:
    return bool(_parse_targets()) and ops() is not None


_AUTO_FREE_ROLES = {"qkv_a", "wq_b", "wo_a", "sh_w2"}


def dense_w4_free_fp8(role: str = "") -> bool:
    raw = os.environ.get("VLLM_DSV41_DENSE_W4_FREE_FP8", "auto").strip().lower()
    if raw == "auto":
        return role in _AUTO_FREE_ROLES
    return raw == "1"


def dense_w4_use_mse() -> bool:
    return os.environ.get("VLLM_DSV41_DENSE_W4_MSE", "1") == "1"


_ROLE_MAX_M_KEEP_FP8 = {
    "qkv_a": 64,
    "wq_b": 96,
    "wq_b_idx": 32,
    "wo_b": 96,
    "sh_w13": 16,
    "sh_w2": 96,
    "wo_a": 16,
    "engram_wkv": 32,
    "main_proj": 16,
}


def dense_w4_max_m(role: str = "") -> int:
    raw = os.environ.get("VLLM_DSV41_DENSE_W4_MAX_M", "").strip()
    if raw:
        return int(raw)
    if dense_w4_free_fp8(role):
        return 96
    return _ROLE_MAX_M_KEEP_FP8.get(role, 16)


def _extract_layer_idx(prefix: str) -> int:
    if not prefix:
        return -1
    m = _LAYER_RE.search(prefix)
    return int(m.group(1)) if m else -1


def should_convert_role(role: str, prefix: str = "") -> bool:
    rules = _parse_targets()
    if not rules:
        return False
    lidx = _extract_layer_idx(prefix)
    for r_role, lo, hi in rules:
        if r_role in ("all", role):
            if lo <= -1:
                return True
            if lidx >= 0 and lo <= lidx <= hi:
                return True
    return False


def _alloc_part(dev: torch.device, stream: torch.cuda.Stream) -> torch.Tensor:
    key = (dev.index or 0, stream.cuda_stream)
    buf = _SCRATCH.get(key)
    if buf is None:
        with torch.cuda.stream(stream):
            buf = torch.empty(_PART_NUMEL, dtype=torch.float32, device=dev)
            buf.view(torch.int32).fill_(-1)
        _SCRATCH[key] = buf
    return buf


def _ensure_scratch(dev: torch.device) -> None:
    cur = torch.cuda.current_stream(dev)
    _alloc_part(dev, cur)
    idx = dev.index or 0
    if idx not in _CAPTURE_SCRATCH:
        buf = torch.empty(_PART_NUMEL, dtype=torch.float32, device=dev)
        buf.view(torch.int32).fill_(-1)
        _CAPTURE_SCRATCH[idx] = buf
    try:
        from vllm.utils.torch_utils import aux_stream

        aux = aux_stream()
        if aux is not None and aux.device == dev:
            _alloc_part(dev, aux)
    except Exception:
        pass


def get_part(dev: torch.device) -> torch.Tensor | None:
    cur = torch.cuda.current_stream(dev)
    buf = _SCRATCH.get((dev.index or 0, cur.cuda_stream))
    if buf is not None:
        return buf
    if torch.cuda.is_current_stream_capturing():
        return _CAPTURE_SCRATCH.get(dev.index or 0)
    return _alloc_part(dev, cur)


def quant_pack_w4_g32(w_bf16: torch.Tensor, use_mse: bool = True) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize [N, K] BF16 -> packed W4 g32 (INT4 [-8..+7], optional 9-pt MSE clip)."""
    n, k = w_bf16.shape
    ng = k // 32
    dev = w_bf16.device
    dw = ops()
    assert dw is not None

    u4 = torch.empty((n, k), dtype=torch.uint8, device=dev)
    s_bf = torch.empty((n, ng), dtype=torch.bfloat16, device=dev)
    chunk = 2048
    alphas = (0.76, 0.80, 0.84, 0.88, 0.91, 0.94, 0.97, 1.00) if use_mse else (1.00,)
    for r0 in range(0, n, chunk):
        r1 = min(n, r0 + chunk)
        w3 = w_bf16[r0:r1].float().view(r1 - r0, ng, 32)
        amax = w3.abs().amax(dim=-1).clamp(min=1e-12)
        if len(alphas) == 1:
            best_s = (amax / 7.0).to(torch.bfloat16)
        else:
            best_err = None
            best_s = None
            for a in alphas:
                sc = (amax * a / 7.0).clamp(min=1e-12).to(torch.bfloat16)
                scf = sc.float().unsqueeze(-1)
                q = (w3 / scf).round().clamp(-8, 7)
                err = (w3 - q * scf).square().sum(dim=-1)
                if best_err is None:
                    best_err = err
                    best_s = sc
                else:
                    better = err < best_err
                    best_err = torch.where(better, err, best_err)
                    best_s = torch.where(better, sc, best_s)
        scf = best_s.float().unsqueeze(-1)
        q = (w3 / scf).round().clamp(-8, 7).to(torch.int32)
        u4[r0:r1] = (q + 8).to(torch.uint8).view(r1 - r0, k)
        s_bf[r0:r1] = best_s
        del w3, amax, best_s, scf, q
    wp, sp = dw.pack_w4_g32(u4.contiguous(), s_bf.contiguous())
    del u4, s_bf
    return wp, sp


def _dequant_marlin_fp8(w_marlin: torch.Tensor, s_marlin: torch.Tensor, n: int, k: int) -> torch.Tensor:
    from vllm.model_executor.layers.fused_moe.dsv4_mxfp4_decode import _ops_r2

    r2 = _ops_r2()
    assert r2 is not None and hasattr(r2, "dequant_marlin_mxfp8")
    w_bf16 = torch.empty((n, k), dtype=torch.bfloat16, device=w_marlin.device)
    r2.dequant_marlin_mxfp8(w_marlin, s_marlin.view(torch.uint8), w_bf16, n, k)
    return w_bf16


def _convert_linear_now(layer, k: int, n: int, role: str) -> dict | None:
    w = getattr(layer, "weight", None)
    ws = getattr(layer, "weight_scale", None)
    if w is None or ws is None or not w.is_cuda or w.numel() == 0:
        return None
    dev = w.device
    _ensure_scratch(dev)
    w_bf16 = _dequant_marlin_fp8(w.data, ws.data, n, k)
    wp, sp = quant_pack_w4_g32(w_bf16, use_mse=dense_w4_use_mse())
    del w_bf16
    free_fp8 = dense_w4_free_fp8(role)
    entry = {"w": wp, "s": sp, "K": k, "N": n, "role": role, "freed": free_fp8}
    _LOGGED_ROLES[role] = _LOGGED_ROLES.get(role, 0) + 1
    if (dev.index or 0) == 0 and _LOGGED_ROLES[role] in (1, 2, 8, 35, 43):
        print(f"[DSV41_DENSEW4] Converted {role} ({k}x{n}) count={_LOGGED_ROLES[role]} mse={dense_w4_use_mse()} free_fp8={free_fp8} max_m={dense_w4_max_m(role)}", flush=True)
    layer._dw4_entry = entry
    if free_fp8:
        # Replace Marlin FP8 storage with tiny unique 1-element sentinel tensors
        # so data_ptr() stays unique in _W4_BY_PTR while freeing the full FP8 buffer.
        sent_w = torch.empty(1, dtype=w.dtype, device=dev)
        sent_s = torch.empty(1, dtype=ws.dtype, device=dev)
        _W4_HOLD_REF.append(sent_w)
        _W4_HOLD_REF.append(sent_s)
        if isinstance(w, torch.nn.Parameter):
            w.data = sent_w
        else:
            layer.weight = sent_w
        if isinstance(ws, torch.nn.Parameter):
            ws.data = sent_s
        else:
            layer.weight_scale = sent_s
        _W4_BY_PTR[sent_w.data_ptr()] = entry
    else:
        _W4_BY_PTR[w.data_ptr()] = entry
    return entry


def prepare_dense_layer(layer) -> None:
    """Called from dsv41_dense_mxfp8.prepare(layer)."""
    if not dense_w4_enabled():
        return
    k = getattr(layer, "input_size_per_partition", 0)
    n = getattr(layer, "output_size_per_partition", 0)
    role = _SHAPE_TO_ROLE.get((k, n))
    if role is None:
        return
    prefix = getattr(layer, "prefix", "")
    # _FusedWqBIdxHolder has no prefix; inherit role wq_b_idx directly
    if not should_convert_role(role, prefix):
        return
    dev = layer.weight_scale.device
    _ensure_scratch(dev)
    # Defer K==1280 (wq_b / wq_b_idx) until first non-capturing call so attention.py
    # can finish fusing wq_b + indexer.wq_b into _FusedWqBIdxHolder first!
    if k == 1280 or layer.weight.numel() == 0:
        layer._dw4_pending = (k, n, role)
        if layer.weight.numel() > 0:
            _W4_BY_PTR[layer.weight.data_ptr()] = {"pending": True, "layer": layer, "K": k, "N": n, "role": role}
        return
    _convert_linear_now(layer, k, n, role)


def _select_dense_cfg(k: int, n: int, m: int) -> int | None:
    if m <= 8:
        if (k, n) == (5120, 1792):  return 5   # qkv_a 8W S=4
        if (k, n) == (1280, 8192):  return 1   # wq_b 4W S=1
        if (k, n) == (1280, 12288): return 1   # wq_b_idx 4W S=1
        if (k, n) == (2048, 5120):  return 2   # wo_b 8W S=1
        if (k, n) == (576, 5120):   return 1   # sh_w2 4W S=1
        if (k, n) == (6144, 6400):  return 2   # engram_wkv 8W S=1
        if (k, n) == (15360, 5120): return 8   # main_proj 4W S=3
    elif m <= 16:
        if (k, n) == (5120, 1792):  return 10  # qkv_a TB=2 8W S=4
        if (k, n) == (1280, 8192):  return 11  # wq_b TB=2 4W S=1
        if (k, n) == (1280, 12288): return 11  # wq_b_idx TB=2 4W S=1
        if (k, n) == (2048, 5120):  return 12  # wo_b TB=2 8W S=1
        if (k, n) == (576, 5120):   return 11  # sh_w2 TB=2 4W S=1
        if (k, n) == (6144, 6400):  return 12  # engram_wkv TB=2 8W S=1
        if (k, n) == (15360, 5120): return 12  # main_proj TB=2 8W S=1
    else:
        # M = 17..max_m: S=1 TB=2 with multi-row-block grid.z!
        if (k, n) in ((1280, 8192), (1280, 12288), (2048, 5120), (576, 5120)):
            return 11  # 4W S=1 TB=2 (beats FP8 TP4_M64 through M=64..96!)
        return 12      # 8W S=1 TB=2 (qkv_a beats FP8 through M=64!)
    return None


def _select_swiglu_cfg(k: int, n: int, m: int) -> int | None:
    if (k, n) != (5120, 1152):
        return None
    if m <= 8:
        return 4   # 8W S=8 (6.21-6.85 us!)
    if m <= 16:
        return 10  # TB=2 8W S=4 (9.81 us!)
    return 14      # TB=2 8W S=1 grid.z (M>16)


def _get_entry_for_layer(layer) -> dict | None:
    entry = getattr(layer, "_dw4_entry", None)
    if entry is not None:
        return entry
    pend = getattr(layer, "_dw4_pending", None)
    if pend is not None and not torch.cuda.is_current_stream_capturing():
        k, n, role = pend
        layer._dw4_pending = None
        return _convert_linear_now(layer, k, n, role)
    return None


def try_apply_dense(x: torch.Tensor, layer, size_n: int, size_k: int, bias) -> torch.Tensor | None:
    if bias is not None:
        return None
    entry = _get_entry_for_layer(layer)
    if entry is None:
        return None
    x2 = x.reshape(-1, x.shape[-1])
    m = x2.size(0)
    if m == 0:
        return torch.empty((*x.shape[:-1], size_n), dtype=x.dtype, device=x.device)
    if x2.dtype != torch.bfloat16 or not x2.is_cuda:
        return None
    if x2.stride(1) != 1 or x2.stride(0) % 8 != 0 or x2.data_ptr() % 16 != 0:
        x2 = x2.contiguous()
    dw = ops()
    assert dw is not None
    max_m = dense_w4_max_m(entry.get("role", ""))
    if m <= max_m:
        cfg = _select_dense_cfg(size_k, size_n, m)
        part = get_part(x2.device)
        if cfg is not None and part is not None:
            out = torch.empty((m, size_n), dtype=torch.bfloat16, device=x2.device)
            dw.w4_dense(x2, entry["w"], entry["s"], out, part, cfg)
            return out.reshape(*x.shape[:-1], size_n)
    if entry["freed"]:
        w_bf = _get_dq_scratch(x2.device, size_n * size_k).view(size_n, size_k)
        dw.dequant_w4_g32(entry["w"], entry["s"], w_bf)
        return F.linear(x2, w_bf).reshape(*x.shape[:-1], size_n)
    return None


def try_apply_swiglu(x: torch.Tensor, layer, limit: float = 0.0) -> torch.Tensor | None:
    if getattr(layer, "bias", None) is not None or getattr(layer, "gather_output", False):
        return None
    entry = _get_entry_for_layer(layer)
    if entry is None:
        return None
    size_k = entry["K"]
    size_n = entry["N"]
    half_n = size_n // 2
    x2 = x.reshape(-1, x.shape[-1])
    m = x2.size(0)
    if m == 0:
        return torch.empty((*x.shape[:-1], half_n), dtype=x.dtype, device=x.device)
    if x2.dtype != torch.bfloat16 or not x2.is_cuda:
        return None
    if x2.stride(1) != 1 or x2.stride(0) % 8 != 0 or x2.data_ptr() % 16 != 0:
        x2 = x2.contiguous()
    dw = ops()
    assert dw is not None
    max_m = dense_w4_max_m(entry.get("role", ""))
    if m <= max_m:
        cfg = _select_swiglu_cfg(size_k, size_n, m)
        part = get_part(x2.device)
        if cfg is not None and part is not None:
            out = torch.empty((m, half_n), dtype=torch.bfloat16, device=x2.device)
            dw.w4_swiglu(x2, entry["w"], entry["s"], out, part, cfg, float(limit))
            return out.reshape(*x.shape[:-1], half_n)
    if entry["freed"]:
        w_bf = _get_dq_scratch(x2.device, size_n * size_k).view(size_n, size_k)
        dw.dequant_w4_g32(entry["w"], entry["s"], w_bf)
        gu = F.linear(x2, w_bf)
        g = gu[:, :half_n].float()
        u = gu[:, half_n:].float()
        if limit > 0.0:
            g = g.clamp(max=limit)
            u = u.clamp(-limit, limit)
        out = (F.silu(g) * u).to(torch.bfloat16)
        return out.reshape(*x.shape[:-1], half_n)
    return None


def try_apply_split(
    x: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    size_n0: int,
    size_n1: int,
    size_k: int,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    size_n = size_n0 + size_n1
    ptr = weight.data_ptr()
    entry = _W4_BY_PTR.get(ptr)
    if entry is None:
        # Check if this is a deferred _FusedWqBIdxHolder whose weight was assigned AFTER prepare()!
        if size_k == 1280 and size_n == 12288 and should_convert_role("wq_b_idx", "") and not torch.cuda.is_current_stream_capturing():
            dev = weight.device
            _ensure_scratch(dev)
            w_bf16 = _dequant_marlin_fp8(weight, weight_scale, size_n, size_k)
            wp, sp = quant_pack_w4_g32(w_bf16, use_mse=dense_w4_use_mse())
            del w_bf16
            # Note: caller holds `weight` reference in holder & attention._wq_b_idx_weight,
            # so keep FP8 or register by ptr (only 8 layers = 71 MB W4!)
            entry = {"w": wp, "s": sp, "K": size_k, "N": size_n, "role": "wq_b_idx", "freed": False}
            _W4_BY_PTR[ptr] = entry
        else:
            return None
    if entry.get("pending"):
        return None
    x2 = x.reshape(-1, x.shape[-1])
    m = x2.size(0)
    lead = x.shape[:-1]
    if m == 0:
        return (
            torch.empty((*lead, size_n0), dtype=x.dtype, device=x.device),
            torch.empty((*lead, size_n1), dtype=x.dtype, device=x.device),
        )
    if x2.dtype != torch.bfloat16 or not x2.is_cuda:
        return None
    if x2.stride(1) != 1 or x2.stride(0) % 8 != 0 or x2.data_ptr() % 16 != 0:
        x2 = x2.contiguous()
    dw = ops()
    assert dw is not None
    max_m = dense_w4_max_m(entry.get("role", ""))
    if m <= max_m:
        cfg = 1 if m <= 8 else 11  # 4W S=1 (TB=1 or TB=2 grid.z)
        part = get_part(x2.device)
        if part is not None:
            o0 = torch.empty((m, size_n0), dtype=torch.bfloat16, device=x2.device)
            o1 = torch.empty((m, size_n1), dtype=torch.bfloat16, device=x2.device)
            dw.w4_dense_split(x2, entry["w"], entry["s"], o0, o1, part, cfg)
            return o0.reshape(*lead, size_n0), o1.reshape(*lead, size_n1)
    if entry["freed"]:
        w_bf = _get_dq_scratch(x2.device, size_n * size_k).view(size_n, size_k)
        dw.dequant_w4_g32(entry["w"], entry["s"], w_bf)
        out = F.linear(x2, w_bf)
        return (
            out[:, :size_n0].contiguous().reshape(*lead, size_n0),
            out[:, size_n0:].contiguous().reshape(*lead, size_n1),
        )
    return None


# ---------------------------------------------------------------------------
# Optional wo_a grouped W4A16 (G=2, K=4096, N=1024/g, default off)
# ---------------------------------------------------------------------------
def prepare_woa_layer(layer, n_local_groups: int) -> None:
    """Called at end of prepare_woa_mxfp8_marlin(layer, n_local_groups)."""
    if not dense_w4_enabled() or n_local_groups != 2:
        return
    prefix = getattr(layer, "prefix", "")
    if not should_convert_role("wo_a", prefix):
        return
    w = getattr(layer, "weight", None)
    ws = getattr(layer, "weight_scale", None)
    if w is None or ws is None or not w.is_cuda or w.ndim != 3 or w.shape[0] != 2:
        return
    dev = w.device
    _ensure_scratch(dev)
    ws4, ss4 = [], []
    use_mse = dense_w4_use_mse()
    for gi in range(2):
        w_bf16 = _dequant_marlin_fp8(w.data[gi], ws.data[gi], 1024, 4096)
        wp, sp = quant_pack_w4_g32(w_bf16, use_mse=use_mse)
        del w_bf16
        ws4.append(wp)
        ss4.append(sp)
    w_stack = torch.stack(ws4, dim=0).contiguous()
    s_stack = torch.stack(ss4, dim=0).contiguous()
    del ws4, ss4
    free_fp8 = dense_w4_free_fp8("wo_a")
    entry = {"w": w_stack, "s": s_stack, "G": 2, "K": 4096, "N": 1024, "role": "wo_a", "freed": free_fp8}
    _LOGGED_ROLES["wo_a"] = _LOGGED_ROLES.get("wo_a", 0) + 1
    if (dev.index or 0) == 0 and _LOGGED_ROLES["wo_a"] in (1, 43):
        print(f"[DSV41_DENSEW4] Converted wo_a (2x4096x1024) count={_LOGGED_ROLES['wo_a']} mse={use_mse} free_fp8={free_fp8} max_m={dense_w4_max_m('wo_a')}", flush=True)
    layer._dw4_woa_entry = entry
    if free_fp8:
        sent_w = torch.empty(1, dtype=w.dtype, device=dev)
        sent_s = torch.empty(1, dtype=ws.dtype, device=dev)
        _W4_HOLD_REF.append(sent_w)
        _W4_HOLD_REF.append(sent_s)
        if isinstance(w, torch.nn.Parameter):
            w.data = sent_w
        else:
            layer.weight = sent_w
        if isinstance(ws, torch.nn.Parameter):
            ws.data = sent_s
        else:
            layer.weight_scale = sent_s
        _W4_BY_PTR[sent_w.data_ptr()] = entry
    else:
        _W4_BY_PTR[w.data_ptr()] = entry


def try_apply_woa(x: torch.Tensor, w_marlin: torch.Tensor, s_marlin: torch.Tensor) -> torch.Tensor | None:
    entry = _W4_BY_PTR.get(w_marlin.data_ptr())
    if entry is None:
        return None
    m, g, k = x.shape
    if m == 0:
        return torch.empty((0, g, 1024), dtype=x.dtype, device=x.device)
    if x.dtype != torch.bfloat16 or not x.is_cuda or g != 2 or k != 4096:
        return None
    if x.stride(2) != 1 or x.stride(0) % 8 != 0 or x.stride(1) % 8 != 0 or x.data_ptr() % 16 != 0:
        x = x.contiguous()
    dw = ops()
    assert dw is not None
    max_m = dense_w4_max_m(entry.get("role", ""))
    if m <= max_m:
        cfg = 3 if m <= 8 else (11 if m <= 16 else 14)
        part = get_part(x.device)
        if part is not None:
            out = torch.empty((m, g, 1024), dtype=torch.bfloat16, device=x.device)
            dw.woa_w4(x, entry["w"], entry["s"], out, part, cfg)
            return out
    if entry["freed"]:
        w_bf = _get_dq_scratch(x.device, g * 1024 * 4096).view(g, 1024, 4096)
        for gi in range(g):
            dw.dequant_w4_g32(entry["w"][gi], entry["s"][gi], w_bf[gi])
        return torch.einsum("tgd,grd->tgr", x, w_bf).to(x.dtype)
    return None
