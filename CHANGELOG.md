# Changelog

The goal of this recipe is the fastest DeepSeek-V4.1-Flash on 4x A100 80GB. Every serving change that passes our gates
(speed against the previous setup measured in the same window, output drift and evals against it, stability under load)
goes into the repository with a dated entry here. Numbers are for one replica (4 GPUs).

## 2026-12-15: PG1 prefill profile (now the default)

- **What:** NCCL peer-to-peer copies across the PCIe root complex (`NCCL_P2P_LEVEL=SYS NCCL_PROTO=Simple
  NCCL_MAX_NCHANNELS=4`), the Engram all-to-all in three pairwise rounds (patched `model.py`, bit-identical result), and
  32 Engram reader threads. Two engine files are patched (diffs in `pg1/diffs/`). `PREFILL_PROFILE=pg1` (default) | `x1`
  (NCCL settings and 16 threads only, no patched files) | `stock`.
- **Measured, same window, F4 drafting:** cold prefill at 100K 8,918-8,985 -> 10,294-10,346 tokens/s (+15%); 512K 8,168
  -> 9,271 (+13.5%); decode 1 stream 539.6 -> 547.6, 16 streams 1,798 -> 1,846. **Earlier window, K5 drafting:** 100K
  +19%, 512K +15%, 1M 6,905 -> 7,734 (+12%).
- **Quality:** drift against the stock reference unchanged (KL 0.0171 per token with and without PG1).
- Targets GPUs on a PCIe root complex (no switch); see the NCCL notes in the README.
- Details: [README, Faster prefill (PG1)](README.md#faster-prefill-pg1).

## 2026-12-15: m16 router fix for 9-16 rows per step (now the default)

- **What:** at 9 to 16 rows per decode step the router uses the engine's two-kernel gate/top-k path and its regular
  align kernel instead of the fused m16 kernel. One engine file, 4 added lines (diff in `m16/diffs/`).
  `ROUTER_PROFILE=m16` (default) | `stock`.
- **Measured:** exact (24/24 greedy outputs identical at 8, 9, 12 and 16 rows per step); -0.16 to -0.27 ms per step at 9
  to 16 rows (forced widths, one request).
- **Expected, not measured end to end:** about +1.5% for two concurrent requests with F4, +1 to +2% for 9- to 16-row
  draft blocks; no change for one request with F4 or for three or more requests.
- Details: [README, Router fix for 9-16 rows (m16)](README.md#router-fix-for-9-16-rows-m16).

## 2026-12-15: F4 drafter upgrade (now the default)

- **What:** 7-token DSpark drafts with a two-tier width policy and a prefix-causal draft block. No retraining, no new
  weights. Four engine files are patched (diffs in `f4/diffs/`, built by `build_engine_patches.sh`); `serve.sh` uses them
  with `SPEC_PROFILE=f4` (default). `SPEC_PROFILE=k5` runs the engine as shipped.
- **Speed vs K5, same window:** engine `decode.py` 1 stream 506.7 -> 539.2 tokens/s (+6.4%); edits, rewrites and JSON
  transforms +16% to +20%; developer-task prompts +1.5% to +3.5%; chat +1.1% to +2.5%; prose -0.4% / +0.1%; 2 to 16
  concurrent requests -3.0% to -0.1%.
- **Quality:** decode-path KL against K5 0.00044 (K5 repeat noise 0.00007); GSM8K-80 and HumanEval-80 identical to K5;
  no errors.
- **Caveat:** very short chat answers (about 100 tokens, time to first token included) may be 2-4% slower; being checked.
- Details: [README, Drafter upgrade (F4)](README.md#drafter-upgrade-f4).

## 2026-12-15: initial release

- Engine [domrockt/dsv41-sm80-hostkv](https://github.com/domrockt/dsv41-sm80-hostkv) at `d79c4c9`, one TP4 replica per
  quad, 1M context, hardened `serve.sh`, optional HAProxy front door, a second replica for 8 GPUs.
- OpenUncensored option as a 1.7 GB overlay (`build_ou_view.py`) or as a full checkpoint.
- Results in the README were measured with the engine's original 5-token drafting (K5).
