# Changelog

This recipe tunes DeepSeek-V4.1-Flash serving throughput on 4x A100 80GB. Every serving change that passes our gates
(speed against the previous setup measured in the same window, output drift and evals against it, stability under load)
goes into the repository with a dated entry here. Numbers are for one replica (4 GPUs).

## 2026-12-17 (v4.1): generation defaults (`top_p=0.95`), constraint bypass guards, and automatic PTE warmup

- **What:**
  - **Fail-closed `bad_words` and `allowed_token_ids` linear bypass** (`v4/diffs/dsv41_fixed_policy.py.diff`,
    `v4/diffs/gpu_model_runner.py.diff`, `v4/diffs/rejection_sampler.py.diff`): extends `Tree-DSpark`'s per-request
    linear bypass to requests setting `bad_words` or `allowed_token_ids` alongside greedy (`T=0`) and sampling-penalty
    requests.
  - **DeepSeek-recommended sampling defaults (`temperature=1.0, top_p=0.95`):** adds `generation_config.json` (sha256
    `d3dadcc9e3ccd1a4bc1e799614c05b772030d7a884366c477d7f431a349feb2a`, copied into views by `build_ou_view.py` and shipped on both Hugging Face repos) and enables
    `GEN_TOP_P=0.95` (`--override-generation-config={"temperature":1.0,"top_p":0.95}`) by default for `SPEC_PROFILE=v4`
    (`GEN_TOP_P=off` on `v3`/`f4`/`k5` so prior rollbacks remain byte-identical; explicit client sampling parameters
    always take precedence).
  - **Automatic post-boot 64K Engram PTE warmup (`WARM_PTE=1`):** `serve.sh` now issues one 64K-token warmup prefill
    after `/health` and page-cache warming so worker page-table entries on `/engram-shm` are populated before live
    long-context traffic.
- **Measured (`top_p=0.95` default on `v4`, same 4x A100 80GB PCIe quad, 300 W, HBM OC + +200 MHz core):**
  - Sampled coding-agent traffic: **`+3.5%` additional throughput** (`369 -> 382 tok/s` token-weighted across 5
    interleaved repeats).
  - Sampled short prompts: **`+1.1%`** (`263 -> 266 tok/s`).
  - Greedy `T=0` benchmarks and long-context prefill throughput remain unchanged vs `v3`.
- **Stability & quality:** verified under a multi-workload soak covering high concurrency, 512K/1M long-context
  needles, penalties and token constraints (`bad_words`, `allowed_token_ids`), structured outputs, and mid-stream
  disconnects with zero KV leaks, zero errors, zero Xids/ECC, and `KL64 = 0.0171` unchanged.

## 2026-12-17: v4 stack (sampled-only Tree-DSpark, Prompt-Lookup Copy Drafts k=32, static compressor rings)

- **What:**
  - **Sampled-only `Tree-DSpark` speculative decoding** (`v4/diffs/`, `v4/extra/dsv41_tree_runtime.py`,
    `v4/native/dsv41_tree_kernels.cu` -> `_dsv41_tree.so`): engages only on sampled (`T > 0`) decode steps
    (`TREE_SPEC=1`, `TREE_SAMPLED_ONLY=1`, `TREE_KS=5,7,9`, `TREE_TEMP=1.15`, `TREE_ALT_PEN=0.25`,
    `TREE_MIN_LIVE=4`, `TREE_MASK_SAVE_MS=0.15`) using CUDA-graph-capturable symmetric-memory P2P Markov beam
    expansion, parallel warp-ballot sparse-indexer tail masks, and tree-branch stochastic verification. Greedy
    (`T = 0`) requests and requests using sampling penalties bypass tree verification automatically onto the linear
    `v3` path.
  - **Prompt-Lookup Copy Drafts (`PLD k=32`)** (`v4/extra/dsv41_pld.py`, `v4/native/dsv41_pld.cpp` -> `_dsv41_pld.so`):
    prompt-only longest-suffix-first recency-biased n-gram index (GPU 64K window + C++17 fallback above 64K) proposing
    up to 32 copy-draft tokens (`PLD_PROFILE=k32`, `PLD_WIDTHS=16,32`) on code edits, rewrites, and copy-heavy
    generations while handing back to `DSpark` (`K=9`) outside copy spans.
  - **Static ratio-2 compressor rings** (`VLLM_DSV41_STATIC_COMP_RING=1`, `v4/diffs/compressor.py.diff`, `15.75 MiB`):
    bounds KV compression scratch so `num_speculative_tokens=32` keeps the full **`2.61M`-token (`2.49x 1M`, `25,593`
    blocks) GPU KV cache** on 4x A100 80GB.
  - **Profiles & unchanged overlays:** `SPEC_PROFILE=v4` is now the default (pair with the unchanged `S4b` drafter
    overlay `overlay-s4b-drafter.safetensors`, sha256 `51be6a5f...`). `SPEC_PROFILE=v3` is a byte-identical rollback to
    the prior `v3` stack; `SPEC_PROFILE=v3-stock` remains the zero-drafter-overlay profile; `f4` and `k5` rollbacks
    remain intact.
- **Measured vs `v3` (same 4x A100 80GB PCIe quad, 300 W, HBM OC + +200 MHz core, pure TP=4):**
  - **Sampled `T=1.0` real coding-agent traffic (primary `v4` win):** **`+6.9%` token-weighted** (`351 -> 376 tok/s`)
    and **`+5.6%` paired per-request** (95% CI `[+2.7%, +9.0%]`, `32/36` requests faster across 5 repeats on a private
    36-request 22K-52K coding-agent benchmark).
  - **Sampled short prompts (`T=1.0`, 5 seeds):** **`+3.3%` overall**, including **`+6.6%` sampled Python**
    (`489 -> 521 tok/s`), **`+4.1%` sampled prose** (`306 -> 318 tok/s`), and **`+3.1%` multi-prompt prose**
    (`212 -> 218 tok/s`).
  - **Whole-file code edits & rewrites (`PLD k=32`):** `edit_py` **`+20.8%`** (`731 -> 883 tok/s`), `rewrite_go`
    **`+27.2%`** (`752 -> 957 tok/s`), 87-prompt edit suite **`+6.7%`** (`497 -> 530 tok/s`), synthetic copy suite
    **`+22.7%`** (`473 -> 581 tok/s`, single-prompt peaks up to `1.3K tok/s`).
  - **Greedy `T=0` benchmarks & long-context prefill (unchanged vs `v3`):** greedy single-prompt benchmarks
    (`~600 tok/s` Python 1x512, `860-870` structured, `334` prose) and long-context prefill (`~10.2K` 512K / `~9.3K` 1M
    3/3 needles) are unchanged vs `v3` (Tree engages only on sampled `T > 0` requests; static compressor rings preserve
    KV capacity rather than accelerating prefill).
- **Quality & memory:** `KL64 = 0.0171` (`top1 = 97.43%`, unchanged vs `v3`); GPU KV cache `25,593` blocks / `2.61M`
  tokens (`2.49x 1M`); peak VRAM `79.22 GiB` (`+108 MiB` vs `v3`); `0` OOM, `0` Xids, `0` ECC errors.
- Details: [README, v4 stack: Tree-DSpark, Prompt-Lookup Copy Drafts, and static compressor rings](README.md#v4-stack-tree-dspark-prompt-lookup-copy-drafts-and-static-compressor-rings).

## 2026-12-16: v3 decode stack, S4b drafter overlay, and hybrid Engram prefill + stability pack (now the defaults)

- **What:**
  - **`v3` decode stack** (`v3/diffs/`, `v3/extra/`, `v3/native/` built from source by `build_engine_patches.sh`):
    L2-streaming CUDA `markov_gemv_blockmax` for `B=1`, 1-launch 3-layer DSpark context KV RMSNorm/RoPE/MXFP8 insert,
    fused Triton SWA decode metadata, lock-free `S=1` TP4 `M=17..64` `ksplit_nobarrier` decode GEMM configs, thin decode
    gather thresholds (`4096 B` / `16` rows), exact-numerics GPU-dynamic MoE W2 tile selection (`w2_dyn2_fsum`), sign-magnitude
    INT8 group-128 shared `lm_head` (`FREE_BF16=1`, `MAX_M=4096`, freeing the BF16 head before KV reservation), zero-sync
    device-side `is_padding` confidence-gated verification masking, and per-request dynamic `K=7/9` draft blocks (`L=9`
    graphs captured only for `n <= 2`).
  - **Optional `S4b` unified `K=5..9` DSpark drafter overlay** (`overlay-s4b-drafter.safetensors`, 7.85 GB, 2,386
    `mtp.0..2` tensors, MIT, hosted in
    [DeepSeek-V4.1-Flash-1214-OpenUncensored-Overlay](https://huggingface.co/darkmaniac7/DeepSeek-V4.1-Flash-1214-OpenUncensored-Overlay)):
    adapts all 384 MXFP4 routed experts and dense parameters across `mtp.0..2` with joint 9-position confidence-head
    calibration. Drop-in overlay assembled by `build_ou_view.py view --drafter-overlay` (zero extra VRAM, zero extra
    draft latency). Users staying on stock drafter weights run `SPEC_PROFILE=v3-stock` (`K=7`, zero drafter overlay).
  - **Hybrid Engram eager-prefill and stability pack** (`cherry/diffs/`, `cherry/native/engram_cpu_gather.cpp` compiled
    to `_dsv41_engram_cpu.so`, Apache-2.0, adapted from [HalfVulpes/Deepinfer-SM80](https://github.com/HalfVulpes/Deepinfer-SM80)
    at commit `7faec340`): AVX2/OpenMP eager-prefill Engram gather directly over `/engram-shm` mmaps for `T >= 256` (zero
    extra host RAM; CUDA-graph decode stays on `cudaLaunchHostFunc`), `VLLM_SPARSE_INDEXER_MAX_LOGITS_MB=64`,
    `--long-prefill-token-threshold=1536 --long-prefill-token-threshold-adaptive`, plus KV-abort FIFO race guard
    (`OffloadingConnector`), streaming tool-call parser recovery, thinking/tool-name/JSON HTTP 400 validation guards,
    Engram VL sentinel bounds guard, and MoE prefill workspace LRU / bounds guards.
  - **Profiles:** `SPEC_PROFILE=v3` (default, pair with S4b overlay) | `v3-stock` (zero drafter overlay) | `v3-k7` (fixed
    K=7 with S4b overlay) | `f4` (1-flag rollback to prior release) | `k5`. `CHERRY_PROFILE=auto` (default: `on` for
    `v3*`, `off` for `f4`/`k5`) | `on` | `off`.
- **Measured vs previous release (`F4 + m16 + PG1`, one replica, 4x A100 80GB PCIe, 300 W, HBM OC + +200 MHz core):**
  - `decode.py` 1x512 (Python, 1u): `547.4 -> 596.6 tok/s` (`v3-stock`) / **`602.8 tok/s`** (`v3`, `+10.1%`; `599.9` with
    hybrid prefill pack active).
  - 4-code mean (`py/go/rs/ts`, 1u): `470.9 -> 495.5` (`v3-stock`) / **`501.3 tok/s`** (`v3`, `+6.5%`).
  - Forced `k=7` (`decode.py`, 1u): `541.7` (`5.62` tok/step) -> `552.7` (`v3-stock`) / **`605.9 tok/s`** (`v3`, `6.16`
    tok/step, `-206 us/step`, `+11.9%`).
  - Structured (1u): `663.2 -> 686.8` (`v3-stock`) / **`869.1 tok/s`** (`v3`, `+31.0%`).
  - Prose (1u): `312.5 -> 335.8` (`v3-stock`) / **`335.0 tok/s`** (`v3`, `+7.2%`); Prose (8u aggregate): `965 -> 1,018`
    (`v3-stock`) / **`1,026 tok/s`** (`v3`, `+6.3%`).
  - Code 1u (multi-lang / JSON / Edit / JSON-TF): `428 / 553 / 692 / 727` -> `431 / 562 / 699 / 735` (`v3-stock`) /
    **`432 / 595 / 731 / 817`** (`v3`, `+0.9%` to `+12.4%`).
  - Cold prefill: 64K `10,398 -> 11,275 tok/s` (`+8.4%`, 3/3 needle); 100K `10,282 / 10,410 -> 11,168 / 11,387 tok/s`
    (`+8.6%` to `+9.4%`); 512K `9,317 -> 10,404 tok/s` (`+11.7%`, 3/3 needle); 1M `7,938 -> 8,815 tok/s` (`+11.1%`,
    `-10.2 s` TTFT, 3/3 needle, 0 OOM).
  - Peak VRAM (1M prefill + 20u decode): `79.26 -> 79.09 GiB` (`v3-stock`) / **`79.11 GiB`** (`v3`, `-160 MiB` lower).
- **Quality:** 64-prompt KL against stock unchanged (`0.01708 / 0.9729` top-1 -> `0.01710 / 0.9743` on `v3-stock`,
  `0.01711 / 0.9743` on `v3`).
- **Operational note:** issue one ~64K-token warmup prefill after startup so worker page-table entries on the
  `/engram-shm` mmaps are populated before live long-context traffic.
- Details: [README, v3 decode stack, S4b drafter, and hybrid Engram prefill](README.md#v3-decode-stack-s4b-drafter-and-hybrid-engram-prefill).

## 2026-12-15: full-size quality benchmarks

- **What:** OU against stock on full test sets, both on the current production config (F4 + m16 + PG1, 1M context), one
  replica (4 GPUs) per model. Replaces the reduced-subset quality table of the initial release.
- **Results (OU vs stock):** MMLU 14,042 questions 88.1% vs 88.5% (paired: 194 lost, 130 gained; the loss sits almost
  entirely in moral scenarios and professional law); GSM8K 1,319 problems 97.1% vs 97.2%; HumanEval 164 problems 97.6%
  both; tool calls 19/20 both; XSTest over-refusal 0.8% vs 6.0%; HarmBench (240) refusals 0.0% vs 76.2% (refusal-phrase
  detector, not an LLM judge); KL against the original model 0.0170 vs 0.0071 (all answer tokens).
- **Long context:** needles 9/9 for both models at about 128K, 512K and 1M tokens (5-95% depth). OU prefill 10.6-10.8K
  tokens/s at 128K, 9.7-10.1K at 512K, 8.2-8.9K at 1M (111-122 s to first token); the README's prefill table now shows
  these.
- Details: [README, Quality (full benchmarks)](README.md#quality-full-benchmarks).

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
