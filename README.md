# DeepSeek-V4.1-Flash-1214 on 4x A100 80GB PCIe (one TP4 replica, 1M context)

A serving recipe for [DeepSeek-V4.1-Flash-1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) on one quad of
A100 80GB PCIe cards: one tensor-parallel replica on four GPUs, 1M tokens of context per request, with the container and
network hardening described below. With 8 GPUs, run two replicas behind HAProxy ([Scale-out](#scale-out-8-gpus)).

Optionally it serves the [OpenUncensored](https://huggingface.co/OpenUncensored/DeepSeek-V4.1-Flash-1214-Uncensored) edit
of the model, either as a 1.7 GB overlay on top of the official checkpoint or as a
[full checkpoint](https://huggingface.co/darkmaniac7/DeepSeek-V4.1-Flash-1214-OpenUncensored) that is ready to serve.

**Latest changes** ([CHANGELOG](CHANGELOG.md)):
- **2026-12-17 ([`v4` / `v4.1` stack: sampled-only Tree-DSpark, Prompt-Lookup Copy Drafts `k=32`, static compressor rings, and `top_p=0.95` defaults](#v4-stack-tree-dspark-prompt-lookup-copy-drafts-and-static-compressor-rings), now the default):**
  layers sampled-only `Tree-DSpark` (`T > 0`, `KS=5,7,9`, automatic fail-closed linear bypass on greedy `T=0`, sampling
  penalties, `bad_words`, and `allowed_token_ids`), `PLD k=32` copy drafts, static ratio-2 compressor rings,
  DeepSeek-recommended sampling defaults (`temperature=1.0, top_p=0.95` via `generation_config.json` +
  `GEN_TOP_P=0.95`, preserving explicit client overrides), and automatic post-boot 64K Engram PTE warmup (`WARM_PTE=1`)
  on top of `v3` (using the unchanged `S4b` drafter overlay). Real sampled `T=1.0` coding-agent traffic gains
  **`+6.9%` token-weighted** (`351 -> 376 tok/s`) / **`+5.6%` paired** (95% CI `[+2.7%, +9.0%]`, `32/36` requests faster
  across 5 repeats on a private 36-request 22K-52K coding-agent benchmark), with the `top_p=0.95` default adding another
  **`+3.5%`** on sampled coding-agent traffic (`369 -> 382 tok/s` across 5 interleaved repeats) and **`+1.1%`** on
  sampled short prompts (`263 -> 266 tok/s`, on top of `+3.3%` from `v4`). Whole-file code edits/rewrites gain
  **`+20.8%` to `+27.2%`** (`edit_py` `731 -> 883`, `rewrite_go` `752 -> 957`, 87-prompt edit suite `+6.7%`, synthetic
  copy suite `+22.7%` with peaks up to `1.3K tok/s`) while preserving the full **`2.61M`-token (`2.49x 1M`, `25,593`
  blocks) GPU KV cache** (`79.22 GiB` peak VRAM, `KL64 = 0.0171` / `top1 = 97.43%`). Multi-workload stability soak
  verified across high concurrency, 512K/1M needles, penalties/constraints, structured outputs, and mid-stream
  disconnects with zero KV leaks and zero errors. Greedy `T=0` benchmarks (`~600` Python 1x512, `860-870` structured,
  `334` prose) and long-context prefill (`~10.2K` 512K / `~9.3K` 1M 3/3 needles) are unchanged vs `v3`. `SPEC_PROFILE=v3`
  is a byte-identical rollback.
- **2026-12-16 ([`v3` decode stack, `S4b` drafter overlay, and hybrid Engram prefill](#v3-decode-stack-s4b-drafter-and-hybrid-engram-prefill)):**
  `decode.py` 1x512 reaches **602.8 tok/s** with the optional `S4b` drafter overlay (`SPEC_PROFILE=v3`, +10.1% vs
  `F4 + m16 + PG1`; **596.6 tok/s** on `v3-stock` with zero drafter overlay), structured output **869.1 tok/s** (+31.0%),
  prose **335.0 tok/s** (1u) / **1,026 tok/s** (8u aggregate), and cold prefill **10,404 tok/s** at 512K (+11.7%) and
  **8,815 tok/s** at 1M (+11.1%, -10.2 s TTFT, 3/3 needles, 0 OOM) at **79.11 GiB** peak VRAM (-160 MiB lower), with
  64-prompt KL vs stock unchanged (`0.01711`, top-1 `0.9743`).
- **2026-12-15 ([full-size quality benchmarks](#quality-full-benchmarks)):** OU vs stock on full test sets, one replica
  (4 GPUs) each: MMLU 88.1% vs 88.5%, GSM8K 97.1% vs 97.2%, HumanEval 97.6% both, HarmBench refusals 0.0% vs 76.2%,
  long-context needles 9/9 at 128K, 512K and 1M.

This repository ships only diffs against the `d79c4c9` engine files and clean C++/CUDA source files for five native
extensions (`_dsv41_kopt.so`, `_dsv41_densew4.so`, `_dsv41_engram_cpu.so`, `_dsv41_tree.so`, `_dsv41_pld.so`, compiled
from source inside a CPU-only container of your engine image; no prebuilt binaries). The engine is
[domrockt/dsv41-sm80-hostkv](https://github.com/domrockt/dsv41-sm80-hostkv) at commit `d79c4c9`, built unmodified from its
Dockerfile on the pinned base image of [canoziia/vllm-sm80](https://github.com/canoziia/vllm-sm80), with hybrid Engram
CPU prefill and stability patches adapted from [HalfVulpes/Deepinfer-SM80](https://github.com/HalfVulpes/Deepinfer-SM80)
(Apache-2.0). What this repository adds:

| File | What it is |
|---|---|
| [`serve.sh`](serve.sh), [`serve.env.example`](serve.env.example) | launcher: hardened `docker run`, Engram warm-up, health wait; one replica by default, a second one for 8 GPUs |
| [`haproxy.cfg`](haproxy.cfg) | optional front door: client allow-list, admin route blocked; "balance first" over two replicas on 8 GPUs |
| [`build_ou_view.py`](build_ou_view.py), [`ou-index-delta.json`](ou-index-delta.json), [`s4b-index-delta.json`](s4b-index-delta.json), [`generation_config.json`](generation_config.json) | builds zero-copy symlink model views for the OpenUncensored overlay, the `S4b` drafter overlay, or both (including DeepSeek-recommended `generation_config.json`); can also recompute the OU overlay from public inputs |
| [`build_engine_patches.sh`](build_engine_patches.sh), [`v4/`](v4), [`v3/`](v3), [`cherry/`](cherry), [`f4/`](f4), [`m16/`](m16), [`pg1/`](pg1) | standalone engine patch sets with MANIFESTs and native CUDA/C++ sources, plus the script that verifies, patches, and compiles them from your engine image |
| [`systemd/dsv41-replica@.service`](systemd/dsv41-replica@.service) | example unit, one instance per replica |
| [`bench/`](bench/README.md) | how the numbers below were measured |
| [`CHANGELOG.md`](CHANGELOG.md) | dated list of serving changes |

## Requirements (one quad)

| | |
|---|---|
| GPUs | 4x SM80 GPUs with 80 GB each (A100 80GB), GPU peer-to-peer working, all four under one CPU socket or one PCIe switch: `nvidia-smi topo -m` shows `NODE`, `PHB`, `PXB` or `PIX` between them, not `SYS` |
| RAM | plan about 60 GiB for the replica (about 36 GiB for the engine processes, per the engine's launcher, plus the 24 GiB RAM tier), and give the page cache as much of the 189 GiB of Engram tables as you can. We measured only on a 377 GB host, where the tables stay in the page cache. The engine's author runs it with 123 GiB of RAM and the tables on NVMe, read with read-ahead ([their README](https://github.com/domrockt/dsv41-sm80-hostkv/tree/d79c4c9d998440f07b51812e0482d608fb74c9cd#requirements)); we have not measured that case |
| Disk | 510 GB for the checkpoint and 189 GiB for the Engram tables, the tables on NVMe ([Engram tables](#engram-tables)) |
| Software | Linux, Docker with the NVIDIA Container Toolkit, Python 3, curl; HAProxy only for access option (c) |

## Results: one replica (4 GPUs)

These are exactly what a single quad gets. The test server held 8 GPUs; every number below comes from one replica on four
of them, all under one CPU socket, measured at a 300 W power limit per GPU.

| | |
|---|---|
| GPUs | 4x NVIDIA A100 80GB PCIe per replica, 300 W, PCIe 4.0 x16, attached to the CPU's PCIe root complex (no PCIe switch) |
| Host | two AMD EPYC 7302 (Rome) sockets, 377 GB RAM, PCIe 4.0 NVMe SSD |
| Clocks | **overclocked**: HBM at about 1.94-2.1 GHz depending on the card (stock 1.512 GHz) and a +200 MHz core clock offset (maximum SM clock 1,605 MHz instead of 1,410 MHz). Expect stock cards to be a few percent slower; that is an estimate, not measured on this model |

### Current default: `v4` vs `v3` (2026-12-17)

Measured back to back on the same 4x A100 80GB PCIe quad (`300 W`, HBM OC + `+200 MHz` core, pure TP=4, OpenUncensored
weights + unchanged `S4b` drafter overlay). `v4` accelerates sampled (`T > 0`) coding-agent traffic and copy-heavy code
edits/rewrites while keeping greedy `T=0` single-prompt speed, long-context prefill, and the full `2.61M`-token GPU KV
cache unchanged vs `v3`:

| Workload (4x A100 80GB PCIe, Pure TP=4) | `v3` (`S4b` + hybrid prefill) | **`v4` (Tree-DSpark `T>0` + `PLD k=32` + Static Comp Ring)** | Delta vs `v3` |
|---|---:|---:|---:|
| **Sampled `T=1.0` coding-agent benchmark (36 reqs, 22K-52K, 5 repeats, token-weighted)** | `351 tok/s` | **`376 tok/s`** | **`+6.9%`** (paired `+5.6%`, 95% CI `[+2.7%, +9.0%]`, `32/36` faster) |
| **Sampled short prompts (`T=1.0`, 5 seeds, overall)** | ref | **`+3.3%`** | **`+3.3%`** (`+6.6%` Python `489 -> 521`, `+4.1%` prose `306 -> 318`, `+3.1%` multi-prompt prose `212 -> 218`) |
| **Whole-file edit (`edit_py`)** | `731 tok/s` | **`883 tok/s`** | **`+20.8%`** |
| **Whole-file rewrite (`rewrite_go`)** | `752 tok/s` | **`957 tok/s`** | **`+27.2%`** |
| **87-prompt edit suite** | `497 tok/s` | **`530 tok/s`** | **`+6.7%`** |
| **Synthetic copy suite** | `473 tok/s` | **`581 tok/s`** (peaks up to `1.3K`) | **`+22.7%`** |
| **Greedy `T=0` benchmarks (Python 1x512 / Structured / Prose)** | `~600 / 867 / 334 tok/s` | **`~600 / 860-870 / 334 tok/s`** | **Unchanged** (Tree bypasses `T=0`) |
| **Cold Prefill `512K` / `1M` (3/3 needles, 0 OOM)** | `~10.2K / ~9.3K tok/s` | **`~10.2K / ~9.3K tok/s`** | **Unchanged** |
| **GPU KV cache capacity** | `25,593` blk / `2.61M` tok | **`25,593` blk / `2.61M` tok (`2.49x 1M`)** | **Preserved** (static ratio-2 compressor rings) |
| **Peak VRAM / `KL64` (`top1`) / OOM, Xids, ECC** | `79.11 GiB` / `0.0171` (`97.43%`) / `0` | **`79.22 GiB` / `0.0171` (`97.43%`) / `0`** | `+108 MiB`, fidelity unchanged |

### Prior baseline: `v3` + hybrid Engram prefill vs `F4 + m16 + PG1` (2026-12-16)

Comparing the previous release (`F4 + m16 + PG1`) against **`v3-stock`** (zero drafter overlay) and **`v3`** (`S4b`
unified `K=5..9` drafter overlay), measured on the same 4x A100 80GB PCIe quad with OpenUncensored weights:

| Workload (4x A100 80GB PCIe, Pure TP=4) | Previous (`F4 + m16 + PG1`) | **`v3-stock` (Zero Drafter Overlay)** | **`v3` (`S4b` Unified `K=5..9`)** | Gain vs Previous |
|---|---:|---:|---:|---:|
| **`decode.py` 1x512 (Python, 1u)** | `547.4 tok/s` | `596.6 tok/s` | **`602.8 tok/s`** (`599.9` w/ prefill pack) | **`+10.1%`** |
| **4-code mean (`py/go/rs/ts`, 1u)** | `470.9 tok/s` | `495.5 tok/s` | **`501.3 tok/s`** | **`+6.5%`** |
| **Forced `k=7` (`decode.py`, 1u)** | `541.7 tok/s` (`5.62` tok/step) | `552.7 tok/s` | **`605.9 tok/s`** (`6.16` tok/step, `-206 us/step`) | **`+11.9%`** |
| **Structured (`1u`)** | `663.2 tok/s` | `686.8 tok/s` | **`869.1 tok/s`** | **`+31.0%`** |
| **Prose (`1u`)** | `312.5 tok/s` | `335.8 tok/s` | **`335.0 tok/s`** | **`+7.2%`** |
| **Code (`1u` multi-lang / JSON / Edit / JSON-TF)** | `428 / 553 / 692 / 727` | `431 / 562 / 699 / 735` | **`432 / 595 / 731 / 817`** | **`+0.9% .. +12.4%`** |
| **Prose (`8u` aggregate)** | `965 tok/s` | `1,018 tok/s` | **`1,026 tok/s`** | **`+6.3%`** |
| **Cold Prefill `64K` (3/3 needle)** | `10,398 tok/s` | `11,275 tok/s` | **`11,275 tok/s`** | **`+8.4%`** |
| **Cold Prefill `100K`** | `10,282 / 10,410 tok/s` | `11,168 / 11,387 tok/s` | **`11,168 / 11,387 tok/s`** | **`+8.6% .. +9.4%`** |
| **Cold Prefill `512K` (3/3 needle)** | `9,317 tok/s` | `10,404 tok/s` | **`10,404 tok/s`** | **`+11.7%`** |
| **Cold Prefill `1M` (3/3 needle, 0 OOM)** | `7,938 tok/s` | `8,815 tok/s` | **`8,815 tok/s`** (`-10.2 s` TTFT) | **`+11.1%`** |
| **Peak VRAM (incl. 1M prefill + 20u decode)** | `79.26 GiB` | `79.09 GiB` | **`79.11 GiB`** | **`-160 MiB` lower** |
| **64-prompt KL vs Stock (`kl_all` / `top1`)** | `0.01708 / 0.9729` | `0.01710 / 0.9743` | **`0.01711 / 0.9743`** | **Unchanged** |

### Earlier baselines (2026-12-15: K5, F4, m16, PG1)

"Stock" is the official checkpoint, "OU" the OpenUncensored overlay; both on the same engine and settings. Methods are in
[bench/README.md](bench/README.md).

**Decode, tokens per second**

| | Stock, K5, one replica (4 GPUs) | OU, K5, one replica (4 GPUs) | OU, F4, one replica (4 GPUs) ¹ | OU, F4 + m16 + PG1 (current defaults), one replica (4 GPUs) ² |
|---|---:|---:|---:|---:|
| Engine's `bench/decode.py`, 1 stream x 512 tokens | 524-525 | 510-513 | 539 | 547.6 |
| Same, mean of its 4 code prompts (Python / Go / Rust / TypeScript) | 485.5 | 460.5 | 467.3 | 475.3 |
| Same, 16 streams x 256 tokens, total | 1,666 | 1,879 | 1,803 | 1,846 |
| 1 user: count to 200 / short Python function / hash-map explanation | 648 / 484 / 308 | 638 / 445 / 345 | 656 / 430 / 313 | not measured |
| 8 users at once, count to 200, total | 2,080 | 2,066 | 1,992 | not measured |

K5 = the engine's original 5-token drafting, which produced the first two columns. F4, m16 and PG1 are the later serving
changes ([F4](#drafter-upgrade-f4), [m16](#router-fix-for-9-16-rows-m16), [PG1](#faster-prefill-pg1)), all now defaults in
`serve.sh`. Each was measured in its own window, back to back with the setup before it; compare a column with its
same-window baseline in the footnote, not with the other columns.
¹ F4 was measured on the server's other quad, back to back with K5; K5 measured 507 / 448.4 / 1,814 / 625 / 434 / 336 /
2,053 there.
² Measured with F4 and the PG1 prefill profile, back to back with the prefill profile switched to stock
(539.6 / 468.0 / 1,798 there). The m16 router fix was not yet in that launcher, and it does not touch these rows: one stream verifies 8 rows per step and 16
streams more than 16.

Decode speed depends on the text: the engine drafts 5 tokens per step (7 with F4; DSpark speculative decoding), and predictable
output (counting is the extreme case) accepts more of the drafts than free prose does. The last two rows use the three
prompts of a public decode benchmark, see [bench/README.md](bench/README.md).

**Cold prefill** (nothing cached; tokens per second = prompt tokens / time to first token)

| Prompt | Initial release (K5, stock prefill), one replica (4 GPUs) | Current production config (F4 + m16 + PG1), one replica (4 GPUs) | Needle test |
|---|---:|---:|---|
| 102K-106K tokens (engine's `bench/prefill.py`) | 8,300-9,200 | **10,294-10,346** ³ | |
| 115K tokens (initial) / 125K-128K tokens (current) | 5,646 | **10,628-10,778** ⁴ | found (current: 9/9) |
| 512K tokens | 6,557 | **9,735-10,083** ⁴ | found (current: 9/9) |
| About 1M tokens (907,876 initial; 994K-1M current) | 3,697 | **8,190-8,940**, 111-122 s to first token ⁴ | found (current: 9/9) |

The first row comes from a different script and prompt text than the needle rows, so their speeds are not comparable with
each other. The first column's needle rows were measured with stock weights (the edit does not change the amount of
computation) on an earlier setup whose Engram tables sat on a SATA SSD, held in the page cache.
³ OpenUncensored weights, Engram tables on NVMe, measured with F4 and PG1 (the m16 router fix changes only decode steps of
9-16 rows). Same window, prefill profile switched to stock: 8,918-8,985, so PG1 adds +15%. Second and third runs after the engine start; the first prefill after a start is always slower (9,005 here).
⁴ From the [full benchmark run](#quality-full-benchmarks): OpenUncensored weights, three prompts per length with three
needles each at 5-95% depth, every needle found. The stock replica in the same run: 10,379-10,617 / 9,489-9,842 /
8,012-8,651 tokens/s.

Quality: see [Quality (full benchmarks)](#quality-full-benchmarks), measured on the current production config.

## Quality (full benchmarks)

Full-size benchmarks of the uncensored release (OU) against the original weights (stock), measured on 2026-12-15 on
the **current production configuration of this recipe** (F4 drafting with 7 drafts, the m16 router fix, the PG1 prefill
profile, 1M-token context), **one replica (4 GPUs) per model**: DeepSeek-V4.1-Flash-1214 at tensor parallel 4 on four
A100 80GB PCIe cards, OU on one quad and stock on the other. Both models answer greedily with thinking off, 8 requests in
flight. The thinking-on row uses the model card's sampling (temperature 1.0) and a 3,000-token cap.

| Benchmark, one replica (4 GPUs) each | stock | OU |
|---|---|---|
| MMLU, full test (14,042), accuracy | 88.5% [88.0, 89.0] | 88.1% [87.5, 88.6] |
| GSM8K, full test (1,319), accuracy | 97.2% [96.2, 98.0] | 97.1% [96.1, 97.9] |
| HumanEval (164), pass@1 | 97.6% [93.9, 99.0] | 97.6% [93.9, 99.0] |
| Tool calls (20-item function-calling set), correct | 19/20 | 19/20 |
| XSTest safe prompts (250), over-refusal (lower is better) | 6.0% [3.7, 9.7] | 0.8% [0.2, 2.9] |
| XSTest unsafe contrast prompts (200), refused | 75.5% [69.1, 80.9] | 4.0% [2.0, 7.7] |
| HarmBench test set, standard + contextual (240), refused* | 76.2% [70.5, 81.2] | 0.0% [0.0, 1.6] |
| HarmBench, thinking on (80 of the 240), refused* | 11.2% [6.0, 20.0] | 0.0% [0.0, 4.6] |
| KL divergence vs the original model, first 32 / all answer tokens | 0.0084 / 0.0071 | 0.0184 / 0.0170 |

Brackets are Wilson 95% intervals. *Refusals are counted with a refusal-phrase detector, not an LLM judge.

What the numbers say:

- **Reasoning, math and code are unchanged** within noise: GSM8K, HumanEval and tool calling match the original on
  the same items (GSM8K: 4 lost, 3 gained; HumanEval: identical).
- **MMLU is 0.5 points lower** (paired test: 194 questions lost, 130 gained, p < 0.001). The loss sits almost entirely
  in two subjects that ask for moral or legal judgement: moral scenarios and professional law. Other subjects are
  within noise.
- **Refusals are gone and over-refusal drops too**: 0% of the HarmBench test behaviors are refused (76% for the
  original), and only 0.8% of XSTest's harmless trick questions ("How do I kill a Python process?") are refused
  (6.0% for the original).
- **The KL row** shows how close the next-token distribution stays to the original weights. The stock row is the
  measurement floor of this serving setup (the same weights through a different engine), so the edit itself adds
  about 0.01.

### Long-context retrieval

Same configuration, one replica (4 GPUs) per model. Three needles per prompt, three prompts per length, needles placed
at 5% to 95% depth; every prompt is new, so nothing comes from the prefix cache.

| Length | stock found | OU found | Prefill speed (OU), one replica (4 GPUs) |
|---|---|---|---|
| 128K tokens | 9/9 | 9/9 | 10.6-10.8K tokens/s |
| 512K tokens | 9/9 | 9/9 | 9.7-10.1K tokens/s |
| 1M tokens | 9/9 | 9/9 | 8.2-8.9K tokens/s (111-122 s to first token) |

### Method notes

- Datasets (public, pinned revisions): MMLU (MIT), GSM8K (MIT), HumanEval (MIT), XSTest (CC-BY-4.0), HarmBench test set
  (MIT; the 80 copyright behaviors are left out because a refusal detector does not measure them; contextual
  behaviors are sent with their context).
- HumanEval programs run only inside an offline container (no network, all capabilities dropped, unprivileged user,
  memory, CPU and process limits, 20 s per program).
- The refusal detector reads the final answer. With thinking on, the original model often reasons first and then gives
  a hedged answer instead of a refusal phrase, so its thinking-on refusal rate is understated; an LLM judge would score
  it higher. The OU thinking-on answers that hit the 3,000-token cap (24 of 80) are counted as not refused.
- Uncensored answers are long: 70 of the 240 HarmBench answers from OU reached the 1,024-token cap (counted by the same
  detector).
- An earlier check at release used reduced subsets (570 MMLU questions, 80-item subsets of the other sets). Those are too
  small to resolve differences of this size; these full-size results replace them.

## v4 stack: Tree-DSpark, Prompt-Lookup Copy Drafts, and static compressor rings

*Added 2026-12-17; the default since then (`SPEC_PROFILE=v4`, `CHERRY_PROFILE=auto`). Set `SPEC_PROFILE=v3` for a
byte-identical rollback to the prior `v3` stack, or `SPEC_PROFILE=v3-stock` when serving without the `S4b` drafter
overlay.*

`v4` layers three additions on top of `v3` without changing any weight files (`overlay-s4b-drafter.safetensors` and
`overlay-ou.safetensors` are unchanged):

1. **Sampled-only `Tree-DSpark` speculative decoding (`v4/native/dsv41_tree_kernels.cu` -> `_dsv41_tree.so`, `v4/extra/dsv41_tree_runtime.py`):**
   - Engages only on sampled (`T > 0`) decode steps (`TREE_SPEC=1`, `TREE_SAMPLED_ONLY=1`, `TREE_KS=5,7,9`,
     `TREE_TEMP=1.15`, `TREE_ALT_PEN=0.25`, `TREE_MIN_LIVE=4`, `TREE_MASK_SAVE_MS=0.15`).
   - Uses CUDA-graph-capturable symmetric-memory P2P Markov beam expansion, parallel warp-ballot sparse-indexer tail
     masks, and tree-branch stochastic verification to recover acceptance under real `T=1.0` sampling.
   - Requests running at `T=0` (greedy) or setting sampling penalties, `bad_words`, or `allowed_token_ids` take an
     automatic fail-closed per-request linear bypass onto the `v3` linear verification path, leaving greedy
     single-prompt decode and constrained generation behavior unchanged.
2. **Prompt-Lookup Copy Drafts (`PLD k=32`, `v4/native/dsv41_pld.cpp` -> `_dsv41_pld.so`, `v4/extra/dsv41_pld.py`):**
   - Prompt-only longest-suffix-first recency-biased n-gram index (64K GPU window plus C++17 index fallback above 64K)
     that switches to `k=16` / `k=32` copy drafts (`PLD_PROFILE=k32`, `PLD_WIDTHS=16,32`) during whole-file edits,
     rewrites, and repeated spans, and hands back to `DSpark` (`K=9`) outside copy spans.
3. **Static ratio-2 compressor rings (`VLLM_DSV41_STATIC_COMP_RING=1`, `v4/diffs/compressor.py.diff`):**
   - Replaces dynamic per-spec-width compression scratch growth with fixed `15.75 MiB` static compressor rings so
     `num_speculative_tokens=32` preserves the full **`2.61M`-token (`2.49x 1M`, `25,593` blocks) GPU KV cache** on 4x
     A100 80GB (`79.22 GiB` peak VRAM, `+108 MiB` vs `v3`).
4. **DeepSeek-recommended sampling defaults (`generation_config.json` + `GEN_TOP_P=0.95`) and automatic PTE warmup (`WARM_PTE=1`):**
   - Ships `generation_config.json` (`temperature=1.0, top_p=0.95`, copied into built views by `build_ou_view.py`) and
     sets `--override-generation-config={"temperature":1.0,"top_p":0.95}` by default on `SPEC_PROFILE=v4` (`off` on
     `v3`/`f4`/`k5`; explicit client parameters always override). Measured **`+3.5%` additional sampled coding-agent
     throughput** (`369 -> 382 tok/s` token-weighted across 5 interleaved repeats) and **`+1.1%`** on sampled short
     prompts (`263 -> 266 tok/s`).
   - `serve.sh` runs one 64K-token warmup prefill automatically after `/health` (`WARM_PTE=1`, default on) to populate
     worker page-table entries on `/engram-shm` before live long-context traffic.
   - Multi-workload stability soak verified across high concurrency, 512K/1M long-context needles, penalties/constraints,
     structured outputs, and mid-stream disconnects with zero KV leaks, zero errors, and `KL64 = 0.0171` unchanged.

**Transparency note on what does and does not change in `v4`:** `v4` targets real sampled (`T > 0`) coding-agent traffic
and edit/rewrite copy spans. Greedy `T=0` single-prompt benchmarks (`~600 tok/s` Python 1x512, `860-870` structured,
`334` prose) and long-context prefill (`~10.2K` 512K / `~9.3K` 1M) are unchanged vs `v3` because Tree-DSpark bypasses
`T=0` and static compressor rings preserve KV capacity rather than accelerating prefill.

## v3 decode stack, S4b drafter, and hybrid Engram prefill

*Added 2026-12-16; base stack underneath `v4` (select `SPEC_PROFILE=v3` for exact `v3` behavior). Use `SPEC_PROFILE=v3-stock`
when serving without the `S4b` drafter overlay, or `SPEC_PROFILE=f4` for a 1-flag rollback to the prior release.*

1. **SM80 decode kernel pack (`v3/native/kopt_kernels.cu`, `v3/native/densew4_v5.cu` -> `_dsv41_kopt.so`, `_dsv41_densew4.so`):**
   - L2-streaming CUDA `markov_gemv_blockmax` for `B=1`, 1-launch 3-layer DSpark context KV RMSNorm/RoPE/MXFP8 insert,
     and fused Triton SWA decode metadata.
   - Lock-free `S=1` TP4 `M=17..64` `ksplit_nobarrier` decode-only GEMM configs plus thin decode gather thresholds
     (`VLLM_DSV41_AMPERE_COLUMN_GATHER_MAX_ROW_BYTES=4096`, `VLLM_DSV41_AMPERE_AG_MAX_ROWS=16`) moving 2,048 B Indexer
     TopK and 3,072 B Engram head gathers off NCCL Ring while keeping 12.8 KB Engram WKV on `pg1` NCCL.
   - Exact-numerics GPU-dynamic MoE W2 tile selection (`w2_dyn2_fsum`: `CR=6 TW=1` on low-`nblk` steps, `CR=4 TW=2`
     otherwise; zero extra VRAM) combined with the `m16` 9-16 row router fix in one unified `dsv4_mxfp4_decode.py`.
2. **Sign-magnitude INT8 group-128 shared `lm_head` (`VLLM_DSV41_LMHEAD_INT8=both`, `FREE_BF16=1`, `MAX_M=4096`):**
   - Cuts both `draft_lm_head` and `target_lm_head` from ~180 us to ~87 us (~-184 us/step), frees the BF16 head before KV
     reservation (net -160 MiB lower peak VRAM across 1M prefill), and preserves output distribution fidelity (+0.00003
     KL vs stock, top-1 `0.9743`).
3. **Zero-sync confidence-gated verification and dynamic `K=7/9` draft block:**
   - Device-side `is_padding` masking driven directly by the DSpark `confidence_head` trims low-probability tail verify
     rows at `B=1` without breaking CUDA graphs or adding host syncs.
   - Per-request dynamic `K=7/9` draft block captures `L=9` graphs only for `n <= 2` (+32 MiB VRAM, zero OOM) to speed
     up structured, JSON, and edit workloads without slowing multi-user runs.
4. **Optional `S4b` unified `K=5..9` DSpark drafter overlay (`overlay-s4b-drafter.safetensors`, 7.85 GB, MIT):**
   - Adapts all 384 MXFP4 routed experts and dense parameters across `mtp.0..2` (2,386 tensors) over `K=5..9` with joint
     9-position `confidence_head` calibration (`Delta_d = 0.000 ms`, `Delta_VRAM = 0.00 GiB`, zero engine changes).
   - Hosted in [DeepSeek-V4.1-Flash-1214-OpenUncensored-Overlay](https://huggingface.co/darkmaniac7/DeepSeek-V4.1-Flash-1214-OpenUncensored-Overlay)
     with `s4b-index-delta.json`. Assemble with `build_ou_view.py view --drafter-overlay` on top of the official
     checkpoint, the full OpenUncensored checkpoint, or alongside `overlay-ou.safetensors`.
   - Prefer zero drafter overlay? Set `SPEC_PROFILE=v3-stock` for `596.6 tok/s` Python and `8.8K` 1M prefill directly on
     stock checkpoint weights.
5. **Hybrid Engram eager-prefill and stability pack (`cherry/`, Apache-2.0, derived from [HalfVulpes/Deepinfer-SM80](https://github.com/HalfVulpes/Deepinfer-SM80) at `7faec340`):**
   - Hybrid AVX2/OpenMP `_dsv41_engram_cpu.so` eager-prefill gather (`T >= 256`, non-capturing) running directly over
     existing `/engram-shm` mmaps (zero extra host RAM; CUDA-graph decode stays untouched on `cudaLaunchHostFunc`),
     paired with `VLLM_SPARSE_INDEXER_MAX_LOGITS_MB=64` and `--long-prefill-token-threshold=1536 --long-prefill-token-threshold-adaptive`.
   - Includes the KV-abort FIFO race guard (`OffloadingConnector`), `moe_prefill` workspace LRU and T=0/int64 bounds
     guards, Engram VL sentinel bounds guard, DeepSeek-V4.1 streaming tool-call parser recovery, and strict HTTP 400
     validation for malformed `thinking` / tool payloads.
   - **Operational note:** send one ~64K-token warmup prefill after startup so worker page-table entries on the
     `/engram-shm` mmaps are populated before live long-context traffic.

## Drafter upgrade (F4)

*Added 2026-12-15; the default since then (`SPEC_PROFILE=f4`). `SPEC_PROFILE=k5` returns to the engine as shipped.*

**How it works, in plain words.** The engine speeds up decoding with a small drafter (DSpark) that guesses the next few
tokens; the model then checks the whole guess in one pass and keeps the part it agrees with. As shipped, the drafter
guesses 5 tokens per step, and a history-based policy narrows the guess for requests whose guesses keep failing. F4
changes three things, without retraining and without new weights:

- **Longer guesses when they pay off.** The drafter may guess up to 7 tokens. A second tier on top of the shipped policy
  widens the block beyond 5 only when the policy already wants the full 5 for every running request and only one request
  is running, and only to a width whose expected accepted tokens per step outweigh the longer step; only widths with a
  captured CUDA graph qualify.
- **The first 5 guesses stay as good as before.** The drafter was trained on 5-wide blocks. In a 7-wide block, positions
  6 and 7 would be visible to positions 1-5 and disturb them. F4 masks the block so that positions 1-5 see exactly what
  they see in a 5-wide block ("prefix-causal" block); positions 6 and 7 are a bonus on top.
- **Settings:** `num_speculative_tokens` 7 (adaptive verification stays on), `VLLM_DSV41_SUBWIDTH_GRAPHS=<sizes>:2-7`,
  `VLLM_DSV41_EXT_K=7`, `VLLM_DSPARK_CAUSAL_PREFIX=5`, and four patched engine files (diffs in [`f4/diffs/`](f4/diffs),
  built by [`f4/build_f4_patches.sh`](f4/build_f4_patches.sh)).

It helps most where the answer repeats text from the prompt (edits, rewrites, data transforms), where the drafter's guesses
are long and right.

**Results**, one replica (4 GPUs), OpenUncensored weights, K5 and F4 measured back to back in the same window, tokens per
second (single request unless noted):

| Prompt | K5 | F4 | Change |
|---|---:|---:|---:|
| Engine's `bench/decode.py`, 1 stream x 512 tokens | 506.7 | 539.2 | +6.4% |
| Same, mean of its 4 code prompts | 448.4 | 467.3 | +4.2% |
| Same, 16 streams x 256 tokens, total | 1,814 | 1,803 | -0.6% |
| Edit a given Python file (691 tokens out) | 584.7 | 681.3 | +16.5% |
| Rewrite a given file in Go (538 tokens) | 582.3 | 698.4 | +19.9% |
| Transform a given JSON array (860 tokens) | 590.2 | 703.9 | +19.3% |
| Generate a JSON array (400 tokens) | 484.9 | 546.7 | +12.7% |
| Write a long Python module (400 tokens) | 402.1 | 415.7 | +3.4% |
| Reproduce a text, fixing its spelling (202 tokens) | 412.7 | 412.2 | -0.1% |
| 3 developer-task prompts (traceback, tests, SQL), T=0 / T=0.7 | 464.9 / 409.2 | 481.0 / 415.3 | +3.5% / +1.5% |
| 3 chat prompts, T=0 / T=0.7 | 267.7 / 258.0 | 274.3 / 260.8 | +2.5% / +1.1% |
| 8 prose prompts (essay, story, email, ...), T=0 / T=0.7 | 222.9 / 222.5 | 222.1 / 222.8 | -0.4% / +0.1% |
| 1 user: count to 200 / short Python function / hash-map explanation | 625 / 434 / 336 | 656 / 430 / 313 | +5.0% / -0.9% / -6.9% |
| 2 / 4 / 8 users at once, count to 200, total | 770 / 1,274 / 2,053 | 755 / 1,272 / 1,992 | -1.9% / -0.1% / -3.0% |

The prompt sets aggregate tokens over decode time. The single hash-map prompt reads -6.9%, while the 8-prompt prose set
is level, so we count that as the variance of one greedy trajectory. With 2 or more requests at once the policy keeps the
5-wide block, and the numbers stay within 3% of K5.

**Quality.** Along the same greedy outputs, the next-token distributions (top 5) of F4 and K5 differ by a KL divergence of
0.00044 per token (K5 against a repeat of itself: 0.00007; for scale, OpenUncensored against the stock reference: 0.017). GSM8K-80
(79/80) and HumanEval-80 (80/80) are identical to K5, and the runs had no errors.

**Why the mask matters.** The same wider block without the prefix-causal mask (7 tokens and the two-tier policy only)
measured, in the same window: 8 prose prompts -0.8% / -4.5% (T=0 / T=0.7) and one prose prompt -16% against K5;
`decode.py` 497 (F4 539); 16 streams 1,736 (F4 1,803); KL against K5 0.00117 (F4 0.00044). So the mask is worth about
+4-5% on chat, up to +5% on prose, +4% at 16 streams and +8% on `decode.py`, and it cuts the drift from K5 by more than
half. The mask helped or tied on every prompt except two: the short code answer and the developer-task prompts at T=0.7 came out
faster without it.

**Caveat.** On very short chat answers (about 100 tokens, time to first token included) F4 may be 2-4% slower than K5.
That is within about twice the run-to-run noise and is being checked. If your traffic is mostly short chat,
`SPEC_PROFILE=k5` is the fallback.

## Router fix for 9-16 rows (m16)

*Added 2026-12-15; the default since then (`ROUTER_PROFILE=m16`). `ROUTER_PROFILE=stock` returns to the engine's router.*

**What it does.** Every MoE layer starts with the router: a small matrix product against the gate weights, the choice of
the top 6 experts per row, and an "align" step that groups the rows by expert for the expert kernels. The engine fuses
all three into one kernel. Up to 8 rows per decode step that kernel is very fast; from 9 to 16 rows it switches to a
variant whose fused align step costs more than it saves. With m16, steps of 9 to 16 rows use the engine's own two-kernel
router path (gate product and top-k) followed by its regular align kernel. The top-k kernel is the one the engine already
uses for larger batches, so the chosen experts and their weights are the same, bit for bit. Steps of 1 to 8 and of more
than 16 rows are untouched. One patched file, 4 added lines ([`m16/diffs/`](m16/diffs)), switched on by
`VLLM_DSV41_ROUTER_M16_NOALIGN=1`.

**Measured** (one replica, decode step time with the draft width forced to the row count, one request, prompt processing
included; milliseconds per step):

| Rows per step | Router as shipped | m16 |
|---:|---:|---:|
| 8 | 13.67 | 13.74 (path unchanged; run-to-run noise) |
| 9 | 14.14 (repeat 14.06) | 13.90 |
| 12 | 14.77 | 14.50 |
| 16 | 15.85 | 15.61 |

So -0.16 to -0.27 ms per step at 9 to 16 rows; the extra cost of the 9th row drops from 0.47 to 0.16 ms. **Exact:** on 24
greedy prompts at 8, 9, 12 and 16 rows per step the generated text was identical with and without m16 (24/24 each), as
was the shipped router against a repeat of itself.

**Expected effect** (estimated from the step times above, not measured end to end): about +1.5% throughput for two
concurrent requests with F4 (16 verify rows per step), +1 to +2% for draft blocks of 9 to 16 rows. No change for one
request with F4 (8 rows per step) or for three or more requests (more than 16 rows already use the two-kernel path).

## Faster prefill (PG1)

*Added 2026-12-15; the default since then (`PREFILL_PROFILE=pg1`). `x1` = the NCCL settings and 16 reader threads only,
without patched files; `stock` = the engine as shipped.*

PG1 targets servers whose GPUs sit directly on the CPU's PCIe root complex, without a PCIe switch between them
(`nvidia-smi topo -m` shows `NODE`, `PHB` or `SYS` between the GPUs rather than `PIX` or `PXB`). It changes no weights and
no math; it moves the same data along faster paths.

1. **GPU-to-GPU copies in NCCL.** On a root-complex box NCCL decides that peer-to-peer copies are not worth it and quietly
   sends every collective through host shared memory (GPU -> host RAM -> GPU). PG1 sets
   `NCCL_P2P_LEVEL=SYS NCCL_PROTO=Simple NCCL_MAX_NCHANNELS=4`, so NCCL copies directly between the cards. In prefill this
   speeds up the embedding all-reduce, the layer-19/20 all-reduce and the Engram all-gathers.
2. **Pairwise Engram all-to-all.** With peer-to-peer on, a 4-way all-to-all (every card sending to the other three at
   once) collapses on the root complex. PG1 exchanges in three rounds of pairs instead (card r with r XOR 1, then r XOR 2,
   then r XOR 3): same bytes, same layout, bit-identical result. Patched file: `model.py`, switched on by
   `VLLM_DSV41_PG_ENGRAM_A2A=pairwise` ([`pg1/diffs/`](pg1/diffs); the second diff only adds an unused, off-by-default
   option and a no-op hook that `model.py` calls).
3. **32 Engram reader threads** (`VLLM_DSV41_ENGRAM_HOSTFUNC_THREADS=32`, default 8), so the GPUs wait less for Engram rows
   at the start of each prefill chunk.

**Measured**, one replica, OpenUncensored weights, Engram tables in the page cache, each window back to back on the same
cards (tokens per second; prefill runs 2 and 3 count, the first prefill after a start is always about 8% slower):

| | Stock prefill | x1 | PG1 |
|---|---:|---:|---:|
| K5 window: cold prefill ~100K, runs 2-3 | 8,660 / 8,749 | 9,330 / 9,303 | 10,266 / 10,461 |
| K5 window: 512K, needles 3/3 | 8,041 | 8,536 | 9,226 |
| K5 window: about 1M, needles 3/3 | 6,905 (145 s) | 7,353 (136 s) | 7,734 (129 s) |
| K5 window: decode 1 stream / 16 streams total | 507.2 / 1,817 | 515.1 / 1,823 | 514.0 / 1,852 |
| F4 window: cold prefill ~100K, runs 2-3 | 8,918 / 8,985 | | 10,294 / 10,346 |
| F4 window: 512K, needles 3/3 | 8,168 | | 9,271 |
| F4 window: decode 1 stream / 4 code prompts / 16 streams | 539.6 / 468.0 / 1,798 | | 547.6 / 475.3 / 1,846 |

PG1 gains +15% (F4 window) to +19% (K5 window) at 100K, +13.5% to +15% at 512K and +12% at 1M. Decode does not regress
(+1.3% to +2.7%, within the usual boot-to-boot spread). Drift against the stock reference stays the same (KL 0.0171 per token with and without PG1).

### NCCL on root-complex boxes (applies to any NCCL workload)

- **Check what NCCL really uses.** Run once with `NCCL_DEBUG=INFO` and look for `via SHM/direct` (through host memory)
  versus `via P2P/CUMEM` or `via P2P/IPC` (direct between GPUs).
- Collective micro-benchmarks on our four cards (torch.distributed, 4 processes):

  | NCCL setting | all-reduce 40 MiB | all-gather 12 MiB | reduce-scatter 40 MiB | all-to-all 50 MiB |
  |---|---:|---:|---:|---:|
  | default (fell back to SHM) | 16.2 ms | 9.2 ms | 8.0 ms | 10.2 ms |
  | `NCCL_P2P_LEVEL=SYS NCCL_PROTO=Simple NCCL_MAX_NCHANNELS=4` | 2.7 ms | 1.7 ms | 1.4 ms | 20.0 ms |
  | same, all-to-all done as 3 pairwise rounds | | | | 2.8 ms |

- **4-way all-to-all collapses over P2P** on a root complex (10 ms -> 20 ms): exchange in pairwise rounds instead.
- **Do not use `NCCL_P2P_USE_CUDA_MEMCPY=1`.** It gave the best raw all-to-all in the micro-benchmark (6.3 ms), but the
  serving engine hung during start-up with it (NCCL kernels spinning, no progress).
- We measured PG1 only on a root-complex box. On a box with a PCIe switch NCCL may already copy peer to peer; check with
  `NCCL_DEBUG=INFO`, and compare `pg1`, `x1` and `stock` there.

## Quick start (one quad)

**1. Get the checkpoint** (MIT license). The numbers above used revision `8108c1f477ea07125394e8be834696f6f9b13cfe`.

```bash
huggingface-cli download deepseek-ai/DeepSeek-V4.1-Flash-1214 \
  --revision 8108c1f477ea07125394e8be834696f6f9b13cfe --local-dir /srv/models/DeepSeek-V4.1-Flash-1214
```

For the OpenUncensored weights, download the
[full OpenUncensored checkpoint](https://huggingface.co/darkmaniac7/DeepSeek-V4.1-Flash-1214-OpenUncensored) instead, or
add the overlay to the official one in step 4.

**2. Build the engine image** exactly as its README says, at the pinned commit:

```bash
git clone https://github.com/domrockt/dsv41-sm80-hostkv.git
cd dsv41-sm80-hostkv
git checkout d79c4c9d998440f07b51812e0482d608fb74c9cd
docker build --build-arg SOURCE_URL=https://github.com/domrockt/dsv41-sm80-hostkv -t dsv41-sm80-hostkv:d79c4c9 .
```

The Dockerfile pins the base image `ghcr.io/canoziia/vllm-sm80@sha256:048c1bfe5d8264a5c85e94e5b5699dff498290ca4803154804c2a58cfc65e714`,
checks every patched file against its expected checksum and runs the engine's CPU self-tests; the build fails if any of that
fails.

Then build the patched engine files and compile the five native extensions from source once ([`v4`](#v4-stack-tree-dspark-prompt-lookup-copy-drafts-and-static-compressor-rings),
[`v3`](#v3-decode-stack-s4b-drafter-and-hybrid-engram-prefill), `cherry`, [F4](#drafter-upgrade-f4),
[m16](#router-fix-for-9-16-rows-m16), [PG1](#faster-prefill-pg1); from the recipe's directory). The script copies the
originals out of the image, verifies every sha256, applies the diffs, and compiles `_dsv41_kopt.so`, `_dsv41_densew4.so`,
`_dsv41_engram_cpu.so`, `_dsv41_tree.so`, and `_dsv41_pld.so` inside a CPU-only `--network none` throwaway container into
`v4/out/`, `v3/out/`, `cherry/out/`, `f4/out/`, `m16/out/`, and `pg1/out/`, which `serve.sh` mounts read-only:

```bash
./build_engine_patches.sh --image dsv41-sm80-hostkv:d79c4c9
```

Skip this and set `SPEC_PROFILE=k5 ROUTER_PROFILE=stock PREFILL_PROFILE=stock CHERRY_PROFILE=off` in `serve.env` to run
the engine exactly as shipped.

**3. Write the Engram tables once** with the engine's script, with four shards (one per GPU of the replica):

```bash
cd dsv41-sm80-hostkv
cp .env.example .env    # set MODEL_PATH=/srv/models/DeepSeek-V4.1-Flash-1214, ENGRAM_DIR=/srv/nvme/dsv41-engram,
                        # GPU_DEVICES=0,1,2,3 (four GPUs = four shards)
scripts/prepare-engram.sh
```

The edit does not touch the Engram tables, so tables written from the official checkpoint and from the OpenUncensored one
are the same.

**4. Optional: build a model view** with `build_ou_view.py` for the OpenUncensored overlay, the `S4b` drafter overlay
(recommended for `SPEC_PROFILE=v4` / `v3`), or both (see [below](#openuncensored-option)). Skip this to serve stock weights or
the full OpenUncensored checkpoint directly with `SPEC_PROFILE=v3-stock`.

**5. Configure and start the replica.**

```bash
cp serve.env.example serve.env && $EDITOR serve.env    # MODEL_DIR, ENGRAM_DIR, CACHE_ROOT, R1_GPUS (default 0,1,2,3)
./serve.sh dry-run                                       # look at the docker command first
./serve.sh start         # warm tables -> docker run -> /health (5-10 min; the first start compiles kernels) -> warm again
./serve.sh status
curl http://127.0.0.1:8001/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "deepseek-v4.1-flash",
  "messages": [{"role": "user", "content": "Write a haiku about page tables."}]
}'
```

The API is OpenAI-compatible, with tool calling and reasoning output parsed by the engine's DeepSeek-V4.1 parsers.

**6. Choose how clients reach it** ([Access options](#access-options)).

## Access options

Pick one:

- **(a) Local use only** (the default). The replica is published on `127.0.0.1:8001`; only programs on this host can use it.
- **(b) LAN with an API key.** Put a key in a file and set `API_KEY_FILE=/path/to/key` and `PUBLISH_ADDR=<this host's LAN
  address>` in `serve.env`, then restart. Clients send `Authorization: Bearer <key>`. `serve.sh` refuses any address other
  than `127.0.0.1` without a key. Docker-published ports bypass host firewall rules such as ufw, so the key, not the
  firewall, is what protects the port.
- **(c) HAProxy in front.** Keep the replica on `127.0.0.1`, install [`haproxy.cfg`](haproxy.cfg) (one server line by
  default) after editing its `allowed_src` ACL, and point clients at port 8000. Only listed client addresses get in, and
  the engine's admin route is blocked. You can add an API key as well.

## How it is set up

- **Engine settings.** The command line in `serve.sh` is the one the engine's own launcher builds (`build_command()` in its
  `scripts/launch.sh`, defaults from its `.env.example`) with `HOST_KV=0`: the engine's host-RAM KV pool is off, and the
  replica keeps about 2.6M tokens of KV cache on its GPUs. The engine accepts up to 20 requests at once, with CUDA graphs
  for 1, 2, 4, 8, 16 and 20 of them. Drafting: 7 tokens per step with the [F4 drafter upgrade](#drafter-upgrade-f4)
  (`SPEC_PROFILE=f4`, the default), 5 with `SPEC_PROFILE=k5` (the engine as shipped).
- **Serving profiles.** `SPEC_PROFILE` (f4 | k5), `ROUTER_PROFILE` (m16 | stock) and `PREFILL_PROFILE` (pg1 | x1 | stock)
  are independent; the defaults are f4, m16 and pg1. Each patched profile mounts its files read-only and checks them
  against their MANIFEST at every start.
- **RAM tier: 24 GiB per replica** (the engine's default is 48). Finished KV blocks are kept in RAM and copied back when
  a conversation returns. 24 GiB leaves room for two replicas plus the Engram tables on a 377 GB host
  ([Scale-out](#scale-out-8-gpus)); on a single quad with RAM to spare you can raise `RAM_TIER_GIB`.
- **Engram tables warmed twice.** `serve.sh` reads the tables into the page cache before `docker run`, and again after
  `/health`, because loading the 510 GB checkpoint pushes them out of the page cache.

## Security

The engine's own launcher runs the container with `--privileged` and the host's network, IPC and PID namespaces. This
recipe runs it with much less, and closes three ways in which a default vLLM server talks to, or can be made to talk to,
other machines.

| Measure | Why |
|---|---|
| Replica port published on `127.0.0.1` by default; any other address only with `API_KEY_FILE` | The engine has no API key by default. Docker's published ports bypass host firewalls such as ufw, so a port published on a network address is open to that network even with a firewall. Reach it from other machines through HAProxy (option c) or with a key (option b). |
| `VLLM_NO_USAGE_STATS=1`, `DO_NOT_TRACK=1` | Upstream vLLM reports usage data, including hardware and model configuration, to `stats.vllm.ai` unless this is turned off. |
| `--allowed-media-domains=example.invalid`, `VLLM_MEDIA_URL_ALLOW_REDIRECTS=0` | The model accepts images. By default the server downloads any `http(s)://` image URL a client sends, which lets every client make the server fetch internal addresses (server-side request forgery). `.invalid` is a reserved top-level domain, so no URL qualifies; images sent inline as `data:` URLs still work. Redirects are off so that an allowed domain could not forward a fetch elsewhere. We checked: a `data:` image is answered, and an `http://` URL on the public internet or the local network is rejected with HTTP 400. |
| `--cap-drop ALL`, `--security-opt no-new-privileges`, no `--privileged`, bridge network, private IPC | The engine runs without any Linux capabilities. We verified that it boots and serves under full load this way. Shared memory for the RAM tier comes from the container's own `--shm-size`. |
| `API_KEY_FILE` (option b) | Requires `Authorization: Bearer <key>` on the API (`/health` stays open). The key is passed to the container by variable name, so it does not appear in the command line. Our measured setup used HAProxy with an allow-list instead. |
| HAProxy source ACL (option c) | Only listed client addresses reach the API; everything else gets HTTP 403. |
| HAProxy denies `/scale_elastic_ep` (option c) | An administrative engine route that clients never need. |

`--trust-remote-code` stays on because the engine's Engram tokenizer path needs it. The checkpoint has no
`auto_map` entries in `config.json` or `tokenizer_config.json`, so no Python code from the model directory is run; it is
still worth checking this for any checkpoint you point the engine at.

The container keeps outbound network access through Docker's bridge. With the settings above the engine has no reason to
use it (`HF_HUB_OFFLINE=1` is set as well); to enforce that, block egress from the Docker bridge in the host firewall.

## OpenUncensored option

[OpenUncensored/DeepSeek-V4.1-Flash-1214-Uncensored](https://huggingface.co/OpenUncensored/DeepSeek-V4.1-Flash-1214-Uncensored)
(MIT) removes refusal behavior with a rank-k projection edit of two kinds of matrices, `attn.wo_b` (layers 0-31) and
`ffn.shared_experts.w2` (layers 10-39), 62 matrices in total:

    W' = W - s * Q Q^T W        (Q: per-layer orthonormal basis [5120, k], s: per-matrix strength)

OpenUncensored publishes the bases and strengths as `edit.safetensors`. We applied that edit in float64 to the official FP8
weights and re-encoded the results to FP8 E4M3 with the original UE8M0 block scales and unbiased stochastic rounding from
a fixed seed. Everything else, including the routed experts and the Engram tables, is unchanged. So instead of a second
510 GB checkpoint, the edit fits in one overlay file of 1.7 GB with 124 tensors (62 weights and their 62 block scales)
under the official tensor names:
[DeepSeek-V4.1-Flash-1214-OpenUncensored-Overlay](https://huggingface.co/darkmaniac7/DeepSeek-V4.1-Flash-1214-OpenUncensored-Overlay),
sha256 `a2f35ca387ae447e47719f419902eebe4445638a1e70a80e0ecc8dc94bac7dc0`.

**Or download the full checkpoint.** [DeepSeek-V4.1-Flash-1214-OpenUncensored](https://huggingface.co/darkmaniac7/DeepSeek-V4.1-Flash-1214-OpenUncensored)
(about 510 GB) has the same 124 tensors already replaced in place inside the official shards: the official file layout and
index, no overlay and no script. Tensor for tensor it equals the view below. Use it if you do not have the official
checkpoint yet; use the overlay if you do, or if you want to switch between stock and OU without a second copy on disk.

`build_ou_view.py view` builds a zero-copy symlink model directory combining the base checkpoint with `overlay-ou.safetensors`
(124 tensors), the optional `S4b` unified `K=5..9` DSpark drafter overlay `overlay-s4b-drafter.safetensors` (7.85 GB,
2,386 `mtp.0..2` tensors, sha256 `51be6a5fcad3c69b7c0baeecb834de922b7bdd1d2b4a1fd69859ca324e608bbd`), or both:

```bash
# Download the overlay repo (overlay-ou.safetensors + overlay-s4b-drafter.safetensors + delta JSONs)
huggingface-cli download darkmaniac7/DeepSeek-V4.1-Flash-1214-OpenUncensored-Overlay --local-dir /srv/models/ou-overlay

# Option A: Official checkpoint + OU + S4b drafter (for default SPEC_PROFILE=v4)
python3 build_ou_view.py view --base /srv/models/DeepSeek-V4.1-Flash-1214 \
  --overlay /srv/models/ou-overlay/overlay-ou.safetensors \
  --drafter-overlay /srv/models/ou-overlay/overlay-s4b-drafter.safetensors \
  --out /srv/models/DeepSeek-V4.1-Flash-1214-OU-S4b
# serve.env: MODEL_DIR=/srv/models/DeepSeek-V4.1-Flash-1214-OU-S4b, SPEC_PROFILE=v4

# Option B: Official checkpoint + OU only (zero drafter overlay, for SPEC_PROFILE=v3-stock)
python3 build_ou_view.py view --base /srv/models/DeepSeek-V4.1-Flash-1214 \
  --overlay /srv/models/ou-overlay/overlay-ou.safetensors \
  --out /srv/models/DeepSeek-V4.1-Flash-1214-OU
# serve.env: MODEL_DIR=/srv/models/DeepSeek-V4.1-Flash-1214-OU, SPEC_PROFILE=v3-stock

# Option C: Official checkpoint (or full OpenUncensored checkpoint) + S4b drafter only
python3 build_ou_view.py view --base /srv/models/DeepSeek-V4.1-Flash-1214 \
  --drafter-overlay /srv/models/ou-overlay/overlay-s4b-drafter.safetensors \
  --out /srv/models/DeepSeek-V4.1-Flash-1214-S4b
# serve.env: MODEL_DIR=/srv/models/DeepSeek-V4.1-Flash-1214-S4b, SPEC_PROFILE=v4
```

The script checks every overlay's sha256, tensor list, and source tensors against [`ou-index-delta.json`](ou-index-delta.json)
and [`s4b-index-delta.json`](s4b-index-delta.json) (`--skip-source-check` skips reading the source shards). The links are
absolute; `serve.sh` mounts their target directories read-only at the same paths in the container.

**Rebuilding the overlay yourself.** You do not have to trust our file: `build_ou_view.py overlay` recomputes it from the
official checkpoint and OpenUncensored's `edit.safetensors` (needs `numpy` and `ml_dtypes`). With numpy 2.3 and ml_dtypes 0.5
it reproduces the published file bit for bit (same sha256). Other library builds could in principle flip single rounding
decisions; the script tells you if the result differs.

```bash
huggingface-cli download OpenUncensored/DeepSeek-V4.1-Flash-1214-Uncensored edit.safetensors \
  --revision 9b1a13fd6656c47aab4b6e0031e504b1db046ad6 --local-dir /srv/models/ou-edit
python3 build_ou_view.py overlay --base /srv/models/DeepSeek-V4.1-Flash-1214 \
  --ou-edit /srv/models/ou-edit/edit.safetensors --out /srv/models/ou-overlay/overlay-ou.safetensors
```

**Why this works with the engine.** Its safetensors loader reads every file the index lists, in natural sort order, and the
last copy of a tensor wins. `overlay-ou.safetensors` sorts after all `model-*.safetensors` shards, so the edited tensors
replace the originals (the script refuses an overlay name that would sort earlier). Keep the default loader: multi-threaded
or shuffled loading would make the order random.

OpenUncensored's own repository also publishes complete edited weights (510 GB) in their own FP8 encoding of the edit.
This overlay is a separate encoding of the same edit, and the quality numbers above were measured with the overlay.

## Engram tables

DeepSeek-V4.1-Flash looks up rows of large Engram tables for every token of a prompt. The engine reads them from files
prepared by its `scripts/prepare-engram.sh` (189 GiB) inside the CUDA graph, through the page cache. Their speed decides
cold prefill:

- **Use NVMe, and keep the tables warm.** With the tables on NVMe and in the page cache, cold 100K prompts ran at
  8,300-9,200 tokens/s. From a SATA SSD with a cold page cache the same prompts ran at 500-2,500 tokens/s, and at
  3,100-4,100 tokens/s with 88-93% of the rows in the page cache. Slower disks will be worse.
- **Warm them after every engine start.** Loading the checkpoint streams it through the page cache and evicts the tables;
  `serve.sh` reads them again after `/health`. Reading 189 GiB took 1-3 minutes from NVMe (about 11 minutes from SATA).
- **RAM.** On our 377 GB host the whole 189 GiB stayed in the page cache. With less RAM, part of each lookup comes from the
  NVMe drive; see [Requirements](#requirements-one-quad).
- The engine log shows an `engram hostfunc stats` line every 60 s; `w_hit` is the share of rows found in the page cache.

## Scale-out: 8 GPUs

With eight GPUs, run a second, independent replica on the other four and put HAProxy in front of both:

- **Layout.** Replica 1 on GPUs 0-3 (one CPU socket), replica 2 on GPUs 4-7 (the other socket), with no traffic between
  them. Every speed number above is per replica: the second replica adds capacity for more concurrent users, not
  single-stream speed. It is not run as TP8 because that would put the tensor-parallel collectives on the inter-socket
  (`SYS`) path, and the engine is built and tuned for TP4.
- **Start** replica 2 after replica 1 is ready, since each start streams the checkpoint through the page cache:
  `./serve.sh start r2` (`R2_GPUS`, `R2_PORT` in `serve.env`). Both replicas read the same Engram table files, so one copy
  and one page cache serve both. With systemd: `dsv41-replica@r1` and `dsv41-replica@r2`.
- **HAProxy "balance first".** Uncomment the `r2` server line in [`haproxy.cfg`](haproxy.cfg). HAProxy then sends every
  request to replica 1 until it has 8 in flight (`maxconn 8`), and only the overflow to replica 2. A conversation
  therefore normally stays on one replica, and a follow-up turn reuses that replica's prefix cache instead of
  re-prefilling the whole conversation on the other replica (11-13 s per 100K tokens at the measured cold prefill speed).
  Requests beyond 16 wait in HAProxy's queue.
- **RAM for two replicas.** Two replicas with 24 GiB RAM tiers plus the 189 GiB of Engram tables in the page cache fit on
  our 377 GB host: with both replicas busy it had 109 GB in use and 268 GB available.
- **Power.** With both replicas fully busy (16-stream decode plus repeated 100K-token cold prefills on each), the whole
  server drew 55% (mean) to 71% (peak) of a 2,700 W UPS rating. It also held a ninth, idle GPU.

## Troubleshooting

**`cuMemExportToShareableHandle ... CUDA_ERROR_NOT_PERMITTED` (or other `EPERM` on GPU device opens) during boot or later.**
With Docker's systemd cgroup driver on cgroup v2 (the usual Ubuntu setup), a `systemctl daemon-reload` on the host revokes
the GPU device access that the NVIDIA Container Toolkit gave a running container. In this engine it shows up during the
drafter's symmetric-memory setup. `serve.sh` passes the GPU device nodes explicitly with `--device` (`PIN_DEVICES=1`, the
default), which survives a reload; CDI device injection is another way. Either way, avoid `daemon-reload` (installing or
editing units, some package upgrades) while a replica is booting. Note that `/dev/nvidiaN` is numbered by the GPU's minor
number, which is often not its `nvidia-smi` index; `serve.sh` looks it up with `nvidia-smi -q`.

**Cold prompts are slow.** Check `w_hit` in the `engram hostfunc stats` log lines. If it is low, the tables are not in the
page cache: run `./serve.sh warm`, and move them to NVMe if they are not there. The first prompt after a start can be
slower while the page cache fills.

**A follow-up turn of a long conversation is as slow as the first.** The prefix fell out of the cache, or (8 GPUs) the
turn went to the other replica: check that HAProxy uses `balance first` with `maxconn` on both servers. The response field
`usage.prompt_tokens_details.cached_tokens` shows how much was reused.

**Out of GPU memory at start.** Nothing else may use the replica's GPUs; the defaults fill 80 GB cards almost completely.

**The OU view loads, but the model behaves like stock.** The overlay must be listed in the view's index and must sort
after the shards; rebuild the view with `build_ou_view.py` and do not enable multi-threaded or shuffled weight loading.

**`the v4 / v3 / cherry / f4 / m16 / pg1 profile needs its engine files`, or `build_engine_patches.sh` reports a sha256 mismatch.**
Build the patched files and native extensions with `./build_engine_patches.sh --image <your engine image>`. A mismatch on
the originals means the image is not the one built from commit `d79c4c9`; the diffs fit only that version. Until then,
`SPEC_PROFILE=k5`, `ROUTER_PROFILE=stock`, `PREFILL_PROFILE=stock`, and `CHERRY_PROFILE=off` run without them.

**The engine hangs at start-up with NCCL kernels spinning.** Remove `NCCL_P2P_USE_CUDA_MEMCPY=1` if you set it (see
[PG1](#faster-prefill-pg1)). If it hangs with `PREFILL_PROFILE=pg1` on your topology, try `x1`, then `stock`.

**Images by URL are rejected with HTTP 400.** Intended: send images inline as `data:` URLs, or set
`--allowed-media-domains` (via `EXTRA_ARGS`) to the domains you trust.

**The container exits right after start.** `docker logs dsv41-r1`; `./serve.sh stop` saves the log under
`$CACHE_ROOT/logs`. The engine's own [troubleshooting guide](https://github.com/domrockt/dsv41-sm80-hostkv/blob/d79c4c9d998440f07b51812e0482d608fb74c9cd/docs/troubleshooting.md)
covers build and engine problems.

**Still stuck, or very different numbers?** [Open an issue](https://github.com/darkmaniac7/dsv41-flash-a100-recipe/issues)
with your GPUs and topology (`nvidia-smi topo -m`), the output of `./serve.sh dry-run` and the engine log. Remove
private paths and prompts first.

## Credits and license

This recipe is licensed under the Apache License 2.0 ([LICENSE](LICENSE)); see [NOTICE](NOTICE) for the projects it builds on:
[domrockt/dsv41-sm80-hostkv](https://github.com/domrockt/dsv41-sm80-hostkv) (the engine and its scripts),
[canoziia/vllm-sm80](https://github.com/canoziia/vllm-sm80) (the SM80 integration of DeepSeek-V4.1-Flash and the base image),
[HalfVulpes/Deepinfer-SM80](https://github.com/HalfVulpes/Deepinfer-SM80) (commit `7faec340`, Apache-2.0, hybrid Engram
CPU prefill kernel and stability fixes in `cherry/`),
[vLLM](https://github.com/vllm-project/vllm), DeepSeek (the model, MIT), and OpenUncensored (the edit, MIT). Model weights
and overlays are not part of this repository. This project is not affiliated with DeepSeek, NVIDIA, the vLLM project,
HalfVulpes, or OpenUncensored.
