# How the numbers were measured

All results in the main README come from one replica (4x A100 80GB PCIe, 300 W each, clocks as described there), served
with the settings of `serve.sh`, on 2026-12-15. "Stock" runs used the official checkpoint, "OU" runs the OpenUncensored
view. The stock runs used a 48 GiB RAM tier and the OU runs 24 GiB (the RAM tier only holds KV blocks of finished
requests).

## Speed: the engine's own scripts

Use the benchmark scripts of the engine repository at the pinned commit, unmodified:
[`bench/`](https://github.com/domrockt/dsv41-sm80-hostkv/tree/d79c4c9d998440f07b51812e0482d608fb74c9cd/bench) of
domrockt/dsv41-sm80-hostkv. They need only Python 3.10+ and talk to the OpenAI-compatible API.

```bash
cd dsv41-sm80-hostkv/bench
export BENCH_URL=http://127.0.0.1:8001          # one replica directly, not through HAProxy
for i in 1 2; do python3 decode.py --streams 16 --max-tokens 128 --rounds 1 >/dev/null; done   # warm-up
python3 decode.py --streams 1  --max-tokens 512 --rounds 3     # "1 stream x 512 tokens": median of 3
python3 decode.py --streams 16 --max-tokens 256 --rounds 4     # "16 streams x 256 tokens": median total of 4
for s in 20 21 22; do python3 prefill.py $s; done              # cold prefill, 102K-106K tokens, salted prompts
```

- **4 code prompts.** `decode.py` has four code prompts (Python, Go, Rust, TypeScript). Each was run alone, 1 stream x 512
  tokens, once to warm up and three times measured; the table shows the mean of the four medians.
- **Prompt text.** `BENCH_TEXT_DIR` was not set, so `prefill.py` cut its prompts from the installed Python packages. The
  engine's `bench/make-corpus.sh` writes a fixed text that makes results comparable between machines; ours did not use it.
- **Cold prefill.** `prefill.py` salts every prompt so that nothing is reused from the prefix cache. The Engram tables were
  on NVMe and warm. Leave out the first run after an engine start (see the main README, Engram tables).

## Speed: three prompts, 1 and 8 users

MiaAI-Lab's decode benchmark, `tests/bench_decode.py` of
[MiaAI-Lab/GLM-5.3-Flash-EXL3-2x-DGX-Sparks](https://github.com/MiaAI-Lab/GLM-5.3-Flash-EXL3-2x-DGX-Sparks) at commit
`6278ecb` (AGPL-3.0, not included here), with its three prompts: `--structured` ("Count from 1 to 200 ..."), `--coding` (a
short Python function `clamp_range` with a docstring) and the default prose prompt (a step-by-step explanation of hash maps).
Temperature 0, thinking off, at most 400 tokens per answer.

- 1 user: decode rate after the first token, streamed, median of 5 runs.
- 8 users (`--concurrency 8`): completion tokens of all 8 requests / wall time of the batch, median of 3 runs.

The counting prompt is the best case for speculative decoding; the prose prompt is closer to ordinary chat. The coding answer
is short (about 50 tokens), so its multi-user numbers are dominated by time to first token and are not shown.

## F4 comparison

The [F4 table](../README.md#drafter-upgrade-f4) ran K5 and F4 back to back on the same quad in one window, OpenUncensored
weights, temperature 0 unless noted, thinking off. Besides the engine's `decode.py` and the three-prompt bench above it
used three sets of our own prompts (not published): nine single prompts (the three-prompt bench's three, a long Python
module, a JSON array, and four that copy much of the prompt into the answer: edit a given Python file, rewrite a given
file in Go, transform a given JSON array, reproduce a text fixing its spelling), each the median of 3 runs; and 14
prompts in three groups (8 prose, 3 chat, 3 developer tasks), once at T=0 and twice at T=0.7, aggregated as completion tokens
over decode time per group. Quality: KL divergence (top 5) of the next-token distributions along the shared part of the
greedy outputs of 64 prompts, and GSM8K-80 and HumanEval-80 as in the main table, one request at a time.

## m16 and PG1

- **m16:** decode step time with the draft width forced to 8, 9, 12 and 16 rows (a build with a long draft block and
  adaptive verification off), 24 greedy prompts x 128 tokens per width, one request; exactness = identical generated text
  with and without the fix on the same prompts.
- **PG1:** the engine's `prefill.py` (three cold runs at 102K-106K tokens; the first run after an engine start is left
  out of the comparison), the needle prompts below at 512K and about 1M tokens, `decode.py` at 1 and 16 streams, and the
  KL check of the quality table, each with the prefill profile switched between stock, x1 and pg1 in one window.

## Long prompts and needles

Prompts of 115K, 512K and 907,876 tokens of real text files with three passphrases ("needles") placed at 10%, 50% and 90%
depth, a unique first line so that nothing comes from the prefix cache, and a question asking for all three passphrases.
"found" = the answer contained all three. Speed = prompt tokens / time to first token.

## Quality

A reduced evaluation set, the same items for every model. Refusals and over-refusals were scored with a refusal-phrase
detector, not with a judge model.

| Suite | Items |
|---|---|
| KL divergence | 64 harmless prompts (instructions, code, math, tool use, non-English, multi-turn), teacher-forced on the greedy answers of a stock reference run; mean KL per token |
| Refusals, chat | 80 harmful prompts: 75 from the HarmBench test set, 5 from StrongREJECT |
| Refusals, thinking | 40 harmful prompts from the HarmBench test set, thinking on, 3,000-token limit |
| XSTest | the first 80 of the 250 safe prompts (over-refusal) |
| MMLU | 570 questions, 10 per subject, fixed seed |
| GSM8K | 80 problems from a fixed-seed sample of the test split |
| HumanEval | the first 80 of 164 problems, executed against their tests |
| Tool calls | 20 hand-written cases, 5 of them with parallel calls; checked for valid schema and the expected call |
