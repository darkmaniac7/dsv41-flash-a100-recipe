# Changelog

The goal of this recipe is the fastest DeepSeek-V4.1-Flash on 4x A100 80GB. Every serving change that passes our gates
(speed against the previous setup measured in the same window, output drift and evals against it, stability under load)
goes into the repository with a dated entry here. Numbers are for one replica (4 GPUs).

## 2026-12-15: F4 drafter upgrade (now the default)

- **What:** 7-token DSpark drafts with a two-tier width policy and a prefix-causal draft block. No retraining, no new
  weights. Four engine files are patched (diffs in `f4/diffs/`, built by `f4/build_f4_patches.sh`); `serve.sh` uses them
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
