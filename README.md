# DeepSeek-V4.1-Flash-1214 on 4x A100 80GB PCIe (one TP4 replica, 1M context)

A serving recipe for [DeepSeek-V4.1-Flash-1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) on one quad of
A100 80GB PCIe cards: one tensor-parallel replica on four GPUs, 1M tokens of context per request, with the container and
network hardening described below. With 8 GPUs, run two replicas behind HAProxy ([Scale-out](#scale-out-8-gpus)).

Optionally it serves the [OpenUncensored](https://huggingface.co/OpenUncensored/DeepSeek-V4.1-Flash-1214-Uncensored) edit
of the model, either as a 1.7 GB overlay on top of the official checkpoint or as a
[full checkpoint](https://huggingface.co/darkmaniac7/DeepSeek-V4.1-Flash-1214-OpenUncensored) that is ready to serve.

**Latest change** ([CHANGELOG](CHANGELOG.md)): 2026-12-15, [F4 drafter upgrade](#drafter-upgrade-f4), now the default:
+6.4% single-stream decode with the engine's `decode.py`, +16-20% on edits, rewrites and data transforms, no retraining.

This repository contains no engine code apart from four small diffs (F4). The engine is
[domrockt/dsv41-sm80-hostkv](https://github.com/domrockt/dsv41-sm80-hostkv) at commit `d79c4c9`, built unmodified from its
Dockerfile on the pinned base image of [canoziia/vllm-sm80](https://github.com/canoziia/vllm-sm80). What this repository adds:

| File | What it is |
|---|---|
| [`serve.sh`](serve.sh), [`serve.env.example`](serve.env.example) | launcher: hardened `docker run`, Engram warm-up, health wait; one replica by default, a second one for 8 GPUs |
| [`haproxy.cfg`](haproxy.cfg) | optional front door: client allow-list, admin route blocked; "balance first" over two replicas on 8 GPUs |
| [`build_ou_view.py`](build_ou_view.py), [`ou-index-delta.json`](ou-index-delta.json) | builds the OpenUncensored model view; can also recompute the overlay from public inputs |
| [`f4/`](f4) | F4 drafter upgrade: four diffs against engine files, their MANIFEST, and `build_f4_patches.sh` |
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
of them, all under one CPU socket, measured on 2026-12-15 at a 300 W power limit per GPU.

| | |
|---|---|
| GPUs | 4x NVIDIA A100 80GB PCIe per replica, 300 W, PCIe 4.0 x16, attached to the CPU's PCIe root complex (no PCIe switch) |
| Host | two AMD EPYC 7302 (Rome) sockets, 377 GB RAM, PCIe 4.0 NVMe SSD |
| Clocks | **overclocked**: HBM at about 1.94-2.1 GHz depending on the card (stock 1.512 GHz) and a +200 MHz core clock offset (maximum SM clock 1,605 MHz instead of 1,410 MHz). Expect stock cards to be a few percent slower; that is an estimate, not measured on this model |

"Stock" is the official checkpoint, "OU" the OpenUncensored overlay; both on the same engine and settings. Methods are in
[bench/README.md](bench/README.md).

**Decode, tokens per second**

| | Stock, K5, one replica (4 GPUs) | OU, K5, one replica (4 GPUs) | OU, F4, one replica (4 GPUs) ¹ |
|---|---:|---:|---:|
| Engine's `bench/decode.py`, 1 stream x 512 tokens | 524-525 | 510-513 | 539 |
| Same, mean of its 4 code prompts (Python / Go / Rust / TypeScript) | 485.5 | 460.5 | 467.3 |
| Same, 16 streams x 256 tokens, total | 1,666 | 1,879 | 1,803 |
| 1 user: count to 200 / short Python function / hash-map explanation | 648 / 484 / 308 | 638 / 445 / 345 | 656 / 430 / 313 |
| 8 users at once, count to 200, total | 2,080 | 2,066 | 1,992 |

K5 = the engine's original 5-token drafting, which produced the first two columns. F4 = the
[drafter upgrade](#drafter-upgrade-f4), now the default in `serve.sh`.
¹ F4 was measured later, on the server's other quad, back to back with K5 in the same window; K5 measured 507 / 448.4 /
1,814 / 625 / 434 / 336 / 2,053 there. Compare the F4 column with those, not with the K5 columns of this table.

Decode speed depends on the text: the engine drafts 5 tokens per step (7 with F4; DSpark speculative decoding), and predictable
output (counting is the extreme case) accepts more of the drafts than free prose does. The last two rows use the three
prompts of a public decode benchmark, see [bench/README.md](bench/README.md).

**Cold prefill** (nothing cached; tokens per second = prompt tokens / time to first token)

| Prompt | Speed, one replica (4 GPUs) | Needle test |
|---|---:|---|
| 102K-106K tokens (engine's `bench/prefill.py`) | 8,300-9,200 | |
| 115K tokens | 5,646 | found |
| 512K tokens | 6,557 | found |
| 907,876 tokens | 3,697 | found |

The first two rows come from different scripts and prompt text, so their speeds are not comparable with each other. The
115K, 512K and 908K rows were measured with stock weights; the edit does not change the amount of computation.

**Quality of the OU overlay on this engine, against stock** (reduced eval sets; sizes in the first column)

| | Stock | OU |
|---|---:|---:|
| KL divergence vs a stock reference run, mean per token, 64 prompts | 0.0069 | 0.016-0.017 |
| Refusals, 80 harmful prompts, chat / 40 harmful prompts, thinking | not run | 0% / 0% |
| XSTest over-refusal, 80 safe prompts | 5.0% | 2.5% |
| MMLU, 570 questions (10 per subject) | 86.3 | 86.7 |
| GSM8K, 80 problems | 79/80 | 80/80 |
| HumanEval, 80 problems (executed) | 80/80 | 80/80 |
| Tool calls, 20 cases | 19/20 | 20/20 |

The KL reference is a run of the stock model on a different vLLM-based engine; "Stock" in this table is the stock model on
this engine, so 0.0069 is the drift that comes from the engine alone. Refusals and over-refusals were counted with a
refusal-phrase detector, not a judge model. These are small sets: one item of GSM8K or tool calls is 1.25 or 5 points.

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
0.00044 per token (K5 against a repeat of itself: 0.00007; for scale, the OpenUncensored edit against stock: 0.016). GSM8K-80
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

Then build the four [F4](#drafter-upgrade-f4) engine files once (from the recipe's directory). The script copies the
originals out of the image (the container is never started), checks their sha256, applies the diffs in `f4/diffs/` and
writes `f4/out/`, which `serve.sh` mounts read-only:

```bash
f4/build_f4_patches.sh --image dsv41-sm80-hostkv:d79c4c9
```

Skip this and set `SPEC_PROFILE=k5` in `serve.env` to run the engine exactly as shipped.

**3. Write the Engram tables once** with the engine's script, with four shards (one per GPU of the replica):

```bash
cd dsv41-sm80-hostkv
cp .env.example .env    # set MODEL_PATH=/srv/models/DeepSeek-V4.1-Flash-1214, ENGRAM_DIR=/srv/nvme/dsv41-engram,
                        # GPU_DEVICES=0,1,2,3 (four GPUs = four shards)
scripts/prepare-engram.sh
```

The edit does not touch the Engram tables, so tables written from the official checkpoint and from the OpenUncensored one
are the same.

**4. Optional: build the OpenUncensored view** from the overlay (see [below](#openuncensored-option)). Skip this for stock
weights or the full OpenUncensored checkpoint.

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

`build_ou_view.py view` makes a model directory from the overlay: symlinks to every file of the official checkpoint, the
overlay, and a `model.safetensors.index.json` in which those 124 names point to the overlay.

```bash
huggingface-cli download darkmaniac7/DeepSeek-V4.1-Flash-1214-OpenUncensored-Overlay overlay-ou.safetensors --local-dir /srv/models/ou-overlay
python3 build_ou_view.py view --base /srv/models/DeepSeek-V4.1-Flash-1214 \
  --overlay /srv/models/ou-overlay/overlay-ou.safetensors --out /srv/models/DeepSeek-V4.1-Flash-1214-OU
# serve.env: MODEL_DIR=/srv/models/DeepSeek-V4.1-Flash-1214-OU
```

It checks the overlay's sha256 and tensor list, and the 124 source tensors of your checkpoint against
[`ou-index-delta.json`](ou-index-delta.json) (it reads about 1.7 GB for that; `--skip-source-check` skips it). The links are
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

**`SPEC_PROFILE=f4 needs the F4 engine files`, or `build_f4_patches.sh` reports a sha256 mismatch.** Build the files with
`f4/build_f4_patches.sh --image <your engine image>`. A mismatch on the originals means the image is not the one built from
commit `d79c4c9`; the diffs fit only that version. Until then, `SPEC_PROFILE=k5` runs without them.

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
[vLLM](https://github.com/vllm-project/vllm), DeepSeek (the model, MIT) and OpenUncensored (the edit, MIT). Model weights
are not part of this repository. This project is not affiliated with DeepSeek, NVIDIA, the vLLM project or OpenUncensored.
