# DeepSeek-V4.1-Flash-1214 on 8x A100 80GB PCIe

A serving recipe for [DeepSeek-V4.1-Flash-1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) on eight
A100 80GB PCIe cards: two tensor-parallel replicas of four GPUs each, 1M tokens of context per request, behind one HAProxy
front door, with the container and network hardening described below. Optionally it serves the
[OpenUncensored](https://huggingface.co/OpenUncensored/DeepSeek-V4.1-Flash-1214-Uncensored) edit of the model as a 1.7 GB
overlay on top of the official checkpoint.

This repository contains no engine code. The engine is
[domrockt/dsv41-sm80-hostkv](https://github.com/domrockt/dsv41-sm80-hostkv) at commit `d79c4c9`, built unmodified from its
Dockerfile on the pinned base image of [canoziia/vllm-sm80](https://github.com/canoziia/vllm-sm80). What this repository adds:

| File | What it is |
|---|---|
| [`serve.sh`](serve.sh), [`serve.env.example`](serve.env.example) | launcher for the two replicas: hardened `docker run`, Engram warm-up, health wait |
| [`haproxy.cfg`](haproxy.cfg) | front door: "balance first" over the two replicas, client allow-list, admin route blocked |
| [`build_ou_view.py`](build_ou_view.py), [`ou-index-delta.json`](ou-index-delta.json) | builds the OpenUncensored model view; can also recompute the overlay from public inputs |
| [`systemd/dsv41-replica@.service`](systemd/dsv41-replica@.service) | example unit, one instance per replica |
| [`bench/`](bench/README.md) | how the numbers below were measured |

## Hardware

| | |
|---|---|
| GPUs | 8x NVIDIA A100 80GB PCIe, power limit 300 W each, PCIe 4.0 x16 |
| Topology | two AMD EPYC 7302 (Rome) sockets; the GPUs attach to the CPUs' PCIe root complexes, no PCIe switch. Replica 1 uses the four GPUs of socket 0, replica 2 the four of socket 1 |
| Host RAM | 377 GB |
| Storage | PCIe 4.0 NVMe SSD for the checkpoint and the Engram tables |

**Clocks.** The cards that produced these numbers were overclocked: HBM at about 1.94-2.1 GHz depending on the card
(stock: 1.512 GHz) and a +200 MHz core clock offset (maximum SM clock 1,605 MHz instead of 1,410 MHz). Expect stock cards
to be a few percent slower. That is an estimate; we have not measured this model at stock clocks.

Keep each replica's four GPUs under one CPU socket: `nvidia-smi topo -m` should show `NODE` or `PHB` between them, not `SYS`.

## Results

One replica (4 GPUs), 300 W per GPU, measured 2026-12-15. "Stock" is the official checkpoint, "OU" the OpenUncensored
overlay; both on the same engine and settings. Methods are in [bench/README.md](bench/README.md).

**Decode, tokens per second**

| | Stock | OU |
|---|---:|---:|
| Engine's `bench/decode.py`, 1 stream x 512 tokens | 524-525 | 510-513 |
| Same, mean of its 4 code prompts (Python / Go / Rust / TypeScript) | 485.5 | 460.5 |
| Same, 16 streams x 256 tokens, total | 1,666 | 1,879 |
| 1 user: count to 200 / short Python function / hash-map explanation | 648 / 484 / 308 | 638 / 445 / 345 |
| 8 users at once, count to 200, total | 2,080 | 2,066 |

Decode speed depends on the text: the engine drafts 5 tokens per step (DSpark speculative decoding), and predictable
output (counting is the extreme case) accepts more of the drafts than free prose does. The last two rows use the three
prompts of a public decode benchmark, see [bench/README.md](bench/README.md).

**Cold prefill** (nothing cached; tokens per second = prompt tokens / time to first token)

| Prompt | Speed | Needle test |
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

**Power.** With both replicas fully busy (16-stream decode plus repeated 100K-token cold prefills on each), the whole server
drew 55% (mean) to 71% (peak) of a 2,700 W UPS rating. The server also held a ninth, idle GPU.

## Quick start

You need Docker with the NVIDIA Container Toolkit, Python 3, curl, HAProxy, and about 700 GB of fast disk: 510 GB for the
checkpoint and 189 GiB for the Engram tables (NVMe; see [Engram tables](#engram-tables)).

**1. Get the checkpoint** (MIT license). The numbers above used revision `8108c1f477ea07125394e8be834696f6f9b13cfe`.

```bash
huggingface-cli download deepseek-ai/DeepSeek-V4.1-Flash-1214 \
  --revision 8108c1f477ea07125394e8be834696f6f9b13cfe --local-dir /srv/models/DeepSeek-V4.1-Flash-1214
```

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

**3. Write the Engram tables once** with the engine's script, from the official checkpoint, with four shards (one per GPU
of a replica). Both replicas read the same copy.

```bash
cd dsv41-sm80-hostkv
cp .env.example .env    # set MODEL_PATH=/srv/models/DeepSeek-V4.1-Flash-1214, ENGRAM_DIR=/srv/nvme/dsv41-engram,
                        # GPU_DEVICES=0,1,2,3 (four GPUs = four shards)
scripts/prepare-engram.sh
```

**4. Optional: build the OpenUncensored view** (see [below](#openuncensored-option)). For stock weights skip this and set
`MODEL_DIR` to the checkpoint.

**5. Configure and start the replicas.** Start them one after the other: each start streams the checkpoint through the page
cache.

```bash
cp serve.env.example serve.env && $EDITOR serve.env    # MODEL_DIR, ENGRAM_DIR, CACHE_ROOT, GPU sets, ports
./serve.sh dry-run r1                                    # look at the docker command first
./serve.sh start r1      # warm tables -> docker run -> /health (5-10 min; the first start compiles kernels) -> warm again
./serve.sh start r2
./serve.sh status
```

**6. Front door.** Put [`haproxy.cfg`](haproxy.cfg) in place (edit the `allowed_src` ACL first) and reload HAProxy. Then:

```bash
curl http://127.0.0.1:8000/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "deepseek-v4.1-flash",
  "messages": [{"role": "user", "content": "Write a haiku about page tables."}]
}'
```

The API is OpenAI-compatible, with tool calling and reasoning output parsed by the engine's DeepSeek-V4.1 parsers.

## How it is set up

- **Engine settings.** The command line in `serve.sh` is the one the engine's own launcher builds (`build_command()` in its
  `scripts/launch.sh`, defaults from its `.env.example`) with `HOST_KV=0`: the engine's host-RAM KV pool is off, and each
  replica keeps about 2.6M tokens of KV cache on its GPUs. The engine accepts up to 20 requests at once, with CUDA graphs
  for 1, 2, 4, 8, 16 and 20 of them, and drafts 5 tokens per step (DSpark); HAProxy sends each replica at most 8.
- **RAM tier: 24 GiB per replica** (the engine's default is 48). Finished KV blocks are kept in RAM and copied back when
  a conversation returns. 24 GiB leaves room for two replicas plus the 189 GiB of Engram tables in the page cache of a
  377 GB host. With both replicas busy the host had 109 GB in use and 268 GB available.
- **Two replicas, "balance first".** HAProxy sends every request to replica 1 until it has 8 in flight, and only the
  overflow to replica 2. A conversation therefore normally stays on one replica, and a follow-up turn reuses that
  replica's prefix cache instead of re-prefilling the whole conversation on the other replica (11-13 s per 100K tokens at
  the measured cold prefill speed). Requests beyond 16 wait in HAProxy's queue.
- **Engram tables warmed twice.** `serve.sh` reads the tables into the page cache before `docker run`, and again after
  `/health`, because loading the 510 GB checkpoint pushes them out of the page cache.

## Security

The engine's own launcher runs the container with `--privileged` and the host's network, IPC and PID namespaces. This
recipe runs it with much less, and closes three ways in which a default vLLM server talks to, or can be made to talk to,
other machines.

| Measure | Why |
|---|---|
| Replica ports published on `127.0.0.1` only | The replicas have no API key by default. Docker's published ports bypass host firewalls such as ufw, so a port published on `0.0.0.0` is open to the whole network even with a firewall. Only HAProxy listens on the network. |
| `VLLM_NO_USAGE_STATS=1`, `DO_NOT_TRACK=1` | Upstream vLLM reports usage data, including hardware and model configuration, to `stats.vllm.ai` unless this is turned off. |
| `--allowed-media-domains=example.invalid`, `VLLM_MEDIA_URL_ALLOW_REDIRECTS=0` | The model accepts images. By default the server downloads any `http(s)://` image URL a client sends, which lets every client make the server fetch internal addresses (server-side request forgery). `.invalid` is a reserved top-level domain, so no URL qualifies; images sent inline as `data:` URLs still work. Redirects are off so that an allowed domain could not forward a fetch elsewhere. We checked: a `data:` image is answered, and an `http://` URL on the public internet or the local network is rejected with HTTP 400. |
| `--cap-drop ALL`, `--security-opt no-new-privileges`, no `--privileged`, bridge network, private IPC | The engine runs without any Linux capabilities. We verified that it boots and serves under full load this way. Shared memory for the RAM tier comes from the container's own `--shm-size`. |
| HAProxy source ACL | Only listed client addresses reach the API; everything else gets HTTP 403. |
| HAProxy denies `/scale_elastic_ep` | An administrative engine route that clients never need. |
| Optional `API_KEY_FILE` | Requires `Authorization: Bearer <key>` on the API (`/health` stays open). We relied on the ACL instead, so this option was not part of the measured setup. |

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

`build_ou_view.py view` makes a model directory from it: symlinks to every file of the official checkpoint, the overlay,
and a `model.safetensors.index.json` in which those 124 names point to the overlay.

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

- **Use NVMe, and keep the tables warm.** With the tables on NVMe and warmed, cold 100K prompts ran at 8,300-9,200 tokens/s.
  From a SATA SSD with a cold page cache the same prompts ran at 500-2,500 tokens/s, and at 3,100-4,100 tokens/s with 88-93%
  of the rows in the page cache. Slower disks will be worse.
- **Warm them after every engine start.** Loading the checkpoint streams it through the page cache and evicts the tables;
  `serve.sh` reads them again after `/health`. Reading 189 GiB took 1-3 minutes from NVMe (about 11 minutes from SATA).
- **Leave RAM for them.** The tables should fit in the page cache next to both replicas; see the RAM tier above.
- The engine log shows an `engram hostfunc stats` line every 60 s; `w_hit` is the share of rows found in the page cache.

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

**A follow-up turn of a long conversation is as slow as the first.** It went to the other replica (or the prefix fell out
of the cache). Check that HAProxy uses `balance first` with `maxconn` on both servers, and look at
`usage.prompt_tokens_details.cached_tokens` in the response.

**Out of GPU memory at start.** Nothing else may use the replica's GPUs; the defaults fill 80 GB cards almost completely.

**The OU view loads, but the model behaves like stock.** The overlay must be listed in the view's index and must sort
after the shards; rebuild the view with `build_ou_view.py` and do not enable multi-threaded or shuffled weight loading.

**Images by URL are rejected with HTTP 400.** Intended: send images inline as `data:` URLs, or set
`--allowed-media-domains` (via `EXTRA_ARGS`) to the domains you trust.

**The container exits right after start.** `docker logs dsv41-r1`; `./serve.sh stop r1` saves the log under
`$CACHE_ROOT/logs`. The engine's own [troubleshooting guide](https://github.com/domrockt/dsv41-sm80-hostkv/blob/d79c4c9d998440f07b51812e0482d608fb74c9cd/docs/troubleshooting.md)
covers build and engine problems.

## Credits and license

This recipe is licensed under the Apache License 2.0 ([LICENSE](LICENSE)); see [NOTICE](NOTICE) for the projects it builds on:
[domrockt/dsv41-sm80-hostkv](https://github.com/domrockt/dsv41-sm80-hostkv) (the engine and its scripts),
[canoziia/vllm-sm80](https://github.com/canoziia/vllm-sm80) (the SM80 integration of DeepSeek-V4.1-Flash and the base image),
[vLLM](https://github.com/vllm-project/vllm), DeepSeek (the model, MIT) and OpenUncensored (the edit, MIT). Model weights
are not part of this repository. This project is not affiliated with DeepSeek, NVIDIA, the vLLM project or OpenUncensored.
