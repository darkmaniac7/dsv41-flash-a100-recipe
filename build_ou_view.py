#!/usr/bin/env python3
"""Build model views of DeepSeek-V4.1-Flash-1214 for the SM80 engine (OU overlay and/or S4b drafter overlay).

Instead of duplicating the 510 GB checkpoint, a view is a directory of symlinks to the base checkpoint plus one or
two overlay safetensors files and a remapped model.safetensors.index.json:

  - OpenUncensored (OU) overlay (overlay-ou.safetensors, 1.7 GB, 124 tensors): replaces 62 FP8 matrices
    (attn.wo_b of layers 0-31 and ffn.shared_experts.w2 of layers 10-39) and their UE8M0 scales.
  - S4b DSpark drafter overlay (overlay-s4b-drafter.safetensors, 7.85 GB, 2,386 tensors): replaces the mtp.0..2
    DSpark drafter weights for unified K=5..9 speculative decoding with SPEC_PROFILE=v3.

Both overlays touch disjoint tensor sets and can be applied independently or together:
  - Stock + OU overlay (SPEC_PROFILE=v3-stock):           pass --overlay
  - Stock + OU + S4b drafter overlay (SPEC_PROFILE=v3):   pass --overlay and --drafter-overlay
  - Stock (or full OU checkpoint) + S4b drafter overlay:  pass --drafter-overlay

Two subcommands, both read-only on the base checkpoint:

  overlay  (optional) recompute overlay-ou.safetensors from the official checkpoint and OU's edit.safetensors.
           For every edited matrix W (FP8 E4M3 weight with a [32,32]-block UE8M0 scale):
               W' = W - s * B B^T W       (B = OU's per-layer orthonormal basis [5120, k], s = OU's strength)
           applied in float64, then re-encoded to FP8 E4M3 with the original block scales (a scale is raised only
           where the block no longer fits) and unbiased stochastic rounding from a fixed per-tensor seed.
           Needs: numpy, ml_dtypes.

  view     create the view directory: symlinks to the base checkpoint, the selected overlay file(s), and a
           model.safetensors.index.json that maps the overlay tensors to their overlay file(s).
           Verifies source tensors, overlay headers, and overlay sha256 against the index delta JSON(s).
           Needs only the Python standard library.

Examples:
  # Stock + OU + S4b drafter (recommended for SPEC_PROFILE=v3):
  python3 build_ou_view.py view --base /srv/models/DeepSeek-V4.1-Flash-1214 \
      --overlay /srv/models/ou-overlay/overlay-ou.safetensors \
      --drafter-overlay /srv/models/ou-overlay/overlay-s4b-drafter.safetensors \
      --out /srv/models/DeepSeek-V4.1-Flash-1214-OU-S4b

  # Stock + OU only (SPEC_PROFILE=v3-stock):
  python3 build_ou_view.py view --base /srv/models/DeepSeek-V4.1-Flash-1214 \
      --overlay /srv/models/ou-overlay/overlay-ou.safetensors \
      --out /srv/models/DeepSeek-V4.1-Flash-1214-OU

  # Official checkpoint (or full OU checkpoint) + S4b drafter only:
  python3 build_ou_view.py view --base /srv/models/DeepSeek-V4.1-Flash-1214 \
      --drafter-overlay /srv/models/ou-overlay/overlay-s4b-drafter.safetensors \
      --out /srv/models/DeepSeek-V4.1-Flash-1214-S4b

  # Rebuild overlay-ou.safetensors from OU's edit file:
  python3 build_ou_view.py overlay --base /srv/models/DeepSeek-V4.1-Flash-1214 \
      --ou-edit edit.safetensors --out overlay-ou.safetensors
"""
import argparse
import hashlib
import json
import math
import os
import re
import struct
import sys
import zlib

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_DELTA = os.path.join(HERE, "ou-index-delta.json")
DEFAULT_DRAFTER_DELTA = os.path.join(HERE, "s4b-index-delta.json")
DEFAULT_GEN_CONFIG = os.path.join(HERE, "generation_config.json")
INDEX = "model.safetensors.index.json"
GEN_CONFIG = "generation_config.json"
SKIP_ENTRIES = {INDEX, ".cache", ".git", ".huggingface"}
MODULES = ("attn.wo_b", "ffn.shared_experts.w2")


# ------------------------------------------------------------------------------------------------ safetensors I/O
def st_header(path):
    """-> (header dict without __metadata__, metadata dict, data offset)"""
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        h = json.loads(f.read(n))
    meta = h.pop("__metadata__", {})
    return h, meta, 8 + n


def read_tensor(path, hdr, base, name):
    m = hdr[name]
    a, b = m["data_offsets"]
    with open(path, "rb") as f:
        f.seek(base + a)
        buf = f.read(b - a)
    if len(buf) != b - a:
        raise SystemExit(f"short read of {name} in {path}")
    return buf, m


def sha256_file(path, bufsize=16 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(bufsize)
            if not b:
                return h.hexdigest()
            h.update(b)


def natural_sort_key(path):
    """The order in which the engine's safetensors loader reads files (vLLM _natural_sort_key)."""
    return [int(s) if s.isdigit() else s for s in re.split(r"(\d+)", os.path.basename(path))]


def load_delta(path):
    if not os.path.isfile(path):
        raise SystemExit(f"delta file not found: {path}")
    with open(path) as f:
        d = json.load(f)
    if d.get("format") not in ("ou-index-delta/1", "dsv41-index-delta/1"):
        raise SystemExit(f"{path}: unknown format {d.get('format')!r}")
    return d


def resolve_delta(explicit, overlay_path, filename, fallback):
    if explicit:
        return explicit
    sibling = os.path.join(os.path.dirname(os.path.abspath(overlay_path)), filename)
    if os.path.isfile(sibling):
        return sibling
    if os.path.isfile(fallback):
        return fallback
    raise SystemExit(
        f"could not find {filename} next to {overlay_path} or in {HERE}; pass the delta path explicitly"
    )


def check_sources(base, wm, delta, label="source check", log=print):
    """Every remapped tensor must exist in the base checkpoint, in the expected shard, with the expected bytes."""
    hdrs, bad = {}, []
    for k, e in sorted(delta["remap"].items()):
        shard = wm.get(k)
        if shard != e["from"]:
            bad.append(f"{k}: index says {shard}, expected {e['from']}")
            continue
        p = os.path.join(base, shard)
        if p not in hdrs:
            hdrs[p] = st_header(p)
        h, _, off = hdrs[p]
        buf, m = read_tensor(p, h, off, k)
        if (m["dtype"], m["shape"]) != (e["dtype"], e["shape"]):
            bad.append(f"{k}: {m['dtype']} {m['shape']} in the checkpoint, expected {e['dtype']} {e['shape']}")
        elif hashlib.sha256(buf).hexdigest() != e["source_sha256"]:
            bad.append(f"{k}: bytes differ from {delta['base_model']}@{delta['base_revision'][:8]}")
    if bad:
        for b in bad[:10]:
            log("  " + b)
        raise SystemExit(f"{len(bad)} source tensor(s) do not match; is --base the official {delta['base_model']} "
                         f"checkpoint (revision {delta['base_revision']})? --skip-source-check skips this.")
    log(f"{label}: {len(delta['remap'])} tensors match {delta['base_model']}@{delta['base_revision'][:8]}")


# ------------------------------------------------------------------------------------------------ overlay
def load_ou_edit(path):
    """OU edit.safetensors: basis.layerN [5120, k] F32 and strength.layerN.<module> [1] F32.
    -> {(layer, module): (B float64, s float)}"""
    import numpy as np
    hdr, _, off = st_header(path)

    def get(name):
        buf, m = read_tensor(path, hdr, off, name)
        if m["dtype"] != "F32":
            raise SystemExit(f"{name}: dtype {m['dtype']}, expected F32")
        return np.frombuffer(buf, dtype=np.float32).reshape(m["shape"]).astype(np.float64)

    edits = {}
    for k in hdr:
        if not k.startswith("strength."):
            continue
        _, lay, mod = k.split(".", 2)
        layer = int(lay.replace("layer", ""))
        if mod not in MODULES:
            raise SystemExit(f"unexpected module in the edit file: {k}")
        B = get(f"basis.layer{layer}")
        g = B.T @ B
        if not np.allclose(g, np.eye(g.shape[0]), atol=1e-5):
            raise SystemExit(f"basis of layer {layer} is not orthonormal")
        edits[(layer, mod)] = (B, float(get(k).ravel()[0]))
    return edits


def _fp8_neighbour(q, up):
    """FP8 E4M3fn code one step up (up=True) or down in value from code q (uint8)."""
    import numpy as np
    sign = (q & 0x80) != 0
    mag = (q & 0x7F).astype(np.int16)
    zero = mag == 0
    inc_mag = np.where(sign & ~zero, mag - 1, mag + 1)
    inc_sign = np.where(zero, False, sign)
    dec_mag = np.where(~sign & ~zero, mag - 1, mag + 1)
    dec_sign = np.where(zero, True, sign)
    m = np.where(up, inc_mag, dec_mag)
    s = np.where(up, inc_sign, dec_sign)
    if m.max() > 0x7E:
        raise SystemExit("FP8 overflow into the NaN code")
    return (m.astype(np.uint8) | (s.astype(np.uint8) << 7)).astype(np.uint8)


def _sr_encode(y, rng):
    """Unbiased stochastic rounding of float64 y (|y| <= 448) to FP8 E4M3fn codes (uint8)."""
    import numpy as np
    import ml_dtypes
    e4m3 = ml_dtypes.float8_e4m3fn
    q = y.astype(np.float32).astype(e4m3)
    qb = q.view(np.uint8)
    qf = q.astype(np.float64)
    need = qf != y
    if not need.any():
        return qb.copy()
    yi, qi, qbi = y[need], qf[need], qb[need]
    nb = _fp8_neighbour(qbi, yi > qi)
    nf = nb.view(e4m3).astype(np.float64)
    lo, hi = np.minimum(qi, nf), np.maximum(qi, nf)
    choose_hi = rng.random(yi.shape[0]) < (yi - lo) / (hi - lo)
    hi_is_q = hi == qi
    take_q = np.where(choose_hi, hi_is_q, ~hi_is_q)
    out = qb.copy()
    out[need] = np.where(take_q, qbi, nb)
    return out


def edit_matrix(wbytes, wm, sbytes, sm, B, s, seed):
    import numpy as np
    import ml_dtypes
    fmax = 448.0
    if (wm["dtype"], sm["dtype"]) != ("F8_E4M3", "F8_E8M0"):
        raise SystemExit(f"unexpected dtypes {wm['dtype']} / {sm['dtype']}")
    N, K = wm["shape"]
    nb, kb = sm["shape"]
    assert nb == math.ceil(N / 32) and kb == math.ceil(K / 32)
    e = np.frombuffer(sbytes, dtype=np.uint8).reshape(nb, kb)

    def expand(ex):
        return np.repeat(np.repeat(np.ldexp(np.float64(1.0), ex.astype(np.int32) - 127), 32, 0), 32, 1)[:N, :K]

    W = np.frombuffer(wbytes, dtype=ml_dtypes.float8_e4m3fn).reshape(N, K).astype(np.float64) * expand(e)
    Wt = W - s * (B @ (B.T @ W))
    amax = np.pad(np.abs(Wt), ((0, nb * 32 - N), (0, kb * 32 - K))).reshape(nb, 32, kb, 32).max(axis=(1, 3))
    need_e = np.where(amax > 0, np.ceil(np.log2(np.maximum(amax, 1e-300) / fmax)) + 127, 0).astype(np.int32)
    e_new = np.maximum(e.astype(np.int32), need_e)
    assert e_new.max() <= 254
    y = np.clip(Wt / expand(e_new.astype(np.uint8)), -fmax, fmax)
    codes = _sr_encode(y.ravel(), np.random.Generator(np.random.PCG64(seed))).reshape(N, K)
    return codes.tobytes(), e_new.astype(np.uint8).tobytes(), int((e_new != e).sum())


def cmd_overlay(a):
    delta = load_delta(a.delta or DEFAULT_DELTA)
    wm = json.load(open(os.path.join(a.base, INDEX)))["weight_map"]
    if not a.skip_source_check:
        check_sources(a.base, wm, delta)
    edit_sha = sha256_file(a.ou_edit)
    if edit_sha != delta["ou_edit"]["sha256"]:
        print(f"WARNING: {a.ou_edit} sha256 {edit_sha} differs from the edit this recipe was built from "
              f"({delta['ou_edit']['sha256']}); the result will not match the published overlay.")
    edits = load_ou_edit(a.ou_edit)
    want = sorted(f"layers.{l}.{m}" for l, m in edits)
    have = sorted({k.rsplit(".", 1)[0] for k in delta["remap"]})
    if want != have:
        print(f"WARNING: the edit touches {len(want)} matrices, the recipe expects {len(have)}")
    tensors, hdrs = {}, {}
    for i, ((layer, mod), (B, s)) in enumerate(sorted(edits.items()), 1):
        name = f"layers.{layer}.{mod}"
        shard = wm[name + ".weight"]
        if wm[name + ".scale"] != shard:
            raise SystemExit(f"{name}: weight and scale are in different shards")
        p = os.path.join(a.base, shard)
        if p not in hdrs:
            hdrs[p] = st_header(p)
        h, _, off = hdrs[p]
        wb, wmeta = read_tensor(p, h, off, name + ".weight")
        sb, smeta = read_tensor(p, h, off, name + ".scale")
        seed = (a.seed * 1000003 + zlib.crc32(name.encode())) & 0xFFFFFFFFFFFF
        codes, scales, bumped = edit_matrix(wb, wmeta, sb, smeta, B, s, seed)
        tensors[name + ".weight"] = ("F8_E4M3", wmeta["shape"], codes)
        tensors[name + ".scale"] = ("F8_E8M0", smeta["shape"], scales)
        print(f"[{i}/{len(edits)}] {name} s={s:.4f} scale blocks raised: {bumped}", flush=True)
    names = sorted(tensors)
    hdr, off = {}, 0
    for n in names:
        dt, shape, b = tensors[n]
        hdr[n] = {"dtype": dt, "shape": shape, "data_offsets": [off, off + len(b)]}
        off += len(b)
    # Same header metadata as the published overlay, so an identical computation gives an identical file.
    hdr["__metadata__"] = {"format": "pt", "dsv41_overlay": "ou", "edit_sha256": edit_sha, "seed": str(a.seed),
                           "formula": "W' = W - s B B^T W, FP8 E4M3 SR, UE8M0 [32,32]"}
    hj = json.dumps(hdr, separators=(",", ":")).encode()
    hj += b" " * ((8 - len(hj) % 8) % 8)
    tmp = a.out + ".part"
    with open(tmp, "wb") as f:
        f.write(struct.pack("<Q", len(hj)))
        f.write(hj)
        for n in names:
            f.write(tensors[n][2])
    os.replace(tmp, a.out)
    got = sha256_file(a.out)
    print(f"wrote {a.out}: {len(names)} tensors, {os.path.getsize(a.out):,} bytes, sha256 {got}")
    if got == delta["overlay_sha256"]:
        print("MATCH: identical to the published overlay")
        return 0
    print(f"DIFFERENT from the published overlay ({delta['overlay_sha256']}). Different numpy/ml_dtypes/BLAS builds "
          "can flip single stochastic-rounding decisions. The file is still a valid application of the edit, but "
          "the published measurements were made with the published overlay.")
    return 0 if a.allow_different else 1


# ------------------------------------------------------------------------------------------------ view
def link(dst, target):
    if os.path.lexists(dst):
        os.unlink(dst)
    os.symlink(target, dst)


def verify_overlay(kind, ovl_path, delta, base, wm, allow_different, skip_source_check):
    ovl_name = delta["overlay_file"]
    ohdr, _, _ = st_header(ovl_path)
    if sorted(ohdr) != sorted(delta["remap"]):
        raise SystemExit(f"{ovl_path}: holds {len(ohdr)} tensors, not the {len(delta['remap'])} expected ones")
    for k, m in ohdr.items():
        e = delta["remap"][k]
        if (m["dtype"], m["shape"]) != (e["dtype"], e["shape"]):
            raise SystemExit(f"{ovl_path}: {k} is {m['dtype']} {m['shape']}, expected {e['dtype']} {e['shape']}")
    got = sha256_file(ovl_path)
    if got != delta["overlay_sha256"]:
        msg = f"{ovl_path}: sha256 {got} differs from the published {kind} overlay {delta['overlay_sha256']}"
        if not allow_different:
            raise SystemExit(msg + " (--allow-different uses it anyway)")
        print("WARNING: " + msg)
    else:
        print(f"{kind} overlay: {len(ohdr)} tensors, sha256 matches the published overlay")
    if not skip_source_check:
        check_sources(base, wm, delta, label=f"{kind} source check")
    return ovl_name, got, len(ohdr)


def cmd_view(a):
    if not a.overlay and not a.drafter_overlay:
        raise SystemExit("pass --overlay (OU overlay), --drafter-overlay (S4b drafter overlay), or both")
    base = os.path.abspath(a.base)
    out = os.path.abspath(a.out)
    if out == base:
        raise SystemExit("--out must not be the base checkpoint directory")
    idx = json.load(open(os.path.join(base, INDEX)))
    wm = idx["weight_map"]
    base_shards = sorted(set(wm.values()))

    overlays = []
    if a.overlay:
        dpath = resolve_delta(a.delta, a.overlay, "ou-index-delta.json", DEFAULT_DELTA)
        delta = load_delta(dpath)
        ovl_name, got, n_ten = verify_overlay("ou", a.overlay, delta, base, wm, a.allow_different, a.skip_source_check)
        overlays.append(("ou", a.overlay, delta, ovl_name, got, n_ten))
    if a.drafter_overlay:
        dpath = resolve_delta(a.drafter_delta, a.drafter_overlay, "s4b-index-delta.json", DEFAULT_DRAFTER_DELTA)
        delta = load_delta(dpath)
        ovl_name, got, n_ten = verify_overlay(
            "drafter", a.drafter_overlay, delta, base, wm, a.allow_different, a.skip_source_check
        )
        overlays.append(("drafter", a.drafter_overlay, delta, ovl_name, got, n_ten))

    # Overlays must have distinct filenames, disjoint tensor sets, and sort after all base checkpoint shards.
    seen_names, seen_keys = set(), set()
    non_overlay_shards = [s for s in base_shards if not s.startswith("overlay-")]
    for kind, _path, delta, ovl_name, _got, _n in overlays:
        if ovl_name in seen_names:
            raise SystemExit(f"duplicate overlay filename: {ovl_name}")
        seen_names.add(ovl_name)
        overlap = seen_keys.intersection(delta["remap"])
        if overlap:
            raise SystemExit(f"overlays overlap on {len(overlap)} tensor(s), e.g. {next(iter(overlap))}")
        seen_keys.update(delta["remap"])
        order = sorted(non_overlay_shards + [ovl_name], key=natural_sort_key)
        if order[-1] != ovl_name:
            raise SystemExit(f"{ovl_name} would load before {order[-1]}; the originals would win")

    os.makedirs(out, exist_ok=True)
    referenced_base_overlays = {s for s in base_shards if s.startswith("overlay-") and s not in seen_names}
    n_links = 0
    for entry in sorted(os.listdir(base)):
        if entry in SKIP_ENTRIES:
            continue
        if entry.startswith("overlay-") and entry not in referenced_base_overlays:
            continue
        src = os.path.realpath(os.path.join(base, entry))
        link(os.path.join(out, entry), os.path.relpath(src, out) if a.relative else src)
        n_links += 1

    new_wm = dict(wm)
    meta = dict(idx.get("metadata") or {})
    remapped_total = 0
    for kind, ovl_path, delta, ovl_name, got, n_ten in overlays:
        ovl_dst = os.path.join(out, ovl_name)
        ovl_src = os.path.realpath(ovl_path)
        if a.copy_overlay:
            if os.path.lexists(ovl_dst):
                os.unlink(ovl_dst)
            with open(ovl_src, "rb") as fi, open(ovl_dst + ".part", "wb") as fo:
                while True:
                    b = fi.read(16 << 20)
                    if not b:
                        break
                    fo.write(b)
            os.replace(ovl_dst + ".part", ovl_dst)
        else:
            link(ovl_dst, os.path.relpath(ovl_src, out) if a.relative else ovl_src)
        for k in delta["remap"]:
            new_wm[k] = ovl_name
        remapped_total += len(delta["remap"])
        if kind == "ou":
            meta.update({
                "ou_overlay_file": ovl_name,
                "ou_overlay_sha256": got,
                "ou_overlay_tensors": str(n_ten),
            })
            if "ou_edit" in delta:
                meta["ou_edit"] = (
                    f"{delta['ou_edit']['repo']}@{delta['ou_edit']['revision'][:8]}/{delta['ou_edit']['file']}"
                )
        else:
            meta.update({
                "drafter_overlay_file": ovl_name,
                "drafter_overlay_sha256": got,
                "drafter_overlay_tensors": str(n_ten),
            })

    # Include generation_config.json in the view if the base checkpoint does not already ship one.
    gen_dst = os.path.join(out, GEN_CONFIG)
    if not a.no_generation_config and not os.path.lexists(gen_dst):
        gen_cands = []
        if a.generation_config:
            gen_cands.append(a.generation_config)
        for ovl_p in (a.drafter_overlay, a.overlay):
            if ovl_p:
                gen_cands.append(os.path.join(os.path.dirname(os.path.abspath(ovl_p)), GEN_CONFIG))
        gen_cands.append(DEFAULT_GEN_CONFIG)
        gen_src = next((c for c in gen_cands if c and os.path.isfile(c)), None)
        if gen_src:
            with open(gen_src, "rb") as fi, open(gen_dst + ".part", "wb") as fo:
                fo.write(fi.read())
            os.replace(gen_dst + ".part", gen_dst)
            print(f"generation config: copied {GEN_CONFIG} into view")

    ip = os.path.join(out, INDEX)
    if os.path.lexists(ip):
        os.unlink(ip)
    with open(ip + ".part", "w") as f:
        json.dump({"metadata": meta, "weight_map": new_wm}, f, indent=2)
    os.replace(ip + ".part", ip)

    broken = [f for f in set(new_wm.values()) if not os.path.isfile(os.path.join(out, f))]
    if broken:
        raise SystemExit(f"files missing in the view: {broken[:5]}")
    ovl_list = " + ".join(x[3] for x in overlays)
    print(f"view {out}: {n_links} links to base checkpoint + {ovl_list}; "
          f"{remapped_total} of {len(new_wm)} index entries remapped")
    if not a.relative:
        roots = sorted({os.path.dirname(os.path.realpath(os.path.join(out, e))) for e in os.listdir(out)
                        if os.path.islink(os.path.join(out, e))})
        print("the links point into (mount these read-only at the same path in the container; serve.sh does it):")
        for r in roots:
            print("  " + r)
    print("Load with the engine's default safetensors loader (no multi-thread or shuffled loading), "
          "which reads files in natural order so the overlay(s) win.")
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__.split("\n\n", 1)[1])
    sub = ap.add_subparsers(dest="cmd", required=True)
    o = sub.add_parser("overlay", help="recompute overlay-ou.safetensors from the official checkpoint and OU edit")
    o.add_argument("--base", required=True, help="official DeepSeek-V4.1-Flash-1214 checkpoint directory")
    o.add_argument("--ou-edit", required=True, help="edit.safetensors from OpenUncensored/DeepSeek-V4.1-Flash-1214-Uncensored")
    o.add_argument("--out", required=True, help="output file, e.g. overlay-ou.safetensors")
    o.add_argument("--seed", type=int, default=20261214, help="stochastic-rounding seed (the published overlay used the default)")
    o.add_argument("--allow-different", action="store_true", help="exit 0 even if the sha256 differs from the published overlay")
    o.add_argument("--delta", default=DEFAULT_DELTA, help="ou-index-delta.json (default: next to this script)")
    o.add_argument("--skip-source-check", action="store_true", help="do not verify the 124 source tensors (reads ~1.7 GB)")

    v = sub.add_parser("view", help="create the model view (symlinks + overlay(s) + remapped index)")
    v.add_argument("--base", required=True, help="base DeepSeek-V4.1-Flash-1214 checkpoint directory (official or full OU)")
    v.add_argument("--overlay", default=None, help="overlay-ou.safetensors (optional if --drafter-overlay is given)")
    v.add_argument("--delta", default=None, help="ou-index-delta.json (auto-detected next to --overlay or this script)")
    v.add_argument("--drafter-overlay", default=None, help="overlay-s4b-drafter.safetensors (unified K=5..9 DSpark drafter)")
    v.add_argument("--drafter-delta", default=None, help="s4b-index-delta.json (auto-detected next to --drafter-overlay or this script)")
    v.add_argument("--out", required=True, help="view directory to create")
    v.add_argument("--relative", action="store_true", help="relative links (mount base and view under one parent)")
    v.add_argument("--copy-overlay", action="store_true", help="copy overlay file(s) into the view instead of linking")
    v.add_argument("--allow-different", action="store_true", help="accept an overlay whose sha256 differs from the published one")
    v.add_argument("--generation-config", default=None, help="generation_config.json to include if base lacks one (auto-detected next to overlay or this script)")
    v.add_argument("--no-generation-config", action="store_true", help="do not copy generation_config.json into the view")
    v.add_argument("--skip-source-check", action="store_true", help="do not verify base checkpoint source tensors")
    a = ap.parse_args()
    return cmd_overlay(a) if a.cmd == "overlay" else cmd_view(a)


if __name__ == "__main__":
    sys.exit(main())
