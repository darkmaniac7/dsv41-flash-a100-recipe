# SPDX-License-Identifier: Apache-2.0
"""DeepSeek-V4.1-Flash Tree-DSpark T1 Runtime & Zero-Sync CUDA/Triton Bridge.

Default OFF unless VLLM_DSV41_TREE_SPEC=1.
Active only for single-request (n=1) decode verification steps without
structured outputs; cleanly falls back to linear K=7/9 for n>=2, prefill,
and structured outputs.
"""

from __future__ import annotations

import ctypes
import os
from dataclasses import dataclass
from typing import Any

import torch

from vllm.distributed.communication_op import tensor_model_parallel_all_reduce
from vllm.logger import init_logger
from vllm.triton_utils import tl, triton

logger = init_logger(__name__)

MAX_TREE_M = 16
MAX_FANOUT = 4
MAX_CANDS = 80
TP_SLOT_FLOATS = 10
SWA_RECORD_BYTES = 528
NVFP4_RECORD_BYTES = 288
MAX_CR2_LAYERS = 4


def tree_spec_enabled() -> bool:
    return os.environ.get("VLLM_DSV41_TREE_SPEC", "0") == "1"


def tree_sampled_only() -> bool:
    return os.environ.get("VLLM_DSV41_TREE_SAMPLED_ONLY", "0") == "1"


def tree_temp() -> float:
    return float(os.environ.get("VLLM_DSV41_TREE_TEMP", "1.15"))


def tree_alt_log_pen() -> float:
    return float(os.environ.get("VLLM_DSV41_TREE_ALT_PEN", "0.25"))


def tree_markov_nblk() -> int:
    return int(os.environ.get("VLLM_DSV41_TREE_MARKOV_NBLK", "216"))


def tree_conf_mask_enabled() -> bool:
    return os.environ.get("VLLM_DSV41_TREE_CONF_MASK", "1").strip().lower() not in (
        "0", "false", "off", "no"
    )


def tree_linear_fastpath_enabled() -> bool:
    return os.environ.get("VLLM_DSV41_TREE_LINEAR_FASTPATH", "1").strip().lower() not in (
        "0", "false", "off", "no"
    )


def tree_mask_save_ms() -> float:
    return float(os.environ.get("VLLM_DSV41_TREE_MASK_SAVE_MS", "0.15"))


def tree_min_live() -> int:
    return max(1, int(os.environ.get("VLLM_DSV41_TREE_MIN_LIVE", "4")))


_TREE_LIB: ctypes.CDLL | None = None


def _load_tree_lib() -> ctypes.CDLL:
    global _TREE_LIB
    if _TREE_LIB is not None:
        return _TREE_LIB
    path = os.environ.get("VLLM_DSV41_TREE_LIB", "/tree/_dsv41_tree.so")
    lib = ctypes.CDLL(path)

    c_vp = ctypes.c_void_p
    c_i32 = ctypes.c_int32
    c_i64 = ctypes.c_int64
    c_f32 = ctypes.c_float

    lib.dsv41_tree_beam_init_cursor.argtypes = [c_vp, c_vp, c_vp, c_vp]
    lib.dsv41_tree_beam_init_cursor.restype = None

    lib.dsv41_tree_markov_expand.argtypes = [
        c_vp, c_vp, c_vp, c_vp, c_vp, c_vp, c_vp,
        c_i64, c_i64, c_i64,
        c_i32, c_i32, c_i32, c_i32,
        c_i32, c_i32, c_i32, c_f32, c_i32, c_vp,
    ]
    lib.dsv41_tree_markov_expand.restype = None

    lib.dsv41_tree_beam_step_update.argtypes = [
        c_vp, c_vp, c_vp, c_vp,
        c_vp, c_vp, c_vp, c_vp, c_vp,
        c_vp, c_vp, c_vp, c_vp, c_vp, c_vp, c_vp,
        c_vp, c_vp, c_vp, c_vp, c_vp,
        c_vp, c_vp, c_vp, c_f32, c_i32,
        c_i32, c_i32, c_i32, c_f32, c_vp,
    ]
    lib.dsv41_tree_beam_step_update.restype = None

    lib.dsv41_tree_rejection_sample.argtypes = [
        c_vp, c_vp, c_vp, c_vp, c_vp, c_vp, c_vp, c_vp, c_vp,
        c_i32, c_i32, c_vp,
    ]
    lib.dsv41_tree_rejection_sample.restype = None

    lib.dsv41_tree_apply_positions.argtypes = [c_vp, c_vp, c_vp, c_vp, c_i32, c_vp]
    lib.dsv41_tree_apply_positions.restype = None

    lib.dsv41_tree_restore_positions.argtypes = [c_vp, c_vp, c_i32, c_vp]
    lib.dsv41_tree_restore_positions.restype = None

    lib.dsv41_tree_build_cr2_meta.argtypes = [
        c_vp, c_vp, c_vp, c_vp, c_vp, c_vp, c_vp,
        c_i32, c_i32, c_i32, c_i32, c_i32, c_i32, c_vp,
    ]
    lib.dsv41_tree_build_cr2_meta.restype = None

    lib.dsv41_tree_set_cr1_indexer_lens.argtypes = [c_vp, c_vp, c_vp, c_i32, c_vp]
    lib.dsv41_tree_set_cr1_indexer_lens.restype = None

    lib.dsv41_tree_build_group_compact_slots.argtypes = [
        c_vp, c_vp, c_vp, c_vp, c_vp, c_vp,
        c_i32, c_i32, c_i32, c_i32, c_i32,
        c_vp, c_vp, c_vp, c_vp, c_vp,
    ]
    lib.dsv41_tree_build_group_compact_slots.restype = None

    lib.dsv41_tree_compact_interleaved_kv.argtypes = [
        c_vp, c_vp, c_vp, c_vp, c_vp, c_vp, c_vp, c_i32, c_i32, c_vp,
    ]
    lib.dsv41_tree_compact_interleaved_kv.restype = None

    lib.dsv41_tree_compact_indexer_k.argtypes = [
        c_vp, c_vp, c_vp, c_vp, c_vp, c_vp, c_vp, c_i32, c_vp,
    ]
    lib.dsv41_tree_compact_indexer_k.restype = None

    lib.dsv41_tree_commit_cr2_ring_bt.argtypes = [
        c_vp, c_vp, c_vp, c_vp, c_i32, c_i32, c_vp, c_vp, c_vp, c_vp, c_i32, c_vp,
    ]
    lib.dsv41_tree_commit_cr2_ring_bt.restype = None

    lib.dsv41_tree_compact_bf16_rows.argtypes = [
        c_vp, c_vp, c_vp, c_vp, c_vp, c_i32, c_i32, c_vp,
    ]
    lib.dsv41_tree_compact_bf16_rows.restype = None

    lib.dsv41_tree_reconstruct_win_nodes.argtypes = [c_vp, c_vp, c_vp, c_vp, c_vp, c_vp, c_i32, c_vp]
    lib.dsv41_tree_reconstruct_win_nodes.restype = None

    lib.dsv41_tree_markov_step_symm.argtypes = [
        c_vp, c_vp, c_vp, c_vp, c_vp, c_vp,
        c_i32, c_i32, c_i32, c_i32, c_i32, c_i32, c_i32,
        c_i32, c_i32, c_i32, c_f32, c_i32,
        c_vp, c_vp,
        c_vp, c_vp, c_vp,
        c_vp, c_vp, c_vp, c_vp, c_vp,
        c_vp, c_vp, c_vp, c_vp, c_vp, c_vp, c_vp,
        c_vp, c_vp, c_vp, c_vp, c_vp,
        c_i32, c_i32, c_f32, c_vp,
    ]
    lib.dsv41_tree_markov_step_symm.restype = None

    lib.dsv41_tree_filter_topk_tail.argtypes = [
        c_vp, c_i64, c_vp, c_vp, c_vp, c_vp, c_i32, c_i32, c_i32, c_i32, c_i32, c_vp,
    ]
    lib.dsv41_tree_filter_topk_tail.restype = None

    lib.dsv41_tree_apply_paged_tail_mask.argtypes = [
        c_vp, c_i64, c_i64, c_i64, c_vp, c_vp, c_vp, c_vp, c_i32, c_i32, c_i32, c_i32, c_vp,
    ]
    lib.dsv41_tree_apply_paged_tail_mask.restype = None

    lib.dsv41_tree_apply_candidate_tail_mask.argtypes = [
        c_vp, c_i64, c_i64, c_i64, c_vp, c_i64, c_i32, c_vp, c_vp, c_vp, c_i32, c_i32, c_i32, c_i32, c_vp,
    ]
    lib.dsv41_tree_apply_candidate_tail_mask.restype = None

    lib.dsv41_tree_commit_proposed.argtypes = [
        c_vp, c_vp, c_vp, c_vp, c_vp, c_vp, c_vp,
        c_vp, c_vp, c_vp, c_vp, c_vp, c_vp, c_vp,
        c_i32, c_vp,
    ]
    lib.dsv41_tree_commit_proposed.restype = None

    lib.dsv41_tree_begin_step.argtypes = [
        c_vp, c_vp, c_vp, c_vp, c_vp, c_vp,
        c_vp, c_vp, c_vp, c_vp, c_vp,
        c_vp, c_vp, c_vp, c_vp, c_vp, c_vp, c_i32, c_i32, c_i32, c_vp,
    ]
    lib.dsv41_tree_begin_step.restype = None

    lib.dsv41_tree_post_verify.argtypes = [
        c_vp, c_vp, c_vp, c_i32, c_vp, c_vp, c_vp, c_vp, c_i32,
        c_vp, c_i64,
        c_vp, c_vp, c_vp, c_vp, c_i32,
        c_vp, c_vp, c_vp, c_vp, c_i32,
        c_vp, c_vp, c_vp, c_vp, c_i32,
        c_vp, c_i32, c_i32, c_i32,
        c_vp, c_vp, c_vp, c_vp,
        c_vp, c_vp, c_vp, c_i32,
        c_vp, c_vp, c_vp, c_i32,
        c_vp, c_vp, c_vp, c_vp, c_i32, c_i32, c_i32,
        c_vp, c_vp, c_i32, c_i32,
        c_vp, c_vp, c_vp, c_vp, c_vp,
    ]
    lib.dsv41_tree_post_verify.restype = None

    lib.dsv41_tree_markov_sample_symm.argtypes = [
        c_vp, c_vp, c_vp, c_vp, c_vp, c_vp, c_vp,
        c_i32, c_i32, c_i32, c_i32, c_i32, c_i32, c_i32,
        c_i32, c_i32, c_i32, c_f32, c_i32,
        c_vp, c_vp,
        c_vp, c_vp, c_vp, c_vp, c_vp, c_vp, c_vp,
        c_vp, c_vp, c_vp, c_vp, c_vp, c_vp, c_vp,
        c_vp, c_vp, c_vp,
        c_vp, c_vp, c_vp, c_f32, c_i32,
        c_i32, c_f32, c_vp,
    ]
    lib.dsv41_tree_markov_sample_symm.restype = None

    _TREE_LIB = lib
    return lib


# ============================================================================
# Triton Indexer Tree Tail-Mask & Short-Context Kernels (Zero Host Sync)
# ============================================================================

@triton.jit
def _apply_tree_paged_tail_mask_kernel(
    logits_ptr,
    logits_stride0,
    logits_stride1,
    logits_cols,
    prefix_len_ptr,
    tree_anc_mask_ptr,
    tree_depth_ptr,
    tree_mode_ptr,
    row_offset,
    M: tl.constexpr,
    COMPRESS_RATIO: tl.constexpr,
    MAX_M: tl.constexpr,
):
    if tl.load(tree_mode_ptr) == 0:
        return
    r = tl.program_id(0)
    u = row_offset + r
    plen = tl.load(prefix_len_ptr)
    cplen = plen // COMPRESS_RATIO
    v = tl.arange(0, MAX_M)
    in_m = v < M
    anc = tl.load(tree_anc_mask_ptr + u * MAX_M + v, mask=in_m, other=0) != 0
    if COMPRESS_RATIO == 2:
        dep = tl.load(tree_depth_ptr + v, mask=in_m, other=0)
        closes = ((plen + dep + 1) & 1) == 0
        allowed = anc & closes
    else:
        allowed = anc
    col = cplen + v
    valid_col = in_m & (col < logits_cols) & (~allowed)
    tl.store(
        logits_ptr + r * logits_stride0 + col * logits_stride1,
        float("-inf"),
        mask=valid_col,
    )


@triton.jit
def _apply_tree_candidate_tail_mask_kernel(
    logits_ptr,
    logits_stride0,
    logits_stride1,
    logits_cols,
    cand_blocks_ptr,
    cand_stride0,
    num_cand_blocks,
    prefix_len_ptr,
    tree_anc_mask_ptr,
    tree_mode_ptr,
    row_offset,
    M: tl.constexpr,
    CAND_BLK_SZ: tl.constexpr,
    MAX_M: tl.constexpr,
):
    if tl.load(tree_mode_ptr) == 0:
        return
    # Each program handles one query row r; scans the tail candidate blocks
    # (candidates are sorted ascending, so only blocks near the end can hold keys >= plen).
    r = tl.program_id(0)
    u = row_offset + r
    plen = tl.load(prefix_len_ptr)
    min_blk = plen // CAND_BLK_SZ
    max_blk = (plen + M - 1) // CAND_BLK_SZ
    offs = tl.arange(0, CAND_BLK_SZ)

    # Scan candidate blocks from the end (at most num_cand_blocks) until blk < min_blk or empty.
    # For sorted candidates, only valid blocks >= 0 near the tail can overlap [min_blk, max_blk].
    for bi in range(0, num_cand_blocks):
        blk = tl.load(cand_blocks_ptr + r * cand_stride0 + bi)
        if blk >= min_blk and blk <= max_blk:
            key_pos = blk * CAND_BLK_SZ + offs
            in_tail = (key_pos >= plen) & (key_pos < plen + M)
            v = tl.where(in_tail, key_pos - plen, 0)
            anc = tl.load(tree_anc_mask_ptr + u * MAX_M + v, mask=in_tail, other=0) != 0
            mask_out = in_tail & (~anc)
            col = bi * CAND_BLK_SZ + offs
            tl.store(
                logits_ptr + r * logits_stride0 + col * logits_stride1,
                float("-inf"),
                mask=mask_out & (col < logits_cols),
            )


@triton.jit
def _fill_short_context_tree_topk_kernel(
    output_ptr,
    prefix_len_ptr,
    tree_anc_mask_ptr,
    tree_depth_ptr,
    tree_mode_ptr,
    M: tl.constexpr,
    TOP_K: tl.constexpr,
    COMPRESS_RATIO: tl.constexpr,
    PADDED_TOP_K: tl.constexpr,
    MAX_M: tl.constexpr,
):
    u = tl.program_id(0)
    plen = tl.load(prefix_len_ptr)
    offsets = tl.arange(0, PADDED_TOP_K)
    if tl.load(tree_mode_ptr) == 0:
        n_lin = (plen + u + 1) // COMPRESS_RATIO
        tl.store(
            output_ptr + u * TOP_K + offsets,
            tl.where(offsets < n_lin, offsets, -1),
            mask=offsets < TOP_K,
        )
        return
    cplen = plen // COMPRESS_RATIO
    # 1. Fill committed prefix indices [0..cplen-1], rest -1
    tl.store(
        output_ptr + u * TOP_K + offsets,
        tl.where(offsets < cplen, offsets, -1),
        mask=offsets < TOP_K,
    )
    tl.debug_barrier()
    # 2. Pack valid ancestor tail indices contiguously right after cplen
    w_idx = cplen
    for v in tl.static_range(0, MAX_M):
        if v < M:
            anc = tl.load(tree_anc_mask_ptr + u * MAX_M + v) != 0
            if COMPRESS_RATIO == 2:
                dep = tl.load(tree_depth_ptr + v)
                ok = anc & (((plen + dep + 1) & 1) == 0)
            else:
                ok = anc
            if ok and w_idx < TOP_K:
                tl.store(output_ptr + u * TOP_K + w_idx, cplen + v)
                w_idx += 1




@triton.jit
def _filter_tree_topk_tail_kernel(
    topk_ptr,
    topk_stride0,
    prefix_len_ptr,
    tree_anc_mask_ptr,
    tree_depth_ptr,
    row_offset,
    M: tl.constexpr,
    TOP_K: tl.constexpr,
    COMPRESS_RATIO: tl.constexpr,
    PADDED_TOP_K: tl.constexpr,
    MAX_M: tl.constexpr,
):
    """Scrub any disallowed tail index in [cplen, cplen + M) from decode_topk output and pack contiguously."""
    r = tl.program_id(0)
    u = row_offset + r
    plen = tl.load(prefix_len_ptr)
    cplen = plen // COMPRESS_RATIO
    offs = tl.arange(0, PADDED_TOP_K)
    in_k = offs < TOP_K
    vals = tl.load(topk_ptr + r * topk_stride0 + offs, mask=in_k, other=-1)

    in_tail = (vals >= cplen) & (vals < cplen + M)
    v = tl.where(in_tail, vals - cplen, 0)
    anc = tl.load(tree_anc_mask_ptr + u * MAX_M + v, mask=in_tail, other=0) != 0
    if COMPRESS_RATIO == 2:
        dep = tl.load(tree_depth_ptr + v, mask=in_tail, other=0)
        closes = ((plen + dep + 1) & 1) == 0
        ok_tail = anc & closes
    else:
        ok_tail = anc
    bad = in_tail & (~ok_tail)
    if tl.sum(bad.to(tl.int32), 0) == 0:
        return
    # Keep valid entries (!bad & vals >= 0), compact to front, pad rest with -1
    keep = in_k & (vals >= 0) & (~bad)
    dst_pos = tl.cumsum(keep.to(tl.int32), 0) - 1
    tl.store(topk_ptr + r * topk_stride0 + offs, -1, mask=in_k)
    tl.debug_barrier()
    tl.store(topk_ptr + r * topk_stride0 + dst_pos, vals, mask=keep)

# ============================================================================
# KV Cache Group Descriptors
# ============================================================================

@dataclass
class _CacheGroupDesc:
    group_id: int
    kind: str  # "swa" | "cr1_kv" | "cr2_kv" | "cr1_idx" | "cr2_idx"
    record_bytes: int
    is_cr2: bool
    token_block_size: int
    spb: int  # states per block (128 for SWA/CR1, 64 for CR2)
    num_layers: int
    cache_ptrs: torch.Tensor      # [num_layers] uint64 (int64 view)
    block_strides: torch.Tensor   # [num_layers] int64 (bytes)
    states_per_blk: torch.Tensor  # [num_layers] int32


class TreeVerifyRuntime:
    """Per-worker singleton holding fixed-address GPU state for Tree-DSpark."""

    def __init__(self, device: torch.device, max_num_reqs: int, max_spec_steps: int) -> None:
        self.device = device
        self.max_num_reqs = max(1, int(max_num_reqs))
        self.max_spec_steps = max(1, int(max_spec_steps))
        self.lib = _load_tree_lib()

        # Fixed-address GPU buffers read inside captured target CUDA graphs!
        self._linear_parent_init = torch.arange(
            -1, MAX_TREE_M - 1, dtype=torch.int32, device=device
        )
        self.tree_parent_buf = self._linear_parent_init.clone()
        self.tree_depth_buf = torch.arange(MAX_TREE_M, dtype=torch.int32, device=device)
        self.tree_ancestors_buf = torch.full(
            (MAX_TREE_M, MAX_TREE_M), -1, dtype=torch.int32, device=device
        )
        self.tree_children_buf = torch.full(
            (MAX_TREE_M, MAX_FANOUT), -1, dtype=torch.int32, device=device
        )
        self.tree_anc_mask_buf = torch.zeros(
            (MAX_TREE_M, MAX_TREE_M), dtype=torch.uint8, device=device
        )
        self.tree_mode_flag = torch.zeros(1, dtype=torch.int32, device=device)
        self.cr2_raw_staging = torch.zeros(
            (MAX_CR2_LAYERS, MAX_TREE_M, 1024), dtype=torch.float32, device=device
        )
        self.saved_scratch_positions = torch.zeros(
            MAX_TREE_M, dtype=torch.int64, device=device
        )
        self.step_prefix_len_gpu = torch.zeros(1, dtype=torch.int32, device=device)
        self.step_live_k_gpu = torch.full((1,), MAX_TREE_M - 1, dtype=torch.int32, device=device)
        self.use_conf_mask: bool = tree_conf_mask_enabled()
        self.enable_linear_fastpath: bool = tree_linear_fastpath_enabled()

        # Rejection & compaction scratch
        self.win_nodes_gpu = torch.zeros(MAX_TREE_M, dtype=torch.int32, device=device)
        self._draft_ids_i64 = torch.zeros(MAX_TREE_M, dtype=torch.int64, device=device)
        self._spn_i64 = torch.zeros(MAX_TREE_M, dtype=torch.int64, device=device)
        self.need_compact_gpu = torch.zeros(1, dtype=torch.int32, device=device)
        self._compact_src = torch.zeros(MAX_TREE_M, dtype=torch.int64, device=device)
        self._compact_dst = torch.zeros(MAX_TREE_M, dtype=torch.int64, device=device)
        self._compact_ncopy = torch.zeros(1, dtype=torch.int32, device=device)
        self._compact_need = torch.zeros(1, dtype=torch.int32, device=device)
        self._bf16_ptrs = torch.zeros(8, dtype=torch.int64, device=device)
        self._bf16_strides = torch.zeros(8, dtype=torch.int64, device=device)

        # Per-request proposed tree metadata
        nr = self.max_num_reqs
        self.req_has_tree: list[bool] = [False] * nr
        self.req_tree_max_k: list[int] = [0] * nr
        self.req_tree_parent = torch.full((nr, MAX_TREE_M), -1, dtype=torch.int32, device=device)
        self.req_tree_depth = torch.zeros((nr, MAX_TREE_M), dtype=torch.int32, device=device)
        self.req_tree_ancestors = torch.full(
            (nr, MAX_TREE_M, MAX_TREE_M), -1, dtype=torch.int32, device=device
        )
        self.req_tree_children = torch.full(
            (nr, MAX_TREE_M, MAX_FANOUT), -1, dtype=torch.int32, device=device
        )
        self.req_tree_anc_mask = torch.zeros(
            (nr, MAX_TREE_M, MAX_TREE_M), dtype=torch.uint8, device=device
        )
        self.req_linear_trunk = torch.zeros(
            (nr, self.max_spec_steps), dtype=torch.int64, device=device
        )
        self.req_tree_live_k = (
            torch.arange(MAX_TREE_M, dtype=torch.int32, device=device)[None, :]
            .expand(nr, -1)
            .contiguous()
        )

        # Active step state (Python-side flags for eager metadata / indexer / compaction)
        self.step_active: bool = False
        self.next_step_active: bool = False
        self.step_M: int = 0
        self.step_req_idx: int = -1
        self.step_slot_mappings: torch.Tensor | None = None
        self.step_block_tables: tuple[torch.Tensor, ...] | None = None

        # Registered KV cache groups
        self.kv_registered: bool = False
        self.cache_groups: list[_CacheGroupDesc] = []
        self.cr2_ptr_to_idx: dict[int, int] = {}
        self.cr2_ring_ptrs: torch.Tensor | None = None
        self.cr2_ring_bstrides: torch.Tensor | None = None
        self.cr2_ring_gids: list[int] = []
        self.cr2_ring_bt_ptrs: torch.Tensor | None = None
        self.cr2_state_block_size: int = 2
        self.num_cr2_rings: int = 0
        self.cr2_ring_is_static: bool = False
        self._cached_ring_bt_key: tuple[int, ...] | None = None
        self._cached_bf16_key: tuple[tuple[int, ...], tuple[int, ...]] | None = None
        self.cr2_norm_ptr_to_idx: dict[int, int] = {}
        self._flat_ready: bool = False
        self._swa_n = 0
        self._cr1_kv_n = 0
        self._cr1_idx_n = 0
        self._cr2_kv_n = 0
        self._cr2_idx_n = 0
        self._cr2_gid = -1
        self._cr2_spb = 64
        self._cr2_tbs = 128

    def register_kv_caches(
        self,
        static_forward_context: dict[str, Any],
        kv_cache_config: Any,
        model: Any = None,
    ) -> None:
        """Discover all target SWA, CR1/CR2 compressed KV, Indexer K, and CR2 ring caches."""
        layer_to_gid: dict[str, int] = {}
        layer_to_spec: dict[str, Any] = {}
        for gid, grp in enumerate(kv_cache_config.kv_cache_groups):
            grp_spec = grp.kv_cache_spec
            sub_specs = getattr(grp_spec, "kv_cache_specs", None)
            for lname in grp.layer_names:
                layer_to_gid[lname] = gid
                layer_to_spec[lname] = (
                    sub_specs[lname]
                    if isinstance(sub_specs, dict) and lname in sub_specs
                    else grp_spec
                )

        # Bucket target layers by (kind, group_id)
        buckets: dict[tuple[str, int], list[tuple[str, torch.Tensor, Any]]] = {}
        ring_entries: list[tuple[int, str, torch.Tensor, int]] = []

        for lname, layer in static_forward_context.items():
            # Exclude draft model (DSpark MTP) layers!
            # Target layers live under language_model.model.layers.* (or model.layers.* when non-VL).
            # Draft layers in DeepSeek-V4.1-Flash are model.layers.[0-2] while target is language_model.model.layers.[0-39].
            if "language_model." in static_forward_context or any(
                k.startswith("language_model.") for k in static_forward_context
            ):
                if not lname.startswith("language_model."):
                    continue
            gid = layer_to_gid.get(lname)
            if gid is None:
                continue
            kv = getattr(layer, "kv_cache", None)
            if isinstance(kv, (list, tuple)):
                kv = kv[0] if kv else None
            if not isinstance(kv, torch.Tensor) or not kv.is_cuda:
                continue
            spec = layer_to_spec[lname]

            if ".compressor.state_cache" in lname:
                # Extract numeric layer id for deterministic 0, 1, 2 ordering
                parts = lname.split(".")
                lid = 999
                for i, tok in enumerate(parts):
                    if tok == "layers" and i + 1 < len(parts) and parts[i + 1].isdigit():
                        lid = int(parts[i + 1])
                        break
                ring_entries.append((lid, lname, kv, gid))
                continue

            if ".swa_cache" in lname:
                buckets.setdefault(("swa", gid), []).append((lname, kv, spec))
            elif ".indexer.k_cache" in lname:
                _spb = int(kv.shape[1] // 68) if kv.ndim == 2 else int(kv.shape[1])
                _tbs = int(getattr(spec, "block_size", 128))
                cr = int(getattr(spec, "tokens_per_state", 0) or getattr(layer, "compress_ratio", 0) or (_tbs // max(1, _spb)))
                if _spb > 0 and _tbs // _spb == 2:
                    cr = 2
                kind = "cr2_idx" if cr == 2 else "cr1_idx"
                buckets.setdefault((kind, gid), []).append((lname, kv, spec))
            elif kv.dtype == torch.uint8 and kv.shape[-1] == NVFP4_RECORD_BYTES:
                _spb = int(kv.shape[1]) if kv.ndim >= 2 else 128
                _tbs = int(getattr(spec, "block_size", 128))
                cr = int(getattr(spec, "tokens_per_state", 0) or getattr(layer, "compress_ratio", 0) or (_tbs // max(1, _spb)))
                if _spb > 0 and _tbs // _spb == 2:
                    cr = 2
                kind = "cr2_kv" if cr == 2 else "cr1_kv"
                buckets.setdefault((kind, gid), []).append((lname, kv, spec))

        self.cache_groups = []
        counts = {"swa": 0, "cr1_kv": 0, "cr2_kv": 0, "cr1_idx": 0, "cr2_idx": 0}
        for (kind, gid), items in sorted(buckets.items()):
            items.sort(key=lambda x: x[0])
            ptrs = []
            bstrides = []
            spbs = []
            tok_bs = 128
            spb_val = 128
            for _, kv, spec in items:
                tok_bs = int(getattr(spec, "block_size", 128))
                spb_i = int(getattr(spec, "num_states", kv.shape[1]))
                if kind in ("cr1_idx", "cr2_idx"):
                    # Indexer K page is [num_blocks, spb, 68] or [num_blocks, spb*68]
                    bstride_bytes = kv.stride(0) * kv.element_size()
                    if kv.ndim == 2:
                        spb_i = kv.shape[1] // 68
                else:
                    bstride_bytes = kv.stride(0) * kv.element_size()
                    if kv.ndim >= 2:
                        spb_i = int(kv.shape[1])
                spb_val = spb_i
                ptrs.append(int(kv.data_ptr()))
                bstrides.append(int(bstride_bytes))
                spbs.append(int(spb_i))

            rec_bytes = (
                SWA_RECORD_BYTES
                if kind == "swa"
                else (NVFP4_RECORD_BYTES if kind in ("cr1_kv", "cr2_kv") else 68)
            )
            self.cache_groups.append(
                _CacheGroupDesc(
                    group_id=gid,
                    kind=kind,
                    record_bytes=rec_bytes,
                    is_cr2=kind in ("cr2_kv", "cr2_idx"),
                    token_block_size=tok_bs,
                    spb=spb_val,
                    num_layers=len(items),
                    cache_ptrs=torch.tensor(ptrs, dtype=torch.int64, device=self.device),
                    block_strides=torch.tensor(bstrides, dtype=torch.int64, device=self.device),
                    states_per_blk=torch.tensor(spbs, dtype=torch.int32, device=self.device),
                )
            )
            counts[kind] += len(items)

        # Register CR2 ring state caches (supports BOTH HMA rings and VLLM_DSV41_STATIC_COMP_RING=1!)
        self.cr2_ring_is_static = False
        has_lang_model = "language_model." in static_forward_context or any(
            k.startswith("language_model.") for k in static_forward_context
        )
        if not ring_entries and model is not None:
            # Check for static CompressorStateCache rings allocated outside HMA (e.g. PLD k32 / host offload)
            for mname, mod in model.named_modules():
                sc = getattr(mod, "state_cache", None)
                if sc is None or not getattr(sc, "_static_offload_ring", False):
                    continue
                pfx = getattr(sc, "prefix", "") or mname
                if has_lang_model and not (pfx.startswith("language_model.") or mname.startswith("language_model.")):
                    continue
                kv = getattr(sc, "kv_cache", None)
                if isinstance(kv, (list, tuple)):
                    kv = kv[0] if kv else None
                if not isinstance(kv, torch.Tensor) or not kv.is_cuda or kv.numel() == 0:
                    continue
                assert kv.dtype == torch.float32, f"Expected float32 static CR2 ring, got {kv.dtype}"
                parts = pfx.split(".")
                lid = 999
                for i, tok in enumerate(parts):
                    if tok == "layers" and i + 1 < len(parts) and parts[i + 1].isdigit():
                        lid = int(parts[i + 1])
                        break
                ring_entries.append((lid, pfx, kv, -1))
            if ring_entries:
                self.cr2_ring_is_static = True

        ring_entries.sort(key=lambda x: x[0])
        self.cr2_ptr_to_idx.clear()
        self.cr2_ring_gids = []
        if ring_entries:
            assert len(ring_entries) <= MAX_CR2_LAYERS, (
                f"Expected <= {MAX_CR2_LAYERS} CR2 ring layers, got {len(ring_entries)}"
            )
            r_ptrs = []
            r_bstrides = []
            for ci, (_, _, kv, gid) in enumerate(ring_entries):
                self.cr2_ptr_to_idx[int(kv.data_ptr())] = ci
                self.cr2_ring_gids.append(gid)
                r_ptrs.append(int(kv.data_ptr()))
                r_bstrides.append(int(kv.stride(0)))  # in floats (fp32)
                self.cr2_state_block_size = int(kv.shape[1])
            self.cr2_ring_ptrs = torch.tensor(r_ptrs, dtype=torch.int64, device=self.device)
            self.cr2_ring_bstrides = torch.tensor(
                r_bstrides, dtype=torch.int64, device=self.device
            )
            self.cr2_ring_bt_ptrs = torch.zeros(
                len(ring_entries), dtype=torch.int64, device=self.device
            )
            self.num_cr2_rings = len(ring_entries)

        self.kv_registered = True
        # Map unique per-layer compressor.norm.weight.data_ptr() -> ci (NEVER HMA-aliased!)
        self.cr2_norm_ptr_to_idx.clear()
        prefix_to_ci = {lname: ci for ci, (_, lname, _, _) in enumerate(ring_entries)}
        if model is not None and ring_entries:
            for mname, mod in model.named_modules():
                sc = getattr(mod, "state_cache", None)
                nm = getattr(mod, "norm", None)
                if sc is not None and nm is not None and hasattr(nm, "weight"):
                    pfx = getattr(sc, "prefix", "") or mname
                    if pfx in prefix_to_ci:
                        self.cr2_norm_ptr_to_idx[int(nm.weight.data_ptr())] = prefix_to_ci[pfx]
            if len(self.cr2_norm_ptr_to_idx) != len(ring_entries):
                raise RuntimeError(
                    f"TreeVerifyRuntime CR2 norm mapping mismatch: mapped {len(self.cr2_norm_ptr_to_idx)} "
                    f"for {len(ring_entries)} rings (prefixes={list(prefix_to_ci.keys())})"
                )

        # Pack flat per-kind layer arrays once so post_verify runs in ONE C++ call!
        def _pack_flat(kind_name: str):
            p_l, b_l, s_l, g_l = [], [], [], []
            for d in self.cache_groups:
                if d.kind == kind_name:
                    p_l.extend(d.cache_ptrs.tolist())
                    b_l.extend(d.block_strides.tolist())
                    s_l.extend(d.states_per_blk.tolist())
                    g_l.extend([d.group_id] * d.num_layers)
            if not p_l:
                return 0, None, None, None, None
            return (
                len(p_l),
                torch.tensor(p_l, dtype=torch.int64, device=self.device),
                torch.tensor(b_l, dtype=torch.int64, device=self.device),
                torch.tensor(s_l, dtype=torch.int32, device=self.device),
                torch.tensor(g_l, dtype=torch.int32, device=self.device),
            )

        self._swa_n, self._swa_ptrs, self._swa_bstrides, self._swa_spbs, self._swa_gids = _pack_flat("swa")
        self._cr1_kv_n, self._cr1_kv_ptrs, self._cr1_kv_bstrides, self._cr1_kv_spbs, self._cr1_kv_gids = _pack_flat("cr1_kv")
        self._cr1_idx_n, self._cr1_idx_ptrs, self._cr1_idx_bstrides, self._cr1_idx_spbs, self._cr1_idx_gids = _pack_flat("cr1_idx")
        self._cr2_kv_n, self._cr2_kv_ptrs, self._cr2_kv_bstrides, self._cr2_kv_spbs, self._cr2_kv_gids = _pack_flat("cr2_kv")
        self._cr2_idx_n, self._cr2_idx_ptrs, self._cr2_idx_bstrides, self._cr2_idx_spbs, self._cr2_idx_gids = _pack_flat("cr2_idx")

        cr2_descs = [d for d in self.cache_groups if d.is_cr2]
        if cr2_descs:
            gids_set = {d.group_id for d in cr2_descs}
            spbs_set = {d.spb for d in cr2_descs}
            tbs_set = {d.token_block_size for d in cr2_descs}
            if len(gids_set) == 1 and len(spbs_set) == 1 and len(tbs_set) == 1:
                self._cr2_gid = cr2_descs[0].group_id
                self._cr2_spb = cr2_descs[0].spb
                self._cr2_tbs = cr2_descs[0].token_block_size
                self._flat_ready = True
            else:
                self._flat_ready = False
        else:
            self._flat_ready = True

        _grp_desc_s = ", ".join(
            f"{d.kind}[g={d.group_id},n={d.num_layers},tbs={d.token_block_size},spb={d.spb},rb={d.record_bytes},bs0={int(d.block_strides[0].item())}]"
            for d in self.cache_groups
        )
        _ring_desc_s = ", ".join(
            f"L{lid}[g={gid},sh={tuple(kv.shape)},st={tuple(kv.stride())}]"
            for lid, _, kv, gid in ring_entries
        )
        logger.info(
            "TreeVerifyRuntime registered KV caches: SWA=%d CR1_KV=%d CR2_KV=%d "
            "CR1_IDX=%d CR2_IDX=%d CR2_RING=%d (state_block_size=%d static=%s norm_map=%d flat=%s) | groups={%s} | rings={%s}",
            counts["swa"], counts["cr1_kv"], counts["cr2_kv"],
            counts["cr1_idx"], counts["cr2_idx"],
            self.num_cr2_rings, self.cr2_state_block_size, self.cr2_ring_is_static,
            len(self.cr2_norm_ptr_to_idx), self._flat_ready,
            _grp_desc_s, _ring_desc_s,
        )
        self._debug_steps_left = 12 if os.environ.get("VLLM_DSV41_TREE_DEBUG", "0") == "1" else 0

    def get_cr2_idx(self, key_tensor: torch.Tensor) -> int:
        ptr = int(key_tensor.data_ptr())
        idx = self.cr2_norm_ptr_to_idx.get(ptr)
        if idx is not None:
            return idx
        idx = self.cr2_ptr_to_idx.get(ptr)
        if idx is not None:
            return idx
        logger.warning_once(
            "TreeVerifyRuntime.get_cr2_idx MISS for ptr=%d (norm=%s, ring=%s)!",
            ptr, tuple(self.cr2_norm_ptr_to_idx.keys()), tuple(self.cr2_ptr_to_idx.keys()),
        )
        return 0

    def clear_request(self, req_idx: int) -> None:
        if 0 <= req_idx < self.max_num_reqs:
            self.req_has_tree[req_idx] = False
            self.req_tree_max_k[req_idx] = 0

    def fallback_to_linear_trunk(
        self, req_idx: int, draft_tokens_table: torch.Tensor
    ) -> None:
        """Replace tree drafts with the saved greedy linear trunk on n=1 -> n>=2 transition."""
        if 0 <= req_idx < self.max_num_reqs and self.req_has_tree[req_idx]:
            k = min(self.req_tree_max_k[req_idx], draft_tokens_table.shape[1])
            if k > 0:
                draft_tokens_table[req_idx, :k].copy_(self.req_linear_trunk[req_idx, :k])
            self.req_has_tree[req_idx] = False
            self.req_tree_max_k[req_idx] = 0

    def commit_proposed_tree(
        self, req_idx: int, n_spec: int, sampler: "TreeMarkovSampler"
    ) -> None:
        """Save newly proposed tree buffers into per-request storage (fused 1-kernel, zero sync)."""
        if not (0 <= req_idx < self.max_num_reqs):
            return
        k = min(int(n_spec), self.max_spec_steps)
        stream = torch.cuda.current_stream(self.device).cuda_stream
        self.lib.dsv41_tree_commit_proposed(
            sampler.tree_parent.data_ptr(),
            sampler.tree_depth.data_ptr(),
            sampler.tree_ancestors.data_ptr(),
            sampler.tree_children.data_ptr(),
            sampler.tree_anc_mask.data_ptr(),
            sampler.live_by_k.data_ptr(),
            sampler.linear_trunk.data_ptr(),
            self.req_tree_parent[req_idx].data_ptr(),
            self.req_tree_depth[req_idx].data_ptr(),
            self.req_tree_ancestors[req_idx].data_ptr(),
            self.req_tree_children[req_idx].data_ptr(),
            self.req_tree_anc_mask[req_idx].data_ptr(),
            self.req_tree_live_k[req_idx].data_ptr(),
            self.req_linear_trunk[req_idx].data_ptr(),
            k,
            stream,
        )
        self.req_has_tree[req_idx] = True
        self.req_tree_max_k[req_idx] = k

    def begin_tree_step(
        self,
        req_idx: int,
        M: int,
        positions: torch.Tensor,
        slot_mappings: torch.Tensor,
        block_tables: tuple[torch.Tensor, ...],
        is_padding: torch.Tensor | None = None,
        allow_conf_mask: bool = True,
    ) -> None:
        """Activate tree verify mode for this n=1 step (0-branch linear fastpath + conf mask, zero sync!)."""
        assert 2 <= M <= MAX_TREE_M
        self.step_active = True
        self.step_M = M
        self.step_req_idx = req_idx
        self.step_slot_mappings = slot_mappings
        self.step_block_tables = block_tables

        use_mask = 1 if (self.use_conf_mask and allow_conf_mask) else 0
        pad_ptr = (
            is_padding.data_ptr()
            if (is_padding is not None and is_padding.is_cuda and is_padding.numel() >= M)
            else 0
        )
        stream = torch.cuda.current_stream(self.device).cuda_stream
        self.lib.dsv41_tree_begin_step(
            self.req_tree_parent[req_idx].data_ptr(),
            self.req_tree_depth[req_idx].data_ptr(),
            self.req_tree_ancestors[req_idx].data_ptr(),
            self.req_tree_children[req_idx].data_ptr(),
            self.req_tree_anc_mask[req_idx].data_ptr(),
            self.req_tree_live_k[req_idx].data_ptr(),
            self.tree_parent_buf.data_ptr(),
            self.tree_depth_buf.data_ptr(),
            self.tree_ancestors_buf.data_ptr(),
            self.tree_children_buf.data_ptr(),
            self.tree_anc_mask_buf.data_ptr(),
            self.tree_mode_flag.data_ptr(),
            self.step_live_k_gpu.data_ptr(),
            pad_ptr,
            positions.data_ptr(),
            self.saved_scratch_positions.data_ptr(),
            self.step_prefix_len_gpu.data_ptr(),
            M,
            use_mask,
            1 if self.enable_linear_fastpath else 0,
            stream,
        )

    def clear_tree_step(self) -> None:
        """Reset fixed-address buffers back to linear mode."""
        if self.step_active:
            self.step_active = False
            self.step_M = 0
            self.step_req_idx = -1
            self.step_slot_mappings = None
            self.step_block_tables = None
            self.tree_mode_flag.zero_()
            self.tree_parent_buf.copy_(self._linear_parent_init)

    def build_cr2_meta(
        self,
        seq_lens: torch.Tensor,
        src_bt: torch.Tensor,
        dst_bt: torch.Tensor | None,
        slot_mapping_out: torch.Tensor,
        decode_seq_lens_out: torch.Tensor | None,
        cr2_spb: int,
        token_block_size: int = 128,
    ) -> None:
        stream = torch.cuda.current_stream(self.device).cuda_stream
        bt_rows = int(dst_bt.shape[0]) if dst_bt is not None else 0
        dst_stride = int(dst_bt.stride(0)) if dst_bt is not None else 0
        self.lib.dsv41_tree_build_cr2_meta(
            seq_lens.data_ptr(),
            self.tree_depth_buf.data_ptr(),
            self.tree_mode_flag.data_ptr(),
            src_bt.data_ptr(),
            dst_bt.data_ptr() if dst_bt is not None else 0,
            slot_mapping_out.data_ptr(),
            decode_seq_lens_out.data_ptr() if decode_seq_lens_out is not None else 0,
            self.step_M,
            int(cr2_spb),
            int(token_block_size),
            int(src_bt.shape[1]),
            bt_rows,
            dst_stride,
            stream,
        )

    def set_cr1_indexer_lens(
        self, seq_lens: torch.Tensor, decode_seq_lens_out: torch.Tensor
    ) -> None:
        stream = torch.cuda.current_stream(self.device).cuda_stream
        self.lib.dsv41_tree_set_cr1_indexer_lens(
            seq_lens.data_ptr(),
            self.tree_mode_flag.data_ptr(),
            decode_seq_lens_out.data_ptr(),
            self.step_M,
            stream,
        )

    def apply_paged_indexer_tail_mask(
        self,
        logits: torch.Tensor,
        row_offset: int,
        compress_ratio: int,
        M_override: int = 0,
    ) -> None:
        rows = int(logits.shape[0])
        eff_M = int(M_override) if M_override > 0 else int(self.step_M)
        if rows <= 0 or eff_M <= 0:
            return
        stream = torch.cuda.current_stream(self.device).cuda_stream
        self.lib.dsv41_tree_apply_paged_tail_mask(
            logits.data_ptr(),
            int(logits.stride(0)),
            int(logits.stride(1)),
            int(logits.shape[1]),
            self.step_prefix_len_gpu.data_ptr(),
            self.tree_anc_mask_buf.data_ptr(),
            self.tree_depth_buf.data_ptr(),
            self.tree_mode_flag.data_ptr(),
            rows,
            int(row_offset),
            eff_M,
            int(compress_ratio),
            stream,
        )

    def apply_candidate_indexer_tail_mask(
        self,
        logits: torch.Tensor,
        candidates: torch.Tensor,
        candidate_block_size: int,
        row_offset: int,
        M_override: int = 0,
    ) -> None:
        rows = int(logits.shape[0])
        eff_M = int(M_override) if M_override > 0 else int(self.step_M)
        if rows <= 0 or eff_M <= 0:
            return
        stream = torch.cuda.current_stream(self.device).cuda_stream
        self.lib.dsv41_tree_apply_candidate_tail_mask(
            logits.data_ptr(),
            int(logits.stride(0)),
            int(logits.stride(1)),
            int(logits.shape[1]),
            candidates.data_ptr(),
            int(candidates.stride(0)),
            int(candidates.shape[1]),
            self.step_prefix_len_gpu.data_ptr(),
            self.tree_anc_mask_buf.data_ptr(),
            self.tree_mode_flag.data_ptr(),
            rows,
            int(row_offset),
            eff_M,
            int(candidate_block_size),
            stream,
        )

    def fill_short_context_tree_topk(
        self,
        topk_indices_buffer: torch.Tensor,
        topk_tokens: int,
        compress_ratio: int,
    ) -> None:
        if not self.step_active or self.step_M <= 0:
            return
        _fill_short_context_tree_topk_kernel[(self.step_M,)](
            topk_indices_buffer,
            self.step_prefix_len_gpu,
            self.tree_anc_mask_buf,
            self.tree_depth_buf,
            self.tree_mode_flag,
            M=self.step_M,
            TOP_K=topk_tokens,
            COMPRESS_RATIO=compress_ratio,
            PADDED_TOP_K=triton.next_power_of_2(topk_tokens),
            MAX_M=MAX_TREE_M,
            num_warps=8,
        )

    def filter_tree_topk_tail(
        self,
        topk_out: torch.Tensor,
        row_offset: int,
        compress_ratio: int,
        M_override: int = 0,
    ) -> None:
        rows = int(topk_out.shape[0])
        eff_M = int(M_override) if M_override > 0 else int(self.step_M)
        if rows <= 0 or eff_M <= 0:
            return
        topk_k = int(topk_out.shape[1])
        assert topk_out.dtype == torch.int32 and topk_out.stride(1) == 1
        stream = torch.cuda.current_stream(self.device).cuda_stream
        self.lib.dsv41_tree_filter_topk_tail(
            topk_out.data_ptr(),
            int(topk_out.stride(0)),
            self.step_prefix_len_gpu.data_ptr(),
            self.tree_anc_mask_buf.data_ptr(),
            self.tree_depth_buf.data_ptr(),
            self.tree_mode_flag.data_ptr(),
            rows,
            int(row_offset),
            eff_M,
            topk_k,
            int(compress_ratio),
            stream,
        )

    def run_tree_rejection_sample(
        self,
        sampled_per_node: torch.Tensor,  # [M] int64
        draft_input_ids: torch.Tensor,   # [M] int64 (input_batch.input_ids[:M])
        sampled_out: torch.Tensor,       # [1, max_cols] int64
        num_sampled_out: torch.Tensor,   # [1] int32
        num_rejected_out: torch.Tensor,  # [1] int32
    ) -> None:
        M = self.step_M
        assert sampled_out.dtype == torch.int64 and num_sampled_out.dtype == torch.int32
        self._spn_i64[:M].copy_(sampled_per_node[:M])
        self._draft_ids_i64[:M].copy_(draft_input_ids[:M])
        stream = torch.cuda.current_stream(self.device).cuda_stream
        self.lib.dsv41_tree_rejection_sample(
            self._spn_i64.data_ptr(),
            self._draft_ids_i64.data_ptr(),
            self.tree_children_buf.data_ptr(),
            self.step_live_k_gpu.data_ptr(),
            sampled_out.data_ptr(),
            num_sampled_out.data_ptr(),
            num_rejected_out.data_ptr(),
            self.win_nodes_gpu.data_ptr(),
            self.need_compact_gpu.data_ptr(),
            M,
            int(sampled_out.shape[1]),
            stream,
        )

    def compact_after_verify(
        self,
        hidden_states: torch.Tensor,
        aux_hidden_states: list[torch.Tensor] | tuple[torch.Tensor, ...] | None,
        sampled_token_ids: torch.Tensor,
        num_sampled: torch.Tensor,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
    ) -> None:
        """Compact all target KV caches, CR2 state rings, and hidden states along winning branch."""
        if not self.step_active:
            return
        assert self.step_slot_mappings is not None
        assert self.step_block_tables is not None
        stream = torch.cuda.current_stream(self.device).cuda_stream
        M = self.step_M

        # Reconstruct win_nodes & need_compact on ALL TP ranks from broadcast sampled_token_ids
        # (critical under batch_sharder where only 1 TP rank ran rejection_sampler!).
        assert sampled_token_ids.dtype == torch.int64 and num_sampled.dtype == torch.int32
        assert positions.dtype == torch.int64

        static_ring_blk = (self.step_req_idx + 1) if self.cr2_ring_is_static else -1
        if self._flat_ready:
            if self.num_cr2_rings > 0 and not self.cr2_ring_is_static and self.cr2_ring_bt_ptrs is not None:
                bt_ptrs_key = tuple(
                    int(self.step_block_tables[gid].data_ptr()) for gid in self.cr2_ring_gids
                )
                if bt_ptrs_key != self._cached_ring_bt_key:
                    self.cr2_ring_bt_ptrs.copy_(
                        torch.tensor(bt_ptrs_key, dtype=torch.int64, device=self.device)
                    )
                    self._cached_ring_bt_key = bt_ptrs_key

            tensors_to_compact: list[torch.Tensor] = [hidden_states]
            if aux_hidden_states is not None:
                for h in aux_hidden_states:
                    if isinstance(h, torch.Tensor) and h.ndim == 2 and h.dtype == torch.bfloat16:
                        tensors_to_compact.append(h)
            nt = len(tensors_to_compact)
            if nt > self._bf16_ptrs.numel():
                self._bf16_ptrs = torch.zeros(nt, dtype=torch.int64, device=self.device)
                self._bf16_strides = torch.zeros(nt, dtype=torch.int64, device=self.device)
            bf_key = (
                tuple(int(t.data_ptr()) for t in tensors_to_compact),
                tuple(int(t.stride(0)) for t in tensors_to_compact),
            )
            if bf_key != self._cached_bf16_key:
                self._bf16_ptrs[:nt].copy_(
                    torch.tensor(bf_key[0], dtype=torch.int64, device=self.device)
                )
                self._bf16_strides[:nt].copy_(
                    torch.tensor(bf_key[1], dtype=torch.int64, device=self.device)
                )
                self._cached_bf16_key = bf_key

            cr2_bt = self.step_block_tables[self._cr2_gid] if self._cr2_gid >= 0 else None
            self.lib.dsv41_tree_post_verify(
                sampled_token_ids.data_ptr(),
                num_sampled.data_ptr(),
                input_ids.data_ptr(),
                1 if input_ids.dtype == torch.int32 else 0,
                self.tree_children_buf.data_ptr(),
                self.win_nodes_gpu.data_ptr(),
                self.need_compact_gpu.data_ptr(),
                self.step_prefix_len_gpu.data_ptr(),
                M,
                self.step_slot_mappings.data_ptr(),
                int(self.step_slot_mappings.stride(0)),
                self._swa_ptrs.data_ptr() if self._swa_n else 0,
                self._swa_bstrides.data_ptr() if self._swa_n else 0,
                self._swa_spbs.data_ptr() if self._swa_n else 0,
                self._swa_gids.data_ptr() if self._swa_n else 0,
                self._swa_n,
                self._cr1_kv_ptrs.data_ptr() if self._cr1_kv_n else 0,
                self._cr1_kv_bstrides.data_ptr() if self._cr1_kv_n else 0,
                self._cr1_kv_spbs.data_ptr() if self._cr1_kv_n else 0,
                self._cr1_kv_gids.data_ptr() if self._cr1_kv_n else 0,
                self._cr1_kv_n,
                self._cr1_idx_ptrs.data_ptr() if self._cr1_idx_n else 0,
                self._cr1_idx_bstrides.data_ptr() if self._cr1_idx_n else 0,
                self._cr1_idx_spbs.data_ptr() if self._cr1_idx_n else 0,
                self._cr1_idx_gids.data_ptr() if self._cr1_idx_n else 0,
                self._cr1_idx_n,
                cr2_bt.data_ptr() if cr2_bt is not None else 0,
                self._cr2_spb,
                self._cr2_tbs,
                int(cr2_bt.shape[1]) if cr2_bt is not None else 0,
                self._compact_src.data_ptr(),
                self._compact_dst.data_ptr(),
                self._compact_ncopy.data_ptr(),
                self._compact_need.data_ptr(),
                self._cr2_kv_ptrs.data_ptr() if self._cr2_kv_n else 0,
                self._cr2_kv_bstrides.data_ptr() if self._cr2_kv_n else 0,
                self._cr2_kv_spbs.data_ptr() if self._cr2_kv_n else 0,
                self._cr2_kv_n,
                self._cr2_idx_ptrs.data_ptr() if self._cr2_idx_n else 0,
                self._cr2_idx_bstrides.data_ptr() if self._cr2_idx_n else 0,
                self._cr2_idx_spbs.data_ptr() if self._cr2_idx_n else 0,
                self._cr2_idx_n,
                self.cr2_raw_staging.data_ptr(),
                self.cr2_ring_ptrs.data_ptr() if self.num_cr2_rings else 0,
                self.cr2_ring_bstrides.data_ptr() if self.num_cr2_rings else 0,
                self.cr2_ring_bt_ptrs.data_ptr() if (self.num_cr2_rings and not self.cr2_ring_is_static) else 0,
                self.cr2_state_block_size,
                static_ring_blk,
                self.num_cr2_rings,
                self._bf16_ptrs.data_ptr(),
                self._bf16_strides.data_ptr(),
                nt,
                int(hidden_states.shape[-1]),
                positions.data_ptr(),
                self.saved_scratch_positions.data_ptr(),
                self.tree_mode_flag.data_ptr(),
                self.tree_parent_buf.data_ptr(),
                stream,
            )
            if getattr(self, "_debug_steps_left", 0) > 0:
                self._debug_steps_left -= 1
                _plen_v = int(self.step_prefix_len_gpu.item())
                _L_v = int(num_sampled[0].item())
                _wn = self.win_nodes_gpu[:_L_v].tolist()
                _nc = int(self.need_compact_gpu.item())
                _stg_max = [round(float(self.cr2_raw_staging[c, :M].abs().max().item()), 4) for c in range(self.num_cr2_rings)]
                _rblks = ([static_ring_blk] * self.num_cr2_rings) if self.cr2_ring_is_static else [int(self.step_block_tables[g][0, 0].item()) for g in self.cr2_ring_gids]
                logger.info(
                    "TREE_DEBUG step: plen=%d M=%d L=%d win=%s need=%d cr2_stg_max=%s ring_blks=%s",
                    _plen_v, M, _L_v, _wn, _nc, _stg_max, _rblks,
                )
            self.step_active = False
            self.step_M = 0
            self.step_req_idx = -1
            self.step_slot_mappings = None
            self.step_block_tables = None
            return
        self._draft_ids_i64[:M].copy_(input_ids[:M])
        self.lib.dsv41_tree_reconstruct_win_nodes(
            sampled_token_ids.data_ptr(),
            num_sampled.data_ptr(),
            self._draft_ids_i64.data_ptr(),
            self.tree_children_buf.data_ptr(),
            self.win_nodes_gpu.data_ptr(),
            self.need_compact_gpu.data_ptr(),
            M,
            stream,
        )

        # 1. Compact every registered KV cache group (SWA, CR1 KV, CR1 Indexer K, CR2 KV, CR2 Indexer K)
        for desc in self.cache_groups:
            if desc.is_cr2:
                bt = self.step_block_tables[desc.group_id]
                self.lib.dsv41_tree_build_group_compact_slots(
                    self.win_nodes_gpu.data_ptr(),
                    num_sampled.data_ptr(),
                    self.step_prefix_len_gpu.data_ptr(),
                    self.tree_mode_flag.data_ptr(),
                    0,
                    bt.data_ptr(),
                    M,
                    desc.spb,
                    desc.token_block_size,
                    int(bt.shape[1]),
                    1,
                    self._compact_src.data_ptr(),
                    self._compact_dst.data_ptr(),
                    self._compact_ncopy.data_ptr(),
                    self._compact_need.data_ptr(),
                    stream,
                )
            else:
                sm = self.step_slot_mappings[desc.group_id]
                self.lib.dsv41_tree_build_group_compact_slots(
                    self.win_nodes_gpu.data_ptr(),
                    num_sampled.data_ptr(),
                    self.step_prefix_len_gpu.data_ptr(),
                    self.tree_mode_flag.data_ptr(),
                    sm.data_ptr(),
                    0,
                    M,
                    desc.spb,
                    desc.token_block_size,
                    0,
                    0,
                    self._compact_src.data_ptr(),
                    self._compact_dst.data_ptr(),
                    self._compact_ncopy.data_ptr(),
                    self._compact_need.data_ptr(),
                    stream,
                )

            if desc.kind in ("cr1_idx", "cr2_idx"):
                self.lib.dsv41_tree_compact_indexer_k(
                    desc.cache_ptrs.data_ptr(),
                    desc.block_strides.data_ptr(),
                    desc.states_per_blk.data_ptr(),
                    self._compact_src.data_ptr(),
                    self._compact_dst.data_ptr(),
                    self._compact_ncopy.data_ptr(),
                    self._compact_need.data_ptr(),
                    desc.num_layers,
                    stream,
                )
            else:
                self.lib.dsv41_tree_compact_interleaved_kv(
                    desc.cache_ptrs.data_ptr(),
                    desc.block_strides.data_ptr(),
                    desc.states_per_blk.data_ptr(),
                    self._compact_src.data_ptr(),
                    self._compact_dst.data_ptr(),
                    self._compact_ncopy.data_ptr(),
                    self._compact_need.data_ptr(),
                    desc.num_layers,
                    desc.record_bytes,
                    stream,
                )

        # 2. Commit winning tail rows to CR2 ring state caches
        if self.num_cr2_rings > 0 and self.cr2_ring_ptrs is not None:
            if not self.cr2_ring_is_static and self.cr2_ring_bt_ptrs is not None:
                bt_ptrs_key = tuple(
                    int(self.step_block_tables[gid].data_ptr()) for gid in self.cr2_ring_gids
                )
                if bt_ptrs_key != self._cached_ring_bt_key:
                    self.cr2_ring_bt_ptrs.copy_(
                        torch.tensor(bt_ptrs_key, dtype=torch.int64, device=self.device)
                    )
                    self._cached_ring_bt_key = bt_ptrs_key
            self.lib.dsv41_tree_commit_cr2_ring_bt(
                self.cr2_raw_staging.data_ptr(),
                self.cr2_ring_ptrs.data_ptr(),
                self.cr2_ring_bstrides.data_ptr(),
                self.cr2_ring_bt_ptrs.data_ptr() if not self.cr2_ring_is_static else 0,
                self.cr2_state_block_size,
                static_ring_blk,
                self.tree_mode_flag.data_ptr(),
                self.win_nodes_gpu.data_ptr(),
                num_sampled.data_ptr(),
                self.step_prefix_len_gpu.data_ptr(),
                self.num_cr2_rings,
                stream,
            )

        # 3. Compact hidden_states & aux_hidden_states in-place for DSpark propose()
        tensors_to_compact: list[torch.Tensor] = [hidden_states]
        if aux_hidden_states is not None:
            for h in aux_hidden_states:
                if isinstance(h, torch.Tensor) and h.ndim == 2 and h.dtype == torch.bfloat16:
                    tensors_to_compact.append(h)
        nt = len(tensors_to_compact)
        if nt > self._bf16_ptrs.numel():
            self._bf16_ptrs = torch.zeros(nt, dtype=torch.int64, device=self.device)
            self._bf16_strides = torch.zeros(nt, dtype=torch.int64, device=self.device)
        bf_key = (
            tuple(int(t.data_ptr()) for t in tensors_to_compact),
            tuple(int(t.stride(0)) for t in tensors_to_compact),
        )
        if bf_key != self._cached_bf16_key:
            self._bf16_ptrs[:nt].copy_(
                torch.tensor(bf_key[0], dtype=torch.int64, device=self.device)
            )
            self._bf16_strides[:nt].copy_(
                torch.tensor(bf_key[1], dtype=torch.int64, device=self.device)
            )
            self._cached_bf16_key = bf_key
        self.lib.dsv41_tree_compact_bf16_rows(
            self._bf16_ptrs.data_ptr(),
            self._bf16_strides.data_ptr(),
            self.win_nodes_gpu.data_ptr(),
            num_sampled.data_ptr(),
            self.need_compact_gpu.data_ptr(),
            nt,
            int(hidden_states.shape[-1]),
            stream,
        )

        if getattr(self, "_debug_steps_left", 0) > 0:
            self._debug_steps_left -= 1
            _plen_v = int(self.step_prefix_len_gpu.item())
            _L_v = int(num_sampled[0].item())
            _wn = self.win_nodes_gpu[:_L_v].tolist()
            _nc = int(self.need_compact_gpu.item())
            _stg_max = [round(float(self.cr2_raw_staging[c, :M].abs().max().item()), 4) for c in range(self.num_cr2_rings)]
            _rblks = [int(self.step_block_tables[g][0, 0].item()) for g in self.cr2_ring_gids]
            logger.info(
                "TREE_DEBUG step: plen=%d M=%d L=%d win=%s need=%d cr2_stg_max=%s ring_blks=%s",
                _plen_v, M, _L_v, _wn, _nc, _stg_max, _rblks,
            )

        # 4. Restore linear scratch positions before speculator.propose() & clear tree step
        self.lib.dsv41_tree_restore_positions(
            positions.data_ptr(),
            self.saved_scratch_positions.data_ptr(),
            M,
            stream,
        )
        self.clear_tree_step()


_GLOBAL_TREE_RT: TreeVerifyRuntime | None = None


def get_tree_runtime() -> TreeVerifyRuntime | None:
    return _GLOBAL_TREE_RT


def init_tree_runtime(
    device: torch.device, max_num_reqs: int, max_spec_steps: int
) -> TreeVerifyRuntime:
    global _GLOBAL_TREE_RT
    if _GLOBAL_TREE_RT is None:
        _GLOBAL_TREE_RT = TreeVerifyRuntime(device, max_num_reqs, max_spec_steps)
    return _GLOBAL_TREE_RT


# ============================================================================
# TreeMarkovSampler (Capturable inside n=1 DSpark FULL CUDA Graph!)
# ============================================================================

class TreeMarkovSampler:
    """Zero-extra-pass T1 best-first Markov tree builder for n=1 DSpark."""

    def __init__(
        self,
        fused_markov: Any,
        n_spec: int,
        device: torch.device,
    ) -> None:
        self.op = fused_markov.op
        self.d2t = fused_markov.d2t
        assert self.d2t is None, "TreeMarkovSampler expects full-vocab S4b/OU (d2t=None)"
        self.n_spec = int(n_spec)
        self.device = device
        self.lib = _load_tree_lib()
        self.nblk = tree_markov_nblk()
        self.inv_temp = 1.0 / max(tree_temp(), 1e-4)
        self.alt_log_pen = tree_alt_log_pen()
        self.rank_dim = int(self.op.w2.shape[1])
        self.shard_width = int(self.op.w2.shape[0])
        self.is_bf16 = 1 if self.op.w1.dtype == torch.bfloat16 else 0

        # Persistent CUDA-graph-safe buffers
        self.blk_out = torch.zeros(
            (self.nblk, TP_SLOT_FLOATS), dtype=torch.float32, device=device
        )
        self.tp_buf = torch.zeros(
            self.op.tp_size * TP_SLOT_FLOATS, dtype=torch.float32, device=device
        )
        self.cur_tok = torch.zeros(1, dtype=torch.int64, device=device)
        self.cur_depth = torch.zeros(1, dtype=torch.int32, device=device)
        self.cur_score = torch.zeros(1, dtype=torch.float32, device=device)
        self.cur_node = torch.zeros(1, dtype=torch.int32, device=device)
        self.cur_alt = torch.zeros(1, dtype=torch.int8, device=device)

        self.cand_score = torch.zeros(MAX_CANDS, dtype=torch.float32, device=device)
        self.cand_tok = torch.zeros(MAX_CANDS, dtype=torch.int64, device=device)
        self.cand_parent = torch.zeros(MAX_CANDS, dtype=torch.int32, device=device)
        self.cand_depth = torch.zeros(MAX_CANDS, dtype=torch.int32, device=device)
        self.cand_used = torch.zeros(MAX_CANDS, dtype=torch.int8, device=device)
        self.cand_is_alt = torch.zeros(MAX_CANDS, dtype=torch.int8, device=device)
        self.frontier_size = torch.zeros(1, dtype=torch.int32, device=device)

        # Output tree metadata (committed to TreeVerifyRuntime after propose())
        self.tree_parent = torch.full((MAX_TREE_M,), -1, dtype=torch.int32, device=device)
        self.tree_depth = torch.zeros((MAX_TREE_M,), dtype=torch.int32, device=device)
        self.tree_ancestors = torch.full(
            (MAX_TREE_M, MAX_TREE_M), -1, dtype=torch.int32, device=device
        )
        self.tree_children = torch.full(
            (MAX_TREE_M, MAX_FANOUT), -1, dtype=torch.int32, device=device
        )
        self.tree_anc_mask = torch.zeros(
            (MAX_TREE_M, MAX_TREE_M), dtype=torch.uint8, device=device
        )
        self.linear_trunk = torch.zeros((self.n_spec,), dtype=torch.int64, device=device)
        self.anchor_buf = torch.zeros((1,), dtype=torch.int64, device=device)
        self.node_score = torch.zeros((MAX_TREE_M,), dtype=torch.float32, device=device)
        self.live_by_k = torch.arange(MAX_TREE_M, dtype=torch.int32, device=device)
        # Calibrated 1u TP4 step cost curve C[0..MAX_TREE_M-1] (ms) from ext_cost_9_c12.json
        _default_costs = [
            6.68, 7.81, 8.43, 8.79, 9.21, 9.68, 10.08, 10.48, 11.14, 11.19,
            11.55, 11.90, 12.25, 12.60, 12.95, 13.30,
        ]
        self.cost_by_k = torch.tensor(_default_costs[:MAX_TREE_M], dtype=torch.float32, device=device)
        self.mask_save_ms = tree_mask_save_ms() if tree_conf_mask_enabled() else 0.0
        self.min_live = tree_min_live()

        # Fused Lamport symm_mem P2P exchange (eliminates 7..9 NCCL all_reduces/step!)
        self._symm_mailbox: torch.Tensor | None = None
        self._symm_peers: torch.Tensor | None = None
        self._symm_gen: torch.Tensor | None = None
        self._use_symm: bool = (self.op.tp_size == 1)
        if (
            self.op.tp_size in (2, 4, 8)
            and os.environ.get("VLLM_DSV41_MARKOV_SYMM_MEM", "1") == "1"
            and os.environ.get("VLLM_DSV41_TREE_SYMM_MEM", "1") == "1"
        ):
            try:
                import torch.distributed as dist
                import torch.distributed._symmetric_memory as symm_mem
                from vllm.distributed import get_tp_group
                from vllm.models.deepseek_v41.nvidia.specialized_decode.ampere.all_reduce import (
                    ampere_peer_topology,
                )
                topo = ampere_peer_topology()
                if topo is not None:
                    grp = get_tp_group().device_group
                    self._symm_mailbox = symm_mem.empty(
                        3 * self.op.tp_size * 16, dtype=torch.int32, device=device
                    )
                    handle = symm_mem.rendezvous(self._symm_mailbox, grp)
                    self._symm_peers = torch.tensor(
                        handle.buffer_ptrs, dtype=torch.int64, device=device
                    )
                    self._symm_mailbox.zero_()
                    self._symm_gen = torch.zeros(1, dtype=torch.int32, device=device)
                    torch.cuda.synchronize(device)
                    dist.barrier(group=grp)
                    self._use_symm = True
                    logger.info_once(
                        "Tree-DSpark T1 using fused Lamport symm_mem P2P exchange (%s, tp=%d).",
                        topo, self.op.tp_size,
                    )
            except Exception as _exc:
                logger.warning_once("Tree-DSpark symm_mem init failed (%s); falling back to NCCL.", _exc)
                self._use_symm = False

        logger.info_once(
            "Tree-DSpark T1 enabled: T=%.2f alt_pen=%.2f nblk=%d tp=%d symm=%s",
            1.0 / self.inv_temp, self.alt_log_pen, self.nblk, self.op.tp_size, self._use_symm,
        )

    def sample(
        self,
        base_logits: torch.Tensor,   # [1, n_steps, shard_width]
        anchor_ids: torch.Tensor,    # [1]
        draft_tokens: torch.Tensor,  # [max_num_reqs, max_spec_steps]
        num_steps: int | None = None,
    ) -> None:
        n_steps = self.n_spec if num_steps is None else min(int(num_steps), self.n_spec)
        op = self.op
        stream = torch.cuda.current_stream(self.device).cuda_stream
        self.anchor_buf.copy_(anchor_ids[:1])

        base_2d = base_logits[0]  # [n_steps, shard_width]
        assert base_2d.stride(-1) == 1

        if self._use_symm:
            peers_ptr = self._symm_peers.data_ptr() if self._symm_peers is not None else 0
            gen_ptr = self._symm_gen.data_ptr() if self._symm_gen is not None else 0
            self.lib.dsv41_tree_markov_sample_symm(
                self.anchor_buf.data_ptr(),
                self.cur_tok.data_ptr(),
                self.cur_depth.data_ptr(),
                op.w1.data_ptr(),
                op.w2.data_ptr(),
                base_2d.data_ptr(),
                self.blk_out.data_ptr(),
                int(op.w1.stride(0)),
                int(op.w2.stride(0)),
                int(base_2d.stride(0)),
                int(op.num_valid),
                self.shard_width,
                int(op.vocab_start),
                self.rank_dim,
                self.nblk,
                int(op.tp_rank),
                int(op.tp_size),
                self.inv_temp,
                self.is_bf16,
                peers_ptr,
                gen_ptr,
                draft_tokens.data_ptr(),
                self.linear_trunk.data_ptr(),
                self.tree_parent.data_ptr(),
                self.tree_depth.data_ptr(),
                self.tree_ancestors.data_ptr(),
                self.tree_children.data_ptr(),
                self.tree_anc_mask.data_ptr(),
                self.cand_score.data_ptr(),
                self.cand_tok.data_ptr(),
                self.cand_parent.data_ptr(),
                self.cand_depth.data_ptr(),
                self.cand_used.data_ptr(),
                self.cand_is_alt.data_ptr(),
                self.frontier_size.data_ptr(),
                self.cur_score.data_ptr(),
                self.cur_node.data_ptr(),
                self.cur_alt.data_ptr(),
                self.node_score.data_ptr(),
                self.live_by_k.data_ptr(),
                self.cost_by_k.data_ptr(),
                self.mask_save_ms,
                self.min_live,
                n_steps,
                self.alt_log_pen,
                stream,
            )
        else:
            self.lib.dsv41_tree_beam_init_cursor(
                self.anchor_buf.data_ptr(),
                self.cur_tok.data_ptr(),
                self.cur_depth.data_ptr(),
                stream,
            )
            for m_idx in range(1, n_steps + 1):
                self.lib.dsv41_tree_markov_expand(
                    self.cur_tok.data_ptr(),
                    self.cur_depth.data_ptr(),
                    op.w1.data_ptr(),
                    op.w2.data_ptr(),
                    base_2d.data_ptr(),
                    self.blk_out.data_ptr(),
                    self.tp_buf.data_ptr(),
                    int(op.w1.stride(0)),
                    int(op.w2.stride(0)),
                    int(base_2d.stride(0)),
                    int(op.num_valid),
                    self.shard_width,
                    int(op.vocab_start),
                    self.rank_dim,
                    self.nblk,
                    int(op.tp_rank),
                    int(op.tp_size),
                    self.inv_temp,
                    self.is_bf16,
                    stream,
                )
                if op.tp_size > 1:
                    reduced = tensor_model_parallel_all_reduce(self.tp_buf)
                else:
                    reduced = self.tp_buf

                self.lib.dsv41_tree_beam_step_update(
                    reduced.data_ptr(),
                    self.anchor_buf.data_ptr(),
                    draft_tokens.data_ptr(),
                    self.linear_trunk.data_ptr(),
                    self.tree_parent.data_ptr(),
                    self.tree_depth.data_ptr(),
                    self.tree_ancestors.data_ptr(),
                    self.tree_children.data_ptr(),
                    self.tree_anc_mask.data_ptr(),
                    self.cand_score.data_ptr(),
                    self.cand_tok.data_ptr(),
                    self.cand_parent.data_ptr(),
                    self.cand_depth.data_ptr(),
                    self.cand_used.data_ptr(),
                    self.cand_is_alt.data_ptr(),
                    self.frontier_size.data_ptr(),
                    self.cur_tok.data_ptr(),
                    self.cur_depth.data_ptr(),
                    self.cur_score.data_ptr(),
                    self.cur_node.data_ptr(),
                    self.cur_alt.data_ptr(),
                    self.node_score.data_ptr(),
                    self.live_by_k.data_ptr(),
                    self.cost_by_k.data_ptr(),
                    self.mask_save_ms,
                    self.min_live,
                    m_idx,
                    n_steps,
                    int(op.tp_size),
                    self.alt_log_pen,
                    stream,
                )
