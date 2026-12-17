// SPDX-License-Identifier: Apache-2.0
// DeepSeek-V4.1-Flash SM80 Tree-DSpark T1 CUDA Kernels (_dsv41_tree.so)
// 100% CUDA-graph-capturable, zero host sync, bit-deterministic across TP4 ranks.

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

static constexpr int MAX_TREE_M = 16;
static constexpr int MAX_FANOUT = 4;
static constexpr int MAX_CANDS  = 80;
static constexpr int TP_SLOT_FLOATS = 10; // (m_r, s_r, v0, id0, v1, id1, v2, id2, v3, id3)

struct TopItem {
    float val;
    int id;
};

__device__ __forceinline__ bool top_better(const TopItem& a, const TopItem& b) {
    if (a.val != b.val) return a.val > b.val;
    return a.id < b.id; // deterministic lowest-id tie break across TP ranks
}

__device__ __forceinline__ void top4_insert(TopItem top[4], float val, int id) {
    TopItem cand{val, id};
    if (!top_better(cand, top[3])) return;
    top[3] = cand;
    if (top_better(top[3], top[2])) { TopItem tmp = top[2]; top[2] = top[3]; top[3] = tmp; }
    if (top_better(top[2], top[1])) { TopItem tmp = top[1]; top[1] = top[2]; top[2] = tmp; }
    if (top_better(top[1], top[0])) { TopItem tmp = top[0]; top[0] = top[1]; top[1] = tmp; }
}

__device__ __forceinline__ void top4_merge(TopItem dst[4], const TopItem src[4]) {
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        if (src[i].id >= 0) top4_insert(dst, src[i].val, src[i].id);
    }
}

template <typename T>
__device__ __forceinline__ float to_f32(T x);
template <>
__device__ __forceinline__ float to_f32<__nv_bfloat16>(__nv_bfloat16 x) { return __bfloat162float(x); }
template <>
__device__ __forceinline__ float to_f32<__half>(__half x) { return __half2float(x); }

template <typename T>
__device__ __forceinline__ float round_to_ety_f32(float x);
template <>
__device__ __forceinline__ float round_to_ety_f32<__nv_bfloat16>(float x) {
    return __bfloat162float(__float2bfloat16(x));
}
template <>
__device__ __forceinline__ float round_to_ety_f32<__half>(float x) {
    return __half2float(__float2half(x));
}

template <typename T>
__device__ __forceinline__ float2 u32_to_f32x2(uint32_t u);
template <>
__device__ __forceinline__ float2 u32_to_f32x2<__nv_bfloat16>(uint32_t u) {
    __nv_bfloat162 b;
    memcpy(&b, &u, sizeof(u));
    return __bfloat1622float2(b);
}
template <>
__device__ __forceinline__ float2 u32_to_f32x2<__half>(uint32_t u) {
    __half2 h;
    memcpy(&h, &u, sizeof(u));
    return __half22float2(h);
}

template <typename T>
__device__ __forceinline__ float dot_uint4_e8(
    uint4 wv, float e0, float e1, float e2, float e3, float e4, float e5, float e6, float e7
) {
    float2 q0 = u32_to_f32x2<T>(wv.x);
    float2 q1 = u32_to_f32x2<T>(wv.y);
    float2 q2 = u32_to_f32x2<T>(wv.z);
    float2 q3 = u32_to_f32x2<T>(wv.w);
    float a = fmaf(q0.x, e0, q0.y * e1);
    a = fmaf(q1.x, e2, fmaf(q1.y, e3, a));
    a = fmaf(q2.x, e4, fmaf(q2.y, e5, a));
    a = fmaf(q3.x, e6, fmaf(q3.y, e7, a));
    return a;
}

__device__ __forceinline__ void tree_compute_live_by_k(
    const float* __restrict__ node_score,
    const float* __restrict__ cost_by_k,
    float mask_save_ms,
    int32_t min_live,
    int n_spec,
    int32_t* __restrict__ live_by_k_out
) {
    if (live_by_k_out == nullptr) return;
    live_by_k_out[0] = 0;
    if (cost_by_k == nullptr || mask_save_ms <= 0.0f) {
        for (int ks = 1; ks < MAX_TREE_M; ++ks) live_by_k_out[ks] = ks;
        return;
    }
    float E[MAX_TREE_M];
    E[0] = 1.0f;
    for (int m = 1; m <= n_spec && m < MAX_TREE_M; ++m) {
        float sc = node_score[m];
        float pr = (sc > -20.0f) ? __expf(fminf(sc, 0.0f)) : 0.0f;
        E[m] = E[m - 1] + pr;
    }
    for (int ks = 1; ks <= n_spec && ks < MAX_TREE_M; ++ks) {
        float c_full = cost_by_k[ks];
        int lo = (min_live < ks) ? ((min_live > 1) ? min_live : 1) : ks;
        int best_lv = ks;
        float best_rate = -1.0f;
        for (int lv = lo; lv <= ks; ++lv) {
            float c_ms = fmaxf(0.5f, c_full - mask_save_ms * (float)(ks - lv));
            float rate = E[lv] / c_ms;
            if (rate > best_rate) {
                best_rate = rate;
                best_lv = lv;
            }
        }
        live_by_k_out[ks] = best_lv;
    }
    for (int ks = n_spec + 1; ks < MAX_TREE_M; ++ks) {
        live_by_k_out[ks] = ks;
    }
}

// ============================================================================
// 1A. Stage-1 Markov Shard GEMV + Block-level (max, sum_exp, top4)
// Grid: (nblk,), Block: (256,)
// Computes lg[v] = ((base[cur_depth, v] + dot(w1[cur_tok], w2[v])) rounded to ety) * inv_temp
// ============================================================================
template <typename T>
__global__ void tree_markov_shard_stage1_kernel(
    const int64_t* __restrict__ cur_tok_ptr,    // [1] token id (target vocab)
    const int32_t* __restrict__ cur_depth_ptr,  // [1] base_logits step index (0..n_spec-1), or <0 if skip
    const T* __restrict__ w1,                   // [target_vocab, R]
    const T* __restrict__ w2,                   // [shard_width, R]
    const T* __restrict__ base,                 // [n_spec, shard_width]
    float* __restrict__ blk_out,                // [nblk, 10]
    int64_t stride_w1_v,
    int64_t stride_w2_n,
    int64_t stride_base_s,
    int num_valid,
    int shard_width,
    int vocab_start,
    int R,
    float inv_temp
) {
    const int pid = blockIdx.x;
    const int nblk = gridDim.x;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int step = cur_depth_ptr[0];

    __shared__ float s_e[256];
    __shared__ float s_max[8];
    __shared__ float s_sum[8];
    __shared__ TopItem s_top[8][4];

    if (step < 0) {
        if (tid == 0) {
            float* out = blk_out + pid * TP_SLOT_FLOATS;
            out[0] = -1e30f;
            out[1] = 0.0f;
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                out[2 + 2 * k] = -1e30f;
                out[3 + 2 * k] = -1.0f;
            }
        }
        return;
    }

    int64_t tok = cur_tok_ptr[0];
    if (tok < 0 || tok >= (int64_t)vocab_start + (int64_t)shard_width * 8) tok = 0;
    if (tid < R) {
        s_e[tid] = to_f32(w1[tok * stride_w1_v + tid]);
    }
    __syncthreads();

    const T* base_row = base + (int64_t)step * stride_base_s;
    const int cols_per_blk = (shard_width + nblk - 1) / nblk;
    const int col_lo = pid * cols_per_blk;
    const int col_hi = min(col_lo + cols_per_blk, num_valid);

    float w_max = -1e30f;
    float w_sum = 0.0f;
    TopItem w_top[4];
    #pragma unroll
    for (int k = 0; k < 4; ++k) w_top[k] = {-1e30f, -1};

    if (R == 256 && (stride_w2_n & 7) == 0) {
        // Ultra-fast 4-row pipelined path: 1 warp per row, 4x uint4 loads in flight + f32x2 FMA!
        const int r0 = lane * 8;
        const float e0 = s_e[r0 + 0], e1 = s_e[r0 + 1], e2 = s_e[r0 + 2], e3 = s_e[r0 + 3];
        const float e4 = s_e[r0 + 4], e5 = s_e[r0 + 5], e6 = s_e[r0 + 6], e7 = s_e[r0 + 7];

        auto update_row = [&](float acc_in, int c_idx) __attribute__((always_inline)) {
            float prod = round_to_ety_f32<T>(acc_in);
            float bval = to_f32(__ldg(base_row + c_idx));
            float lg = round_to_ety_f32<T>(prod + bval) * inv_temp;
            if (isnan(lg)) lg = -1e30f;
            if (lg > w_max) {
                w_sum = (w_max > lg - 18.0f) ? (w_sum * __expf(w_max - lg) + 1.0f) : 1.0f;
                w_max = lg;
            } else if (lg > w_max - 18.0f) {
                w_sum += __expf(lg - w_max);
            }
            if (lg >= w_top[3].val) {
                top4_insert(w_top, lg, vocab_start + c_idx);
            }
        };

        int col = col_lo + warp;
        for (; col + 24 < col_hi; col += 32) {
            const uint4 wv0 = __ldg(reinterpret_cast<const uint4*>(w2 + (int64_t)(col +  0) * stride_w2_n) + lane);
            const uint4 wv1 = __ldg(reinterpret_cast<const uint4*>(w2 + (int64_t)(col +  8) * stride_w2_n) + lane);
            const uint4 wv2 = __ldg(reinterpret_cast<const uint4*>(w2 + (int64_t)(col + 16) * stride_w2_n) + lane);
            const uint4 wv3 = __ldg(reinterpret_cast<const uint4*>(w2 + (int64_t)(col + 24) * stride_w2_n) + lane);
            float a0 = dot_uint4_e8<T>(wv0, e0, e1, e2, e3, e4, e5, e6, e7);
            float a1 = dot_uint4_e8<T>(wv1, e0, e1, e2, e3, e4, e5, e6, e7);
            float a2 = dot_uint4_e8<T>(wv2, e0, e1, e2, e3, e4, e5, e6, e7);
            float a3 = dot_uint4_e8<T>(wv3, e0, e1, e2, e3, e4, e5, e6, e7);
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                a0 += __shfl_down_sync(0xffffffff, a0, off);
                a1 += __shfl_down_sync(0xffffffff, a1, off);
                a2 += __shfl_down_sync(0xffffffff, a2, off);
                a3 += __shfl_down_sync(0xffffffff, a3, off);
            }
            if (lane == 0) {
                update_row(a0, col + 0);
                update_row(a1, col + 8);
                update_row(a2, col + 16);
                update_row(a3, col + 24);
            }
        }
        for (; col < col_hi; col += 8) {
            const uint4 wv = __ldg(reinterpret_cast<const uint4*>(w2 + (int64_t)col * stride_w2_n) + lane);
            float acc = dot_uint4_e8<T>(wv, e0, e1, e2, e3, e4, e5, e6, e7);
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                acc += __shfl_down_sync(0xffffffff, acc, off);
            }
            if (lane == 0) {
                update_row(acc, col);
            }
        }
        if (lane == 0) {
            s_max[warp] = w_max;
            s_sum[warp] = w_sum;
            #pragma unroll
            for (int k = 0; k < 4; ++k) s_top[warp][k] = w_top[k];
        }
    } else {
        // Generic fallback for non-256 rank
        for (int col = col_lo + tid; col < col_hi; col += 256) {
            const T* wrow = w2 + (int64_t)col * stride_w2_n;
            float acc = 0.0f;
            for (int r = 0; r < R; ++r) acc = fmaf(to_f32(wrow[r]), s_e[r], acc);
            float prod = round_to_ety_f32<T>(acc);
            float bval = to_f32(base_row[col]);
            float lg = round_to_ety_f32<T>(prod + bval) * inv_temp;
            if (isnan(lg)) lg = -1e30f;
            if (lg > w_max) {
                w_sum = w_sum * __expf(w_max - lg) + 1.0f;
                w_max = lg;
            } else if (lg > -1e29f) {
                w_sum += __expf(lg - w_max);
            }
            top4_insert(w_top, lg, vocab_start + col);
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float om = __shfl_down_sync(0xffffffff, w_max, off);
            float os = __shfl_down_sync(0xffffffff, w_sum, off);
            if (om > w_max) {
                w_sum = w_sum * __expf(w_max - om) + os;
                w_max = om;
            } else if (om > -1e29f) {
                w_sum += os * __expf(om - w_max);
            }
            TopItem other[4];
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                other[k].val = __shfl_down_sync(0xffffffff, w_top[k].val, off);
                other[k].id  = __shfl_down_sync(0xffffffff, w_top[k].id, off);
            }
            top4_merge(w_top, other);
        }
        if (lane == 0) {
            s_max[warp] = w_max;
            s_sum[warp] = w_sum;
            #pragma unroll
            for (int k = 0; k < 4; ++k) s_top[warp][k] = w_top[k];
        }
    }
    __syncthreads();

    if (tid == 0) {
        float bm = s_max[0];
        float bs = s_sum[0];
        TopItem bt[4];
        #pragma unroll
        for (int k = 0; k < 4; ++k) bt[k] = s_top[0][k];
        for (int w = 1; w < 8; ++w) {
            float wm = s_max[w];
            float ws = s_sum[w];
            if (wm > bm) {
                bs = bs * __expf(bm - wm) + ws;
                bm = wm;
            } else if (wm > -1e29f) {
                bs += ws * __expf(wm - bm);
            }
            top4_merge(bt, s_top[w]);
        }
        float* out = blk_out + pid * TP_SLOT_FLOATS;
        out[0] = bm;
        out[1] = bs;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            out[2 + 2 * k] = bt[k].val;
            out[3 + 2 * k] = (float)bt[k].id;
        }
    }
}

// ============================================================================
// 1B. Stage-2 Shard Reduction -> TP4 All-Reduce Buffer [tp_size * 10]
// Grid: (1,), Block: (256,)
// ============================================================================
__global__ void tree_markov_shard_stage2_kernel(
    const float* __restrict__ blk_out, // [nblk, 10]
    float* __restrict__ tp_buf,        // [tp_size * 10] (sum-all_reduced across TP ranks!)
    int nblk,
    int tp_rank,
    int tp_size
) {
    const int tid = threadIdx.x;
    // Zero entire tp_buf first so sum-all_reduce acts as all_gather
    if (tid < tp_size * TP_SLOT_FLOATS) {
        tp_buf[tid] = 0.0f;
    }

    float lm = -1e30f;
    float ls = 0.0f;
    TopItem lt[4];
    #pragma unroll
    for (int k = 0; k < 4; ++k) lt[k] = {-1e30f, -1};

    for (int b = tid; b < nblk; b += 256) {
        const float* row = blk_out + b * TP_SLOT_FLOATS;
        float bm = row[0];
        float bs = row[1];
        if (bm > lm) {
            ls = ls * __expf(lm - bm) + bs;
            lm = bm;
        } else if (bm > -1e29f) {
            ls += bs * __expf(bm - lm);
        }
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            int id = (int)row[3 + 2 * k];
            if (id >= 0) top4_insert(lt, row[2 + 2 * k], id);
        }
    }

    __shared__ float s_max[8];
    __shared__ float s_sum[8];
    __shared__ TopItem s_top[8][4];

    const int lane = tid & 31;
    const int warp = tid >> 5;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float om = __shfl_down_sync(0xffffffff, lm, off);
        float os = __shfl_down_sync(0xffffffff, ls, off);
        if (om > lm) {
            ls = ls * __expf(lm - om) + os;
            lm = om;
        } else if (om > -1e29f) {
            ls += os * __expf(om - lm);
        }
        TopItem other[4];
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            other[k].val = __shfl_down_sync(0xffffffff, lt[k].val, off);
            other[k].id  = __shfl_down_sync(0xffffffff, lt[k].id, off);
        }
        top4_merge(lt, other);
    }
    if (lane == 0) {
        s_max[warp] = lm;
        s_sum[warp] = ls;
        #pragma unroll
        for (int k = 0; k < 4; ++k) s_top[warp][k] = lt[k];
    }
    __syncthreads();

    if (tid == 0) {
        float gm = s_max[0];
        float gs = s_sum[0];
        TopItem gt[4];
        #pragma unroll
        for (int k = 0; k < 4; ++k) gt[k] = s_top[0][k];
        for (int w = 1; w < 8; ++w) {
            float wm = s_max[w];
            float ws = s_sum[w];
            if (wm > gm) {
                gs = gs * __expf(gm - wm) + ws;
                gm = wm;
            } else if (wm > -1e29f) {
                gs += ws * __expf(wm - gm);
            }
            top4_merge(gt, s_top[w]);
        }
        float* dst = tp_buf + tp_rank * TP_SLOT_FLOATS;
        dst[0] = gm;
        dst[1] = gs;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            dst[2 + 2 * k] = gt[k].val;
            dst[3 + 2 * k] = (float)gt[k].id;
        }
    }
}

// ============================================================================
// 1C. Best-First Tree Beam State Update (Single-Block GPU Kernel)
// Runs on EVERY TP rank with IDENTICAL inputs after TP4 all_reduce(tp_buf)!
// Step m_idx = 1..n_spec:
//   - m_idx == 1: initializes root (node 0) & frontier from root's tp_buf, pops node 1!
//   - m_idx > 1 : inserts children of node (m_idx - 1) from tp_buf, pops node m_idx!
//   - Also updates cur_tok_ptr, cur_depth_ptr for the NEXT step's expansion!
// ============================================================================
__global__ void tree_beam_step_update_kernel(
    const float* __restrict__ tp_buf,     // [tp_size * 10]
    const int64_t* __restrict__ anchor_id,// [1] root token id
    int64_t* __restrict__ draft_tokens,   // [n_spec] out (nodes 1..n_spec)
    int64_t* __restrict__ linear_trunk,   // [n_spec] out (greedy trunk fallback for n>=2 transition)
    int32_t* __restrict__ tree_parent,    // [MAX_TREE_M]
    int32_t* __restrict__ tree_depth,     // [MAX_TREE_M]
    int32_t* __restrict__ tree_ancestors, // [MAX_TREE_M, MAX_TREE_M]
    int32_t* __restrict__ tree_children,  // [MAX_TREE_M, MAX_FANOUT]
    uint8_t* __restrict__ tree_anc_mask,  // [MAX_TREE_M, MAX_TREE_M] (bool)
    // Persistent frontier scratch (sized MAX_CANDS)
    float* __restrict__ cand_score,
    int64_t* __restrict__ cand_tok,
    int32_t* __restrict__ cand_parent,
    int32_t* __restrict__ cand_depth,
    int8_t* __restrict__ cand_used,
    int8_t* __restrict__ cand_is_alt,
    int32_t* __restrict__ frontier_size,  // [1]
    // Expansion cursor for next step
    int64_t* __restrict__ cur_tok_ptr,    // [1]
    int32_t* __restrict__ cur_depth_ptr,  // [1]
    float* __restrict__ cur_score_ptr,    // [1]
    int32_t* __restrict__ cur_node_ptr,   // [1]
    int8_t* __restrict__ cur_alt_ptr,     // [1]
    float* __restrict__ node_score_out,
    int32_t* __restrict__ live_by_k_out,
    const float* __restrict__ cost_by_k,
    float mask_save_ms,
    int32_t min_live,
    int m_idx,        // 1..n_spec (node index being added)
    int n_spec,       // 7 or 9 (max depth)
    int tp_size,
    float alt_log_pen // e.g. 0.25f
) {
    if (threadIdx.x != 0) return;

    // 1. On m_idx == 1, initialize root node 0 & clear tree metadata / frontier
    if (m_idx == 1) {
        frontier_size[0] = 0;
        for (int i = 0; i < MAX_TREE_M; ++i) {
            tree_parent[i] = -1;
            tree_depth[i] = 0;
            for (int j = 0; j < MAX_TREE_M; ++j) {
                tree_ancestors[i * MAX_TREE_M + j] = -1;
                tree_anc_mask[i * MAX_TREE_M + j] = 0;
            }
            for (int f = 0; f < MAX_FANOUT; ++f) {
                tree_children[i * MAX_FANOUT + f] = -1;
            }
        }
        tree_ancestors[0] = 0;
        tree_anc_mask[0] = 1;
        if (node_score_out != nullptr) {
            node_score_out[0] = 0.0f;
            for (int i = 1; i < MAX_TREE_M; ++i) node_score_out[i] = -30.0f;
        }
        for (int s = 0; s < n_spec; ++s) linear_trunk[s] = anchor_id[0];
        cur_node_ptr[0] = 0;
        cur_score_ptr[0] = 0.0f;
        cur_alt_ptr[0] = 0;
    }

    // 2. Reconstruct exact global logsumexp and global top-4 from tp_buf
    const int expanded_step = cur_depth_ptr[0];
    if (expanded_step >= 0) {
        float gm = -1e30f;
        for (int r = 0; r < tp_size; ++r) {
            float rm = tp_buf[r * TP_SLOT_FLOATS + 0];
            if (rm > gm) gm = rm;
        }
        float gz = 0.0f;
        for (int r = 0; r < tp_size; ++r) {
            float rm = tp_buf[r * TP_SLOT_FLOATS + 0];
            float rs = tp_buf[r * TP_SLOT_FLOATS + 1];
            if (rm > -1e29f) gz += rs * expf(rm - gm);
        }
        float lse = gm + logf(fmaxf(gz, 1e-30f));

        TopItem gtop[4];
        for (int k = 0; k < 4; ++k) gtop[k] = {-1e30f, -1};
        for (int r = 0; r < tp_size; ++r) {
            const float* slot = tp_buf + r * TP_SLOT_FLOATS;
            for (int k = 0; k < 4; ++k) {
                int id = (int)slot[3 + 2 * k];
                if (id >= 0) top4_insert(gtop, slot[2 + 2 * k], id);
            }
        }

        // Insert top-4 children of cur_node into frontier
        const int p_node = cur_node_ptr[0];
        const float p_sc = cur_score_ptr[0];
        const int8_t p_alt = cur_alt_ptr[0];
        const int c_depth = expanded_step + 1; // 1..n_spec
        const float pen = p_alt ? alt_log_pen : 0.0f;
        int fsz = frontier_size[0];
        for (int k = 0; k < MAX_FANOUT; ++k) {
            if (gtop[k].id < 0 || fsz >= MAX_CANDS) break;
            float lp = gtop[k].val - lse;
            cand_score[fsz]  = p_sc + lp - pen;
            cand_tok[fsz]    = (int64_t)gtop[k].id;
            cand_parent[fsz] = p_node;
            cand_depth[fsz]  = c_depth;
            cand_used[fsz]   = 0;
            cand_is_alt[fsz] = (p_alt || (k > 0)) ? 1 : 0;
            fsz++;
        }
        frontier_size[0] = fsz;
    }

    // 3. Pop best unused candidate from frontier -> becomes node m_idx!
    int best_c = -1;
    float best_sc = -1e30f;
    int64_t best_id = 0x7fffffff;
    const int fsz = frontier_size[0];
    for (int c = 0; c < fsz; ++c) {
        if (cand_used[c]) continue;
        float sc = cand_score[c];
        int64_t id = cand_tok[c];
        if (best_c < 0 || sc > best_sc || (sc == best_sc && id < best_id)) {
            best_c = c;
            best_sc = sc;
            best_id = id;
        }
    }

    if (best_c < 0) {
        // Fallback (should never happen): duplicate root token at depth 1
        draft_tokens[m_idx - 1] = anchor_id[0];
        tree_parent[m_idx] = 0;
        tree_depth[m_idx] = 1;
        cur_depth_ptr[0] = -1;
        if (m_idx == n_spec) {
            tree_compute_live_by_k(node_score_out, cost_by_k, mask_save_ms, min_live, n_spec, live_by_k_out);
        }
        return;
    }

    cand_used[best_c] = 1;
    int64_t u_tok = cand_tok[best_c];
    if (u_tok < 0 || u_tok >= 131072) u_tok = 0;
    const int u_par     = cand_parent[best_c];
    const int u_dep     = cand_depth[best_c];
    const int8_t u_alt  = cand_is_alt[best_c];

    draft_tokens[m_idx - 1] = u_tok;
    tree_parent[m_idx] = u_par;
    tree_depth[m_idx]  = u_dep;

    // Copy ancestor chain & ancestor mask from parent + self
    for (int k = 0; k < u_dep; ++k) {
        tree_ancestors[m_idx * MAX_TREE_M + k] = tree_ancestors[u_par * MAX_TREE_M + k];
    }
    tree_ancestors[m_idx * MAX_TREE_M + u_dep] = m_idx;
    for (int v = 0; v < MAX_TREE_M; ++v) {
        tree_anc_mask[m_idx * MAX_TREE_M + v] = tree_anc_mask[u_par * MAX_TREE_M + v];
    }
    tree_anc_mask[m_idx * MAX_TREE_M + m_idx] = 1;

    // Append m_idx to parent's children list
    for (int f = 0; f < MAX_FANOUT; ++f) {
        if (tree_children[u_par * MAX_FANOUT + f] < 0) {
            tree_children[u_par * MAX_FANOUT + f] = m_idx;
            break;
        }
    }

    // Track greedy linear trunk (u_alt == 0)
    if (!u_alt && u_dep >= 1 && u_dep <= n_spec) {
        linear_trunk[u_dep - 1] = u_tok;
    }

    if (node_score_out != nullptr && m_idx < MAX_TREE_M) {
        node_score_out[m_idx] = best_sc;
    }
    // Prepare expansion cursor for NEXT step (if u_dep < n_spec)
    cur_node_ptr[0]  = m_idx;
    cur_tok_ptr[0]   = u_tok;
    cur_score_ptr[0] = best_sc;
    cur_alt_ptr[0]   = u_alt;
    cur_depth_ptr[0] = (u_dep < n_spec) ? u_dep : -1;
    if (m_idx == n_spec) {
        tree_compute_live_by_k(node_score_out, cost_by_k, mask_save_ms, min_live, n_spec, live_by_k_out);
    }
}

// Initialize cursor before step 1 (reads anchor_id[0] on GPU, zero sync)
__global__ void tree_beam_init_cursor_kernel(
    const int64_t* __restrict__ anchor_id,
    int64_t* __restrict__ cur_tok_ptr,
    int32_t* __restrict__ cur_depth_ptr
) {
    if (threadIdx.x == 0) {
        cur_tok_ptr[0] = anchor_id[0];
        cur_depth_ptr[0] = 0;
    }
}

// ============================================================================
// 2. Tree Rejection Sampler (1 CTA, 32 threads, zero host sync!)
// Works for BOTH greedy (sampled_per_node = argmax) AND stochastic
// (sampled_per_node = sample(p_target[u])) because T1 siblings are distinct!
// ============================================================================
__global__ void tree_rejection_sample_kernel(
    const int64_t* __restrict__ sampled_per_node, // [M] target sampled token at each node
    const int64_t* __restrict__ draft_input_ids,  // [M] input_ids[0..M-1]
    const int32_t* __restrict__ tree_children,    // [MAX_TREE_M, MAX_FANOUT]
    const int32_t* __restrict__ step_live_k_ptr,  // [1] max live node idx (<= M-1), or nullptr
    int64_t* __restrict__ sampled_out,            // [1, max_cols]
    int32_t* __restrict__ num_sampled_out,        // [1]
    int32_t* __restrict__ num_rejected_out,       // [1]
    int32_t* __restrict__ win_nodes_out,          // [MAX_TREE_M]
    int32_t* __restrict__ need_compact_out,       // [1] (0 if winning path is 0,1,...,L-1!)
    int M,
    int max_cols
) {
    if (threadIdx.x != 0) return;

    for (int i = 0; i < max_cols; ++i) sampled_out[i] = -1;
    for (int i = 0; i < MAX_TREE_M; ++i) win_nodes_out[i] = 0;

    int max_c = M - 1;
    if (step_live_k_ptr != nullptr) {
        int lk = step_live_k_ptr[0];
        if (lk < max_c) max_c = (lk > 0) ? lk : 0;
    }

    int cur = 0;
    int L = 0;
    int need_compact = 0;
    while (L < M && L < max_cols) {
        win_nodes_out[L] = cur;
        if (cur != L) need_compact = 1;
        int64_t pred = sampled_per_node[cur];
        sampled_out[L] = pred;
        L++;

        // Match pred against distinct live children of cur (c <= max_c < M)
        int next_node = -1;
        for (int f = 0; f < MAX_FANOUT; ++f) {
            int c = tree_children[cur * MAX_FANOUT + f];
            if (c > 0 && c <= max_c && draft_input_ids[c] == pred) {
                next_node = c;
                break;
            }
        }
        if (next_node < 0) break;
        cur = next_node;
    }
    num_sampled_out[0] = L;
    num_rejected_out[0] = M - L;
    need_compact_out[0] = need_compact;
}

// ============================================================================
// 3A. Overlap-Safe Interleaved KV Compaction (SWA 528B & Compressed 288B)
// Grid: (num_layers,), Block: (256,)
// Copies cache[src_slots[j]] -> cache[dst_slots[j]] for j = 0 .. n_copy - 1.
// Uses shared memory staging so overlapping src/dst NEVER clobber!
// ============================================================================
__global__ void tree_compact_interleaved_kv_kernel(
    const uint64_t* __restrict__ cache_ptrs, // [num_layers] device pointers to uint8 cache
    const int64_t* __restrict__ block_strides, // [num_layers] bytes per block
    const int32_t* __restrict__ states_per_blk,// [num_layers] slots per block
    const int64_t* __restrict__ src_slots,   // [MAX_TREE_M]
    const int64_t* __restrict__ dst_slots,   // [MAX_TREE_M]
    const int32_t* __restrict__ n_copy_ptr,  // [1]
    const int32_t* __restrict__ need_ptr,    // [1] (0 -> instant early exit!)
    int record_bytes                         // 528 (SWA) or 288 (NVFP4 compressed)
) {
    if (need_ptr != nullptr && need_ptr[0] == 0) return;
    const int n_copy = n_copy_ptr[0];
    if (n_copy <= 0) return;

    extern __shared__ uint8_t s_stage[]; // n_copy * record_bytes <= 10 * 528 = 5280 B
    const int ly = blockIdx.x;
    const int tid = threadIdx.x;
    uint8_t* base = reinterpret_cast<uint8_t*>(cache_ptrs[ly]);
    const int64_t bstride = block_strides[ly];
    const int32_t spb = states_per_blk[ly];

    // Phase 1: load all n_copy records into shared memory (uint32 vectorized; 528 & 288 are multiples of 16!)
    const int rec_u32 = record_bytes >> 2;
    const int tot_u32 = n_copy * rec_u32;
    uint32_t* s_u32 = reinterpret_cast<uint32_t*>(s_stage);
    for (int idx = tid; idx < tot_u32; idx += blockDim.x) {
        int j = idx / rec_u32;
        int w = idx - j * rec_u32;
        int64_t s = src_slots[j];
        if (s >= 0) {
            uint8_t* ptr = base + (s / spb) * bstride + (s % spb) * record_bytes;
            s_u32[idx] = reinterpret_cast<const uint32_t*>(ptr)[w];
        }
    }
    __syncthreads();

    // Phase 2: store all n_copy records to dst_slots
    for (int idx = tid; idx < tot_u32; idx += blockDim.x) {
        int j = idx / rec_u32;
        int w = idx - j * rec_u32;
        int64_t d = dst_slots[j];
        int64_t s = src_slots[j];
        if (d >= 0 && s >= 0) {
            uint8_t* ptr = base + (d / spb) * bstride + (d % spb) * record_bytes;
            reinterpret_cast<uint32_t*>(ptr)[w] = s_u32[idx];
        }
    }
}

// ============================================================================
// 3B. Overlap-Safe Split-Page Indexer K Cache Compaction (64B values + 4B scales)
// Grid: (num_layers,), Block: (128,)
// ============================================================================
__global__ void tree_compact_indexer_k_kernel(
    const uint64_t* __restrict__ cache_ptrs,
    const int64_t* __restrict__ block_strides,
    const int32_t* __restrict__ states_per_blk,
    const int64_t* __restrict__ src_slots,
    const int64_t* __restrict__ dst_slots,
    const int32_t* __restrict__ n_copy_ptr,
    const int32_t* __restrict__ need_ptr
) {
    if (need_ptr != nullptr && need_ptr[0] == 0) return;
    const int n_copy = n_copy_ptr[0];
    if (n_copy <= 0) return;

    __shared__ uint32_t s_vals[MAX_TREE_M * 16]; // 16 * 64B = 1024B
    __shared__ uint32_t s_sc[MAX_TREE_M];        // 16 * 4B  = 64B

    const int ly = blockIdx.x;
    const int tid = threadIdx.x;
    uint8_t* base = reinterpret_cast<uint8_t*>(cache_ptrs[ly]);
    const int64_t bstride = block_strides[ly];
    const int32_t spb = states_per_blk[ly];

    // Load values (16 uint32 per slot) + scales (1 uint32 per slot)
    for (int idx = tid; idx < n_copy * 16; idx += blockDim.x) {
        int j = idx >> 4;
        int w = idx & 15;
        int64_t s = src_slots[j];
        if (s >= 0) {
            uint8_t* page = base + (s / spb) * bstride;
            int row = (int)(s % spb);
            s_vals[idx] = reinterpret_cast<const uint32_t*>(page + row * 64)[w];
            if (w == 0) {
                s_sc[j] = *reinterpret_cast<const uint32_t*>(page + (int64_t)spb * 64 + row * 4);
            }
        }
    }
    __syncthreads();

    for (int idx = tid; idx < n_copy * 16; idx += blockDim.x) {
        int j = idx >> 4;
        int w = idx & 15;
        int64_t d = dst_slots[j];
        int64_t s = src_slots[j];
        if (d >= 0 && s >= 0) {
            uint8_t* page = base + (d / spb) * bstride;
            int row = (int)(d % spb);
            reinterpret_cast<uint32_t*>(page + row * 64)[w] = s_vals[idx];
            if (w == 0) {
                *reinterpret_cast<uint32_t*>(page + (int64_t)spb * 64 + row * 4) = s_sc[j];
            }
        }
    }
}

// ============================================================================
// 3C. Build Compact Slot Pairs (SWA, CR1, CR2) + Compact Hidden States & CR2 Ring
// ============================================================================
__global__ void tree_build_compact_slots_kernel(
    const int32_t* __restrict__ win_nodes,      // [MAX_TREE_M]
    const int32_t* __restrict__ num_sampled_ptr,// [1] L
    const int64_t* __restrict__ swa_scratch,    // [M] physical SWA scratch slots
    const int32_t* __restrict__ cr2_block_tbl,  // [max_blocks] request's CR2 block table
    int32_t cr2_spb,                            // states per block for CR2 (e.g. 64)
    int32_t cr2_scratch_blk,                    // fallback scratch block id (e.g. 0)
    int32_t cr2_alloc_blks,                     // number of valid blocks in cr2_block_tbl
    const int32_t* __restrict__ prefix_len_ptr, // [1] prefix_len before verify
    int64_t* __restrict__ swa_src_out,          // [MAX_TREE_M]
    int64_t* __restrict__ swa_dst_out,          // [MAX_TREE_M]
    int64_t* __restrict__ cr2_src_out,          // [MAX_TREE_M]
    int64_t* __restrict__ cr2_dst_out,          // [MAX_TREE_M]
    int32_t* __restrict__ cr2_ncopy_out,        // [1]
    int32_t* __restrict__ cr2_need_out          // [1]
) {
    if (threadIdx.x != 0) return;
    const int L = num_sampled_ptr[0];
    const int plen = prefix_len_ptr[0];
    const int cplen = plen >> 1;

    // SWA & CR1: src[j] = swa_scratch[win_nodes[j]], dst[j] = swa_scratch[j]
    for (int j = 0; j < L; ++j) {
        swa_src_out[j] = swa_scratch[win_nodes[j]];
        swa_dst_out[j] = swa_scratch[j];
    }

    // CR2: for every winning node j with odd logical pos (plen + j) % 2 == 1:
    //   source compressed logical idx was cplen + win_nodes[j]
    //   dest   compressed logical idx is  (plen + j) // 2
    int nc2 = 0;
    int need2 = 0;
    for (int j = 0; j < L; ++j) {
        int pos = plen + j;
        if (((pos + 1) & 1) == 0) {
            int w = win_nodes[j];
            int src_ci = cplen + w;
            int dst_ci = pos >> 1;
            int sb_idx = src_ci / cr2_spb;
            int db_idx = dst_ci / cr2_spb;
            int sb = (sb_idx < cr2_alloc_blks) ? cr2_block_tbl[sb_idx] : cr2_scratch_blk;
            int db = cr2_block_tbl[db_idx];
            int64_t ss = (int64_t)sb * cr2_spb + (src_ci % cr2_spb);
            int64_t ds = (int64_t)db * cr2_spb + (dst_ci % cr2_spb);
            cr2_src_out[nc2] = ss;
            cr2_dst_out[nc2] = ds;
            if (ss != ds) need2 = 1;
            nc2++;
        }
    }
    cr2_ncopy_out[0] = nc2;
    cr2_need_out[0] = need2;
}

// Compact CR2 ring state_cache tail rows from cr2_raw_staging[cr2_i, win_nodes[j]] -> state_cache[ring_slot]
__global__ void tree_commit_cr2_ring_kernel(
    const float* __restrict__ raw_staging,   // [num_cr2, MAX_TREE_M, 1024]
    const uint64_t* __restrict__ ring_ptrs,  // [num_cr2] float* to state_cache
    const int64_t* __restrict__ ring_bstrides,// [num_cr2] floats per block
    const int32_t* __restrict__ ring_blks,   // [num_cr2] physical ring block id for req 0
    int32_t state_block_size,                // capacity per ring block (e.g. 2 or 64)
    const int32_t* __restrict__ win_nodes,
    const int32_t* __restrict__ num_sampled_ptr,
    const int32_t* __restrict__ prefix_len_ptr
) {
    const int ci = blockIdx.x;
    const int tid = threadIdx.x;
    const int L = num_sampled_ptr[0];
    const int plen = prefix_len_ptr[0];
    if (L <= 0) return;

    float* ring_base = reinterpret_cast<float*>(ring_ptrs[ci]) + (int64_t)ring_blks[ci] * ring_bstrides[ci];
    int n_write = (L < state_block_size) ? L : state_block_size;
    for (int k = 0; k < n_write; ++k) {
        int j = L - n_write + k;
        int w = win_nodes[j];
        int slot = (plen + j) % state_block_size;
        const float* src = raw_staging + ((int64_t)ci * MAX_TREE_M + w) * 1024;
        float* dst = ring_base + (int64_t)slot * 1024;
        for (int d = tid; d < 1024; d += blockDim.x) {
            dst[d] = src[d];
        }
    }
}

// Overlap-safe in-place row gather on BF16 hidden_states / aux_hidden_states:
// rows[0..L-1] = rows[win_nodes[0..L-1]] (grid = (num_tensors,), block = (256,))
__global__ void tree_compact_bf16_rows_kernel(
    const uint64_t* __restrict__ tensor_ptrs, // [num_tensors]
    const int64_t* __restrict__ row_strides,  // [num_tensors] in elements (bf16)
    const int32_t* __restrict__ win_nodes,
    const int32_t* __restrict__ num_sampled_ptr,
    const int32_t* __restrict__ need_ptr,
    int hidden_dim                            // 5120
) {
    if (need_ptr != nullptr && need_ptr[0] == 0) return;
    const int L = num_sampled_ptr[0];
    if (L <= 1) return;

    const int ti = blockIdx.x;
    const int tid = threadIdx.x;
    uint32_t* base = reinterpret_cast<uint32_t*>(tensor_ptrs[ti]);
    const int64_t rstride = row_strides[ti] >> 1; // in uint32 (2 bf16)
    const int dim_u32 = hidden_dim >> 1;          // 2560

    // Stage in chunks of 256 uint32 (1 KB per row * 10 rows = 10 KB smem!)
    __shared__ uint32_t s_chunk[MAX_TREE_M][256];
    for (int c0 = 0; c0 < dim_u32; c0 += 256) {
        const int col = c0 + tid;
        if (col < dim_u32) {
            for (int j = 0; j < L; ++j) {
                int w = win_nodes[j];
                s_chunk[j][tid] = base[(int64_t)w * rstride + col];
            }
        }
        __syncthreads();
        if (col < dim_u32) {
            for (int j = 0; j < L; ++j) {
                base[(int64_t)j * rstride + col] = s_chunk[j][tid];
            }
        }
        __syncthreads();
    }
}

// ============================================================================
// C ABI EXPORTS (loaded via ctypes in dsv41_tree_runtime.py)
// ============================================================================
// ============================================================================
// 4. Zero-Sync Tree Position Save/Apply + CR2 Tree Slot/BlockTable Builder
// ============================================================================
__global__ void tree_apply_positions_kernel(
    int64_t* __restrict__ positions,         // [M] in/out
    const int32_t* __restrict__ tree_depth,  // [MAX_TREE_M]
    int64_t* __restrict__ saved_pos_out,     // [MAX_TREE_M]
    int32_t* __restrict__ prefix_len_out,    // [1]
    int M
) {
    if (threadIdx.x != 0) return;
    int64_t plen = positions[0];
    prefix_len_out[0] = (int32_t)plen;
    for (int u = 0; u < M; ++u) {
        saved_pos_out[u] = positions[u];
        positions[u] = plen + (int64_t)tree_depth[u];
    }
}

__global__ void tree_restore_positions_kernel(
    int64_t* __restrict__ positions,         // [M] out
    const int64_t* __restrict__ saved_pos,   // [MAX_TREE_M]
    int M
) {
    if (threadIdx.x != 0) return;
    for (int u = 0; u < M; ++u) {
        positions[u] = saved_pos[u];
    }
}

// Compute CR2 tree slot_mapping[0..M-1] and patch block_table overflow col to null_block=0.
// Also optionally fills decode_seq_lens[0..M-1] = cplen + M (for indexer).
__global__ void tree_build_cr2_meta_kernel(
    const int32_t* __restrict__ seq_lens,       // [>=1] seq_lens[0] == plen + M
    const int32_t* __restrict__ tree_depth,     // [MAX_TREE_M]
    const int32_t* __restrict__ tree_mode_flag, // [1] (0 => exact linear fast-path!)
    const int32_t* __restrict__ src_bt,         // [1, max_blocks] request's CR2 block_table
    int32_t* __restrict__ dst_bt,               // [bt_rows, dst_bt_stride] expanded or 1-row BT (optional)
    int64_t* __restrict__ slot_mapping_out,     // [M] out
    int32_t* __restrict__ decode_seq_lens_out,  // [M] out (optional, nullptr to skip)
    int M,
    int cr2_spb,                                // compressed states per block (e.g. 64)
    int token_block_size,                       // tokens per block (e.g. 128)
    int max_blocks,
    int bt_rows,
    int dst_bt_stride
) {
    if (threadIdx.x != 0) return;
    const int slen = seq_lens[0];
    const int plen = (slen > M) ? (slen - M) : 0;
    const int cplen = plen >> 1;
    // Number of blocks actually allocated by vLLM for slen tokens
    const int eff_slen = (slen > M) ? slen : M;
    const int alloc_blks = (eff_slen + token_block_size - 1) / token_block_size;

    if (tree_mode_flag != nullptr && tree_mode_flag[0] == 0) {
        // Exact stock linear CR2 slots & decode_seq_lens (0-branch fast-path!)
        for (int u = 0; u < M; ++u) {
            int pos = plen + u;
            if (((pos + 1) & 1) == 0) {
                int ci = pos >> 1;
                int bi = ci / cr2_spb;
                int blk = (bi >= 0 && bi < alloc_blks && bi < max_blocks) ? src_bt[bi] : 0;
                slot_mapping_out[u] = (int64_t)blk * (int64_t)cr2_spb + (int64_t)(ci % cr2_spb);
            } else {
                slot_mapping_out[u] = -1;
            }
            if (decode_seq_lens_out != nullptr) {
                decode_seq_lens_out[u] = (pos + 1) >> 1;
            }
        }
        return;
    }

    for (int u = 0; u < M; ++u) {
        int pos = plen + tree_depth[u];
        if (((pos + 1) & 1) == 0) {
            int ci = cplen + u;
            int bi = ci / cr2_spb;
            int blk = (bi >= 0 && bi < alloc_blks && bi < max_blocks) ? src_bt[bi] : 0;
            slot_mapping_out[u] = (int64_t)blk * (int64_t)cr2_spb + (int64_t)(ci % cr2_spb);
        } else {
            slot_mapping_out[u] = -1;
        }
        if (decode_seq_lens_out != nullptr) {
            decode_seq_lens_out[u] = cplen + M;
        }
    }

    // If scratch compressed index overflows alloc_blks, ensure dst_bt[:, alloc_blks] = 0 (null_block)
    if (dst_bt != nullptr && alloc_blks < max_blocks) {
        int max_bi = (cplen + M - 1) / cr2_spb;
        for (int bi = alloc_blks; bi <= max_bi && bi < max_blocks; ++bi) {
            for (int r = 0; r < bt_rows; ++r) {
                dst_bt[r * dst_bt_stride + bi] = 0;
            }
        }
    }
}

// Per-group generic compact slot builder (handles arbitrary KV cache groups, zero sync!)
// Mode 0 (uncompressed SWA/CR1): src[j] = scratch_slots[win_nodes[j]], dst[j] = scratch_slots[j]
// Mode 1 (CR2 compressed): for each j with (plen + j) odd, src from cplen + win_nodes[j], dst to (plen + j) // 2
__global__ void tree_build_group_compact_slots_kernel(
    const int32_t* __restrict__ win_nodes,
    const int32_t* __restrict__ num_sampled_ptr,
    const int32_t* __restrict__ prefix_len_ptr,
    const int32_t* __restrict__ tree_mode_flag,
    const int64_t* __restrict__ scratch_slots,  // Mode 0 only
    const int32_t* __restrict__ cr2_block_tbl,  // Mode 1 only
    int32_t M,
    int32_t cr2_spb,
    int32_t token_block_size,
    int32_t max_blocks,
    int32_t is_cr2,
    int64_t* __restrict__ src_out,
    int64_t* __restrict__ dst_out,
    int32_t* __restrict__ ncopy_out,
    int32_t* __restrict__ need_out
) {
    if (threadIdx.x != 0) return;
    if (tree_mode_flag != nullptr && tree_mode_flag[0] == 0) {
        ncopy_out[0] = 0;
        need_out[0] = 0;
        return;
    }
    const int L = num_sampled_ptr[0];
    if (!is_cr2) {
        int need = 0;
        for (int j = 0; j < L; ++j) {
            int64_t s = scratch_slots[win_nodes[j]];
            int64_t d = scratch_slots[j];
            src_out[j] = s;
            dst_out[j] = d;
            if (s != d) need = 1;
        }
        ncopy_out[0] = L;
        need_out[0] = need;
    } else {
        const int plen = prefix_len_ptr[0];
        const int cplen = plen >> 1;
        const int alloc_blks = (plen + M + token_block_size - 1) / token_block_size;
        int nc = 0;
        int need = 0;
        for (int j = 0; j < L; ++j) {
            int pos = plen + j;
            if (((pos + 1) & 1) == 0) {
                int w = win_nodes[j];
                int src_ci = cplen + w;
                int dst_ci = pos >> 1;
                int sb_idx = src_ci / cr2_spb;
                int db_idx = dst_ci / cr2_spb;
                int sb = (sb_idx < alloc_blks && sb_idx < max_blocks) ? cr2_block_tbl[sb_idx] : 0;
                int db = cr2_block_tbl[db_idx];
                int64_t ss = (int64_t)sb * cr2_spb + (src_ci % cr2_spb);
                int64_t ds = (int64_t)db * cr2_spb + (dst_ci % cr2_spb);
                src_out[nc] = ss;
                dst_out[nc] = ds;
                if (ss != ds) need = 1;
                nc++;
            }
        }
        ncopy_out[0] = nc;
        need_out[0] = need;
    }
}

// Commit CR2 ring tail reading ring_blk directly from per-layer block_table_ptr[0] (zero host sync!)
__global__ void tree_commit_cr2_ring_bt_kernel(
    const float* __restrict__ raw_staging,   // [num_cr2, MAX_TREE_M, 1024]
    const uint64_t* __restrict__ ring_ptrs,  // [num_cr2] float*
    const int64_t* __restrict__ ring_bstrides,
    const uint64_t* __restrict__ ring_bt_ptrs, // [num_cr2] const int32_t* (block_table[0]), or unused if static_ring_blk>=0
    int32_t state_block_size,
    int32_t static_ring_blk,                 // >= 0 for VLLM_DSV41_STATIC_COMP_RING=1 (req_idx + 1), -1 for HMA
    const int32_t* __restrict__ tree_mode_flag,
    const int32_t* __restrict__ win_nodes,
    const int32_t* __restrict__ num_sampled_ptr,
    const int32_t* __restrict__ prefix_len_ptr
) {
    if (tree_mode_flag != nullptr && tree_mode_flag[0] == 0) return;
    const int ci = blockIdx.x;
    const int tid = threadIdx.x;
    const int L = num_sampled_ptr[0];
    const int plen = prefix_len_ptr[0];
    if (L <= 0) return;

    const int32_t ring_blk = (static_ring_blk >= 0)
        ? static_ring_blk
        : reinterpret_cast<const int32_t*>(ring_bt_ptrs[ci])[0];
    float* ring_base = reinterpret_cast<float*>(ring_ptrs[ci]) + (int64_t)ring_blk * ring_bstrides[ci];
    int n_write = (L < state_block_size) ? L : state_block_size;
    for (int k = 0; k < n_write; ++k) {
        int j = L - n_write + k;
        int w = win_nodes[j];
        int slot = (plen + j) % state_block_size;
        const float* src = raw_staging + ((int64_t)ci * MAX_TREE_M + w) * 1024;
        float* dst = ring_base + (int64_t)slot * 1024;
        for (int d = tid; d < 1024; d += blockDim.x) {
            dst[d] = src[d];
        }
    }
}

// Compute CR1 tree decode_seq_lens[0..M-1] = plen + M on GPU (zero host sync!)
__global__ void tree_set_cr1_indexer_lens_kernel(
    const int32_t* __restrict__ seq_lens,
    const int32_t* __restrict__ tree_mode_flag,
    int32_t* __restrict__ decode_seq_lens_out,
    int M
) {
    if (threadIdx.x != 0) return;
    int slen = seq_lens[0];
    if (tree_mode_flag != nullptr && tree_mode_flag[0] == 0) {
        int plen = (slen > M) ? (slen - M) : 0;
        for (int u = 0; u < M; ++u) {
            decode_seq_lens_out[u] = plen + u + 1;
        }
        return;
    }
    for (int u = 0; u < M; ++u) {
        decode_seq_lens_out[u] = slen;
    }
}


// Reconstruct win_nodes & need_compact on ALL TP ranks from broadcast sampled_token_ids
// (handles batch-sharded sampling where only 1 TP rank ran rejection_sampler!)
__global__ void tree_reconstruct_win_nodes_kernel(
    const int64_t* __restrict__ sampled_out,      // [1, max_cols]
    const int32_t* __restrict__ num_sampled_ptr,  // [1] L
    const int64_t* __restrict__ draft_input_ids,  // [M]
    const int32_t* __restrict__ tree_children,    // [MAX_TREE_M, MAX_FANOUT]
    int32_t* __restrict__ win_nodes_out,          // [MAX_TREE_M]
    int32_t* __restrict__ need_compact_out,       // [1]
    int M
) {
    if (threadIdx.x != 0) return;
    for (int i = 0; i < MAX_TREE_M; ++i) win_nodes_out[i] = 0;
    const int L = num_sampled_ptr[0];
    int cur = 0;
    int need = 0;
    for (int j = 0; j < L && j < M; ++j) {
        win_nodes_out[j] = cur;
        if (cur != j) need = 1;
        if (j + 1 < L) {
            int64_t tok = sampled_out[j];
            int nxt = -1;
            for (int f = 0; f < MAX_FANOUT; ++f) {
                int c = tree_children[cur * MAX_FANOUT + f];
                if (c > 0 && c < M && draft_input_ids[c] == tok) {
                    nxt = c;
                    break;
                }
            }
            if (nxt < 0) break;
            cur = nxt;
        }
    }
    need_compact_out[0] = need;
}


// FUSED_SYMM_BEAM_V1
// ============================================================================
// 1D. Fused Stage-2 + 3-Gen Lamport P2P symm_mem Exchange + Tree Beam Update
// Eliminates NCCL all_reduce (~85 us/step x 7..9 steps = ~0.75 ms/step)!
// Grid: (1,), Block: (256,)
// Mailbox layout per rank: [3][tp_size][16] uint32_t (64B/slot, 0..9=data, 10=ready)
// ============================================================================
__device__ __forceinline__ uint32_t ld_vol_u32(const uint32_t* ptr) {
    uint32_t v;
    asm volatile("ld.volatile.global.u32 %0, [%1];" : "=r"(v) : "l"(ptr));
    return v;
}
__device__ __forceinline__ void st_vol_u32(uint32_t* ptr, uint32_t v) {
    asm volatile("st.volatile.global.u32 [%0], %1;" :: "l"(ptr), "r"(v));
}

__global__ void tree_markov_stage2_symm_beam_kernel(
    const float* __restrict__ blk_out,    // [nblk, 10]
    int nblk,
    int tp_rank,
    int tp_size,
    const uint64_t* __restrict__ symm_peers, // [tp_size] or nullptr for tp_size==1
    int32_t* __restrict__ symm_gen,          // [1] generation counter (0,1,2)
    const int64_t* __restrict__ anchor_id,   // [1]
    int64_t* __restrict__ draft_tokens,      // [n_spec]
    int64_t* __restrict__ linear_trunk,      // [n_spec]
    int32_t* __restrict__ tree_parent,       // [MAX_TREE_M]
    int32_t* __restrict__ tree_depth,        // [MAX_TREE_M]
    int32_t* __restrict__ tree_ancestors,    // [MAX_TREE_M, MAX_TREE_M]
    int32_t* __restrict__ tree_children,     // [MAX_TREE_M, MAX_FANOUT]
    uint8_t* __restrict__ tree_anc_mask,     // [MAX_TREE_M, MAX_TREE_M]
    float* __restrict__ cand_score,
    int64_t* __restrict__ cand_tok,
    int32_t* __restrict__ cand_parent,
    int32_t* __restrict__ cand_depth,
    int8_t* __restrict__ cand_used,
    int8_t* __restrict__ cand_is_alt,
    int32_t* __restrict__ frontier_size,
    int64_t* __restrict__ cur_tok_ptr,
    int32_t* __restrict__ cur_depth_ptr,
    float* __restrict__ cur_score_ptr,
    int32_t* __restrict__ cur_node_ptr,
    int8_t* __restrict__ cur_alt_ptr,
    float* __restrict__ node_score_out,
    int32_t* __restrict__ live_by_k_out,
    const float* __restrict__ cost_by_k,
    float mask_save_ms,
    int32_t min_live,
    int m_idx,
    int n_spec,
    float alt_log_pen
) {
    const int tid = threadIdx.x;
    __shared__ float s_max[8];
    __shared__ float s_sum[8];
    __shared__ TopItem s_top[8][4];
    __shared__ float s_local[TP_SLOT_FLOATS];
    __shared__ float s_tp[8 * TP_SLOT_FLOATS];
    __shared__ int s_expanded_step;
    __shared__ int s_gen;

    if (tid == 0) {
        s_expanded_step = cur_depth_ptr[0];
        s_gen = (symm_gen != nullptr) ? symm_gen[0] : 0;
    }
    __syncthreads();

    const int expanded_step = s_expanded_step;
    if (expanded_step >= 0) {
        // A. Stage-2 reduction over blk_out[0..nblk-1]
        float lm = -1e30f;
        float ls = 0.0f;
        TopItem lt[4];
        #pragma unroll
        for (int k = 0; k < 4; ++k) lt[k] = {-1e30f, -1};

        for (int b = tid; b < nblk; b += 256) {
            const float* row = blk_out + b * TP_SLOT_FLOATS;
            float bm = row[0];
            float bs = row[1];
            if (bm > lm) {
                ls = ls * __expf(lm - bm) + bs;
                lm = bm;
            } else if (bm > -1e29f) {
                ls += bs * __expf(bm - lm);
            }
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                int id = (int)row[3 + 2 * k];
                if (id >= 0) top4_insert(lt, row[2 + 2 * k], id);
            }
        }

        const int lane = tid & 31;
        const int warp = tid >> 5;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float om = __shfl_down_sync(0xffffffff, lm, off);
            float os = __shfl_down_sync(0xffffffff, ls, off);
            if (om > lm) {
                ls = ls * __expf(lm - om) + os;
                lm = om;
            } else if (om > -1e29f) {
                ls += os * __expf(om - lm);
            }
            TopItem other[4];
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                other[k].val = __shfl_down_sync(0xffffffff, lt[k].val, off);
                other[k].id  = __shfl_down_sync(0xffffffff, lt[k].id, off);
            }
            top4_merge(lt, other);
        }
        if (lane == 0) {
            s_max[warp] = lm;
            s_sum[warp] = ls;
            #pragma unroll
            for (int k = 0; k < 4; ++k) s_top[warp][k] = lt[k];
        }
        __syncthreads();

        if (tid == 0) {
            float gm = s_max[0];
            float gs = s_sum[0];
            TopItem gt[4];
            #pragma unroll
            for (int k = 0; k < 4; ++k) gt[k] = s_top[0][k];
            for (int w = 1; w < 8; ++w) {
                float wm = s_max[w];
                float ws = s_sum[w];
                if (wm > gm) {
                    gs = gs * __expf(gm - wm) + ws;
                    gm = wm;
                } else if (wm > -1e29f) {
                    gs += ws * __expf(wm - gm);
                }
                top4_merge(gt, s_top[w]);
            }
            s_local[0] = gm;
            s_local[1] = gs;
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                s_local[2 + 2 * k] = gt[k].val;
                s_local[3 + 2 * k] = (float)gt[k].id;
            }
        }
        __syncthreads();

        // B. 3-Gen Lamport P2P exchange (or local copy for tp_size==1)
        if (symm_peers != nullptr && tp_size > 1) {
            const int gen = s_gen;
            const int total_w = tp_size * TP_SLOT_FLOATS;
            if (tid < total_w) {
                int dst = tid / TP_SLOT_FLOATS;
                int w = tid % TP_SLOT_FLOATS;
                if (dst == tp_rank) {
                    s_tp[tp_rank * TP_SLOT_FLOATS + w] = s_local[w];
                } else {
                    uint32_t* peer_mb = reinterpret_cast<uint32_t*>(symm_peers[dst]);
                    st_vol_u32(peer_mb + (gen * tp_size + tp_rank) * 16 + w, __float_as_uint(s_local[w]));
                    __threadfence_system();
                }
            }
            __syncthreads();
            if (tid < tp_size && tid != tp_rank) {
                uint32_t* peer_mb = reinterpret_cast<uint32_t*>(symm_peers[tid]);
                st_vol_u32(peer_mb + (gen * tp_size + tp_rank) * 16 + 10, 1u);
            }
            if (tid < tp_size && tid != tp_rank) {
                const uint32_t* my_mb = reinterpret_cast<const uint32_t*>(symm_peers[tp_rank]);
                const uint32_t* flag_ptr = my_mb + (gen * tp_size + tid) * 16 + 10;
                while (ld_vol_u32(flag_ptr) == 0u) {}
                __threadfence_system();
            }
            __syncthreads();
            if (tid < total_w) {
                int src = tid / TP_SLOT_FLOATS;
                int w = tid % TP_SLOT_FLOATS;
                if (src != tp_rank) {
                    const uint32_t* my_mb = reinterpret_cast<const uint32_t*>(symm_peers[tp_rank]);
                    uint32_t bits = ld_vol_u32(my_mb + (gen * tp_size + src) * 16 + w);
                    s_tp[src * TP_SLOT_FLOATS + w] = __uint_as_float(bits);
                }
            }
            __syncthreads();
            if (tid < tp_size && tid != tp_rank) {
                uint32_t* my_mb = reinterpret_cast<uint32_t*>(symm_peers[tp_rank]);
                st_vol_u32(my_mb + (gen * tp_size + tid) * 16 + 10, 0u);
            }
            if (tid == 0) {
                symm_gen[0] = (gen + 1) % 3;
            }
            __syncthreads();
        } else {
            if (tid < TP_SLOT_FLOATS) {
                s_tp[tid] = s_local[tid];
            }
            __syncthreads();
        }
    }

    // C. Exact beam_step_update on thread 0
    if (tid != 0) return;

    if (m_idx == 1) {
        frontier_size[0] = 0;
        for (int i = 0; i < MAX_TREE_M; ++i) {
            tree_parent[i] = -1;
            tree_depth[i] = 0;
            for (int j = 0; j < MAX_TREE_M; ++j) {
                tree_ancestors[i * MAX_TREE_M + j] = -1;
                tree_anc_mask[i * MAX_TREE_M + j] = 0;
            }
            for (int f = 0; f < MAX_FANOUT; ++f) {
                tree_children[i * MAX_FANOUT + f] = -1;
            }
        }
        tree_ancestors[0] = 0;
        tree_anc_mask[0] = 1;
        if (node_score_out != nullptr) {
            node_score_out[0] = 0.0f;
            for (int i = 1; i < MAX_TREE_M; ++i) node_score_out[i] = -30.0f;
        }
        for (int s = 0; s < n_spec; ++s) linear_trunk[s] = anchor_id[0];
        cur_node_ptr[0] = 0;
        cur_score_ptr[0] = 0.0f;
        cur_alt_ptr[0] = 0;
    }

    if (expanded_step >= 0) {
        float gm = -1e30f;
        for (int r = 0; r < tp_size; ++r) {
            float rm = s_tp[r * TP_SLOT_FLOATS + 0];
            if (rm > gm) gm = rm;
        }
        float gz = 0.0f;
        for (int r = 0; r < tp_size; ++r) {
            float rm = s_tp[r * TP_SLOT_FLOATS + 0];
            float rs = s_tp[r * TP_SLOT_FLOATS + 1];
            if (rm > -1e29f) gz += rs * expf(rm - gm);
        }
        float lse = gm + logf(fmaxf(gz, 1e-30f));

        TopItem gtop[4];
        for (int k = 0; k < 4; ++k) gtop[k] = {-1e30f, -1};
        for (int r = 0; r < tp_size; ++r) {
            const float* slot = s_tp + r * TP_SLOT_FLOATS;
            for (int k = 0; k < 4; ++k) {
                int id = (int)slot[3 + 2 * k];
                if (id >= 0) top4_insert(gtop, slot[2 + 2 * k], id);
            }
        }

        const int p_node = cur_node_ptr[0];
        const float p_sc = cur_score_ptr[0];
        const int8_t p_alt = cur_alt_ptr[0];
        const int c_depth = expanded_step + 1;
        const float pen = p_alt ? alt_log_pen : 0.0f;
        int fsz = frontier_size[0];
        for (int k = 0; k < MAX_FANOUT; ++k) {
            if (gtop[k].id < 0 || fsz >= MAX_CANDS) break;
            float lp = gtop[k].val - lse;
            cand_score[fsz]  = p_sc + lp - pen;
            cand_tok[fsz]    = (int64_t)gtop[k].id;
            cand_parent[fsz] = p_node;
            cand_depth[fsz]  = c_depth;
            cand_used[fsz]   = 0;
            cand_is_alt[fsz] = (p_alt || (k > 0)) ? 1 : 0;
            fsz++;
        }
        frontier_size[0] = fsz;
    }

    int best_c = -1;
    float best_sc = -1e30f;
    int64_t best_id = 0x7fffffff;
    const int fsz = frontier_size[0];
    for (int c = 0; c < fsz; ++c) {
        if (cand_used[c]) continue;
        float sc = cand_score[c];
        int64_t id = cand_tok[c];
        if (best_c < 0 || sc > best_sc || (sc == best_sc && id < best_id)) {
            best_c = c;
            best_sc = sc;
            best_id = id;
        }
    }

    if (best_c < 0) {
        draft_tokens[m_idx - 1] = anchor_id[0];
        tree_parent[m_idx] = 0;
        tree_depth[m_idx] = 1;
        cur_depth_ptr[0] = -1;
        if (m_idx == n_spec) {
            tree_compute_live_by_k(node_score_out, cost_by_k, mask_save_ms, min_live, n_spec, live_by_k_out);
        }
        return;
    }

    cand_used[best_c] = 1;
    int64_t u_tok = cand_tok[best_c];
    if (u_tok < 0 || u_tok >= 131072) u_tok = 0;
    const int u_par     = cand_parent[best_c];
    const int u_dep     = cand_depth[best_c];
    const int8_t u_alt  = cand_is_alt[best_c];

    draft_tokens[m_idx - 1] = u_tok;
    tree_parent[m_idx] = u_par;
    tree_depth[m_idx]  = u_dep;

    for (int k = 0; k < u_dep; ++k) {
        tree_ancestors[m_idx * MAX_TREE_M + k] = tree_ancestors[u_par * MAX_TREE_M + k];
    }
    tree_ancestors[m_idx * MAX_TREE_M + u_dep] = m_idx;
    for (int v = 0; v < MAX_TREE_M; ++v) {
        tree_anc_mask[m_idx * MAX_TREE_M + v] = tree_anc_mask[u_par * MAX_TREE_M + v];
    }
    tree_anc_mask[m_idx * MAX_TREE_M + m_idx] = 1;

    for (int f = 0; f < MAX_FANOUT; ++f) {
        if (tree_children[u_par * MAX_FANOUT + f] < 0) {
            tree_children[u_par * MAX_FANOUT + f] = m_idx;
            break;
        }
    }

    if (!u_alt && u_dep >= 1 && u_dep <= n_spec) {
        linear_trunk[u_dep - 1] = u_tok;
    }

    if (node_score_out != nullptr && m_idx < MAX_TREE_M) {
        node_score_out[m_idx] = best_sc;
    }
    cur_node_ptr[0]  = m_idx;
    cur_tok_ptr[0]   = u_tok;
    cur_score_ptr[0] = best_sc;
    cur_alt_ptr[0]   = u_alt;
    cur_depth_ptr[0] = (u_dep < n_spec) ? u_dep : -1;
    if (m_idx == n_spec) {
        tree_compute_live_by_k(node_score_out, cost_by_k, mask_save_ms, min_live, n_spec, live_by_k_out);
    }
}


// ============================================================================
// 5. Fast Parallel CUDA Indexer Tail-Mask & Top-K Filter Kernels
//    Replaces Triton serial candidate loop (-0.78 ms/step) & serial filter (-0.13 ms/step)!
// ============================================================================
__global__ void tree_apply_paged_tail_mask_kernel(
    float* __restrict__ logits,
    int64_t logits_stride0,
    int64_t logits_stride1,
    int64_t logits_cols,
    const int32_t* __restrict__ prefix_len_ptr,
    const uint8_t* __restrict__ tree_anc_mask,
    const int32_t* __restrict__ tree_depth,
    const int32_t* __restrict__ tree_mode_ptr,
    int row_offset,
    int M,
    int compress_ratio
) {
    if (tree_mode_ptr != nullptr && tree_mode_ptr[0] == 0) return;
    const int v = threadIdx.x;
    if (v >= M) return;
    const int r = blockIdx.x;
    const int u = row_offset + r;
    const int plen = prefix_len_ptr[0];
    const int cplen = (compress_ratio == 2) ? (plen >> 1) : plen;
    bool ok = (tree_anc_mask[u * MAX_TREE_M + v] != 0);
    if (compress_ratio == 2) {
        int dep = tree_depth[v];
        ok = ok && (((plen + dep + 1) & 1) == 0);
    }
    if (!ok) {
        int64_t col = (int64_t)(cplen + v);
        if (col < logits_cols) {
            logits[(int64_t)r * logits_stride0 + col * logits_stride1] = -INFINITY;
        }
    }
}

__global__ void tree_apply_candidate_tail_mask_kernel(
    float* __restrict__ logits,
    int64_t logits_stride0,
    int64_t logits_stride1,
    int64_t logits_cols,
    const int32_t* __restrict__ cand_blocks,
    int64_t cand_stride0,
    int num_cand_blocks,
    const int32_t* __restrict__ prefix_len_ptr,
    const uint8_t* __restrict__ tree_anc_mask,
    const int32_t* __restrict__ tree_mode_ptr,
    int row_offset,
    int M,
    int cand_blk_sz
) {
    if (tree_mode_ptr != nullptr && tree_mode_ptr[0] == 0) return;
    const int r = blockIdx.x;
    const int u = row_offset + r;
    const int tid = threadIdx.x;
    const int plen = prefix_len_ptr[0];
    const int min_blk = plen / cand_blk_sz;
    const int max_blk = (plen + M - 1) / cand_blk_sz;
    const int32_t* c_row = cand_blocks + (int64_t)r * cand_stride0;
    float* l_row = logits + (int64_t)r * logits_stride0;

    for (int bi = tid; bi < num_cand_blocks; bi += blockDim.x) {
        int blk = c_row[bi];
        if (blk >= min_blk && blk <= max_blk) {
            int base_pos = blk * cand_blk_sz;
            int64_t base_col = (int64_t)bi * cand_blk_sz;
            for (int off = 0; off < cand_blk_sz; ++off) {
                int kp = base_pos + off;
                if (kp >= plen && kp < plen + M) {
                    int v = kp - plen;
                    if (tree_anc_mask[u * MAX_TREE_M + v] == 0) {
                        int64_t col = base_col + off;
                        if (col < logits_cols) {
                            l_row[col * logits_stride1] = -INFINITY;
                        }
                    }
                }
            }
        }
    }
}

__global__ void tree_filter_topk_tail_kernel(
    int32_t* __restrict__ topk_ptr,
    int64_t topk_stride0,
    const int32_t* __restrict__ prefix_len_ptr,
    const uint8_t* __restrict__ tree_anc_mask,
    const int32_t* __restrict__ tree_depth,
    const int32_t* __restrict__ tree_mode_ptr,
    int row_offset,
    int M,
    int topk_k,
    int compress_ratio
) {
    if (tree_mode_ptr != nullptr && tree_mode_ptr[0] == 0) return;
    const int r = blockIdx.x;
    const int u = row_offset + r;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int plen = prefix_len_ptr[0];
    const int cplen = (compress_ratio == 2) ? (plen >> 1) : plen;

    __shared__ int32_t s_vals[1024];
    __shared__ int s_any_bad;
    __shared__ int s_warp_cnt[8];
    __shared__ int s_warp_off[8];
    __shared__ int s_total;
    if (tid == 0) {
        s_any_bad = 0;
        s_total = 0;
    }
    __syncthreads();

    int32_t* row = topk_ptr + (int64_t)r * topk_stride0;
    int lim = (topk_k <= 1024) ? topk_k : 1024;
    for (int i = tid; i < lim; i += blockDim.x) {
        int32_t val = row[i];
        if (val >= cplen && val < cplen + M) {
            int v = val - cplen;
            bool ok = (tree_anc_mask[u * MAX_TREE_M + v] != 0);
            if (compress_ratio == 2) {
                int dep = tree_depth[v];
                ok = ok && (((plen + dep + 1) & 1) == 0);
            }
            if (!ok) {
                val = -1;
                atomicOr(&s_any_bad, 1);
            }
        }
        s_vals[i] = val;
    }
    __syncthreads();
    if (s_any_bad == 0) return;

    // Parallel warp-ballot compaction in 256-wide tiles (2 iterations for topk_k=512 -> <2 us!)
    for (int base = 0; base < lim; base += 256) {
        int idx = base + tid;
        int32_t val = (idx < lim) ? s_vals[idx] : -1;
        int keep = (idx < lim && val >= 0) ? 1 : 0;
        uint32_t mask = __ballot_sync(0xffffffff, keep);
        int lane_off = __popc(mask & ((1u << lane) - 1));
        if (lane == 0) s_warp_cnt[warp] = __popc(mask);
        __syncthreads();
        if (tid == 0) {
            int acc = s_total;
            for (int w = 0; w < 8; ++w) {
                s_warp_off[w] = acc;
                acc += s_warp_cnt[w];
            }
            s_total = acc;
        }
        __syncthreads();
        if (keep) {
            row[s_warp_off[warp] + lane_off] = val;
        }
        __syncthreads();
    }
    const int written = s_total;
    for (int i = written + tid; i < lim; i += blockDim.x) {
        row[i] = -1;
    }
}


// ============================================================================
// 6. Single-Call Fused Begin-Step, Post-Verify Compaction, and Markov Sample Loop
//    Eliminates ~40 Python->ctypes crossings/step (-0.35..0.45 ms/step)!
// ============================================================================
__global__ void tree_commit_proposed_kernel(
    const int32_t* __restrict__ src_parent,
    const int32_t* __restrict__ src_depth,
    const int32_t* __restrict__ src_ancestors,
    const int32_t* __restrict__ src_children,
    const uint8_t* __restrict__ src_anc_mask,
    const int32_t* __restrict__ src_live_by_k,
    const int64_t* __restrict__ src_linear_trunk,
    int32_t* __restrict__ dst_parent,
    int32_t* __restrict__ dst_depth,
    int32_t* __restrict__ dst_ancestors,
    int32_t* __restrict__ dst_children,
    uint8_t* __restrict__ dst_anc_mask,
    int32_t* __restrict__ dst_live_by_k,
    int64_t* __restrict__ dst_linear_trunk,
    int k_trunk
) {
    const int tid = threadIdx.x;
    if (tid < MAX_TREE_M) {
        dst_parent[tid] = src_parent[tid];
        dst_depth[tid] = src_depth[tid];
        dst_live_by_k[tid] = src_live_by_k[tid];
    }
    if (tid < MAX_TREE_M * MAX_TREE_M) {
        dst_ancestors[tid] = src_ancestors[tid];
        dst_anc_mask[tid] = src_anc_mask[tid];
    }
    if (tid < MAX_TREE_M * MAX_FANOUT) {
        dst_children[tid] = src_children[tid];
    }
    if (tid < k_trunk) {
        dst_linear_trunk[tid] = src_linear_trunk[tid];
    }
}

__global__ void tree_begin_step_kernel(
    const int32_t* __restrict__ req_parent,      // [MAX_TREE_M]
    const int32_t* __restrict__ req_depth,       // [MAX_TREE_M]
    const int32_t* __restrict__ req_ancestors,   // [MAX_TREE_M * MAX_TREE_M]
    const int32_t* __restrict__ req_children,    // [MAX_TREE_M * MAX_FANOUT]
    const uint8_t* __restrict__ req_anc_mask,    // [MAX_TREE_M * MAX_TREE_M]
    const int32_t* __restrict__ req_live_by_k,   // [MAX_TREE_M] or nullptr
    int32_t* __restrict__ dst_parent,
    int32_t* __restrict__ dst_depth,
    int32_t* __restrict__ dst_ancestors,
    int32_t* __restrict__ dst_children,
    uint8_t* __restrict__ dst_anc_mask,
    int32_t* __restrict__ tree_mode_flag,
    int32_t* __restrict__ step_live_k_out,       // [1]
    uint8_t* __restrict__ is_padding_out,        // [>=M] bool/uint8 or nullptr
    int64_t* __restrict__ positions,             // [M] in/out
    int64_t* __restrict__ saved_pos_out,         // [MAX_TREE_M]
    int32_t* __restrict__ prefix_len_out,        // [1]
    int M,
    int use_conf_mask,
    int enable_linear_fastpath
) {
    const int tid = threadIdx.x;
    if (tid < MAX_TREE_M) {
        dst_parent[tid] = req_parent[tid];
        dst_depth[tid] = req_depth[tid];
    }
    if (tid < MAX_TREE_M * MAX_TREE_M) {
        dst_ancestors[tid] = req_ancestors[tid];
        dst_anc_mask[tid] = req_anc_mask[tid];
    }
    if (tid < MAX_TREE_M * MAX_FANOUT) {
        dst_children[tid] = req_children[tid];
    }
    if (tid == 0) {
        int has_branch = 0;
        if (enable_linear_fastpath) {
            for (int u = 1; u < M; ++u) {
                if (req_parent[u] != u - 1) {
                    has_branch = 1;
                    break;
                }
            }
        } else {
            has_branch = 1;
        }
        tree_mode_flag[0] = has_branch;

        int lk = M - 1;
        if (use_conf_mask && req_live_by_k != nullptr && (M - 1) < MAX_TREE_M) {
            int cand_lk = req_live_by_k[M - 1];
            if (cand_lk >= 1 && cand_lk < lk) lk = cand_lk;
        }
        if (step_live_k_out != nullptr) step_live_k_out[0] = lk;
        if (is_padding_out != nullptr) {
            for (int u = 0; u < M; ++u) {
                is_padding_out[u] = (u > lk) ? 1 : 0;
            }
        }

        int64_t plen = positions[0];
        prefix_len_out[0] = (int32_t)plen;
        for (int u = 0; u < M; ++u) {
            saved_pos_out[u] = positions[u];
            if (has_branch) {
                positions[u] = plen + (int64_t)req_depth[u];
            }
        }
    }
}

__global__ void tree_reconstruct_win_nodes_any_kernel(
    const int64_t* __restrict__ sampled_out,
    const int32_t* __restrict__ num_sampled_ptr,
    const void* __restrict__ draft_input_ids,
    int is_i32,
    const int32_t* __restrict__ tree_children,
    const int32_t* __restrict__ tree_mode_flag,
    int32_t* __restrict__ win_nodes_out,
    int32_t* __restrict__ need_compact_out,
    int M
) {
    if (threadIdx.x != 0) return;
    if (tree_mode_flag != nullptr && tree_mode_flag[0] == 0) {
        need_compact_out[0] = 0;
        return;
    }
    for (int i = 0; i < MAX_TREE_M; ++i) win_nodes_out[i] = 0;
    const int L = num_sampled_ptr[0];
    const int32_t* d32 = reinterpret_cast<const int32_t*>(draft_input_ids);
    const int64_t* d64 = reinterpret_cast<const int64_t*>(draft_input_ids);
    int cur = 0;
    int need = 0;
    for (int j = 0; j < L && j < M; ++j) {
        win_nodes_out[j] = cur;
        if (cur != j) need = 1;
        if (j + 1 < L) {
            int64_t tok = sampled_out[j];
            int nxt = -1;
            for (int f = 0; f < MAX_FANOUT; ++f) {
                int c = tree_children[cur * MAX_FANOUT + f];
                if (c > 0 && c < M) {
                    int64_t cid = is_i32 ? (int64_t)d32[c] : d64[c];
                    if (cid == tok) {
                        nxt = c;
                        break;
                    }
                }
            }
            if (nxt < 0) break;
            cur = nxt;
        }
    }
    need_compact_out[0] = need;
}

// Compact ALL uncompressed interleaved KV layers (e.g. all 40 SWA or CR1 KV) in 1 grid launch!
// Reads per-layer group scratch slots directly from slot_mappings[gid, :].
__global__ void tree_compact_uncomp_interleaved_kernel(
    const uint64_t* __restrict__ cache_ptrs,
    const int64_t* __restrict__ block_strides,
    const int32_t* __restrict__ states_per_blk,
    const int32_t* __restrict__ layer_gids,
    const int64_t* __restrict__ slot_mappings,
    int64_t sm_stride0,
    const int32_t* __restrict__ win_nodes,
    const int32_t* __restrict__ num_sampled_ptr,
    const int32_t* __restrict__ need_ptr,
    int record_bytes
) {
    if (need_ptr[0] == 0) return;
    const int L = num_sampled_ptr[0];
    if (L <= 1) return;

    extern __shared__ uint8_t s_stage[];
    const int ly = blockIdx.x;
    const int tid = threadIdx.x;
    uint8_t* base = reinterpret_cast<uint8_t*>(cache_ptrs[ly]);
    const int64_t bstride = block_strides[ly];
    const int32_t spb = states_per_blk[ly];
    const int64_t* sm = slot_mappings + (int64_t)layer_gids[ly] * sm_stride0;

    const int rec_u32 = record_bytes >> 2;
    const int tot_u32 = L * rec_u32;
    uint32_t* s_u32 = reinterpret_cast<uint32_t*>(s_stage);
    for (int idx = tid; idx < tot_u32; idx += blockDim.x) {
        int j = idx / rec_u32;
        int w = idx - j * rec_u32;
        int64_t s = sm[win_nodes[j]];
        if (s >= 0) {
            uint8_t* ptr = base + (s / spb) * bstride + (s % spb) * record_bytes;
            s_u32[idx] = reinterpret_cast<const uint32_t*>(ptr)[w];
        }
    }
    __syncthreads();
    for (int idx = tid; idx < tot_u32; idx += blockDim.x) {
        int j = idx / rec_u32;
        int w = idx - j * rec_u32;
        int64_t d = sm[j];
        int64_t s = sm[win_nodes[j]];
        if (d >= 0 && s >= 0) {
            uint8_t* ptr = base + (d / spb) * bstride + (d % spb) * record_bytes;
            reinterpret_cast<uint32_t*>(ptr)[w] = s_u32[idx];
        }
    }
}

// Compact uncompressed split-page Indexer K layers (CR1 IDX) in 1 launch!
__global__ void tree_compact_uncomp_idx_kernel(
    const uint64_t* __restrict__ cache_ptrs,
    const int64_t* __restrict__ block_strides,
    const int32_t* __restrict__ states_per_blk,
    const int32_t* __restrict__ layer_gids,
    const int64_t* __restrict__ slot_mappings,
    int64_t sm_stride0,
    const int32_t* __restrict__ win_nodes,
    const int32_t* __restrict__ num_sampled_ptr,
    const int32_t* __restrict__ need_ptr
) {
    if (need_ptr[0] == 0) return;
    const int L = num_sampled_ptr[0];
    if (L <= 1) return;

    __shared__ uint32_t s_vals[MAX_TREE_M * 16];
    __shared__ uint32_t s_sc[MAX_TREE_M];
    const int ly = blockIdx.x;
    const int tid = threadIdx.x;
    uint8_t* base = reinterpret_cast<uint8_t*>(cache_ptrs[ly]);
    const int64_t bstride = block_strides[ly];
    const int32_t spb = states_per_blk[ly];
    const int64_t* sm = slot_mappings + (int64_t)layer_gids[ly] * sm_stride0;

    for (int idx = tid; idx < L * 16; idx += blockDim.x) {
        int j = idx >> 4;
        int w = idx & 15;
        int64_t s = sm[win_nodes[j]];
        if (s >= 0) {
            uint8_t* page = base + (s / spb) * bstride;
            int row = (int)(s % spb);
            s_vals[idx] = reinterpret_cast<const uint32_t*>(page + row * 64)[w];
            if (w == 0) s_sc[j] = *reinterpret_cast<const uint32_t*>(page + (int64_t)spb * 64 + row * 4);
        }
    }
    __syncthreads();
    for (int idx = tid; idx < L * 16; idx += blockDim.x) {
        int j = idx >> 4;
        int w = idx & 15;
        int64_t d = sm[j];
        int64_t s = sm[win_nodes[j]];
        if (d >= 0 && s >= 0) {
            uint8_t* page = base + (d / spb) * bstride;
            int row = (int)(d % spb);
            reinterpret_cast<uint32_t*>(page + row * 64)[w] = s_vals[idx];
            if (w == 0) *reinterpret_cast<uint32_t*>(page + (int64_t)spb * 64 + row * 4) = s_sc[j];
        }
    }
}

__global__ void tree_restore_and_clear_kernel(
    int64_t* __restrict__ positions,
    const int64_t* __restrict__ saved_pos,
    int32_t* __restrict__ tree_mode_flag,
    int32_t* __restrict__ tree_parent_buf,
    int M
) {
    if (tree_mode_flag[0] == 0) return;
    const int tid = threadIdx.x;
    if (tid < M) {
        positions[tid] = saved_pos[tid];
    }
    if (tid < MAX_TREE_M) {
        tree_parent_buf[tid] = tid - 1;
    }
    if (tid == 0) {
        tree_mode_flag[0] = 0;
    }
}

extern "C" {

void dsv41_tree_beam_init_cursor(
    const int64_t* anchor_id, int64_t* cur_tok_ptr, int32_t* cur_depth_ptr, void* stream
) {
    tree_beam_init_cursor_kernel<<<1, 1, 0, (cudaStream_t)stream>>>(anchor_id, cur_tok_ptr, cur_depth_ptr);
}

void dsv41_tree_markov_expand(
    const int64_t* cur_tok_ptr, const int32_t* cur_depth_ptr,
    const void* w1, const void* w2, const void* base,
    float* blk_out, float* tp_buf,
    int64_t stride_w1_v, int64_t stride_w2_n, int64_t stride_base_s,
    int num_valid, int shard_width, int vocab_start, int R,
    int nblk, int tp_rank, int tp_size, float inv_temp, int is_bf16, void* stream
) {
    cudaStream_t s = (cudaStream_t)stream;
    if (is_bf16) {
        tree_markov_shard_stage1_kernel<__nv_bfloat16><<<nblk, 256, 0, s>>>(
            cur_tok_ptr, cur_depth_ptr,
            (const __nv_bfloat16*)w1, (const __nv_bfloat16*)w2, (const __nv_bfloat16*)base,
            blk_out, stride_w1_v, stride_w2_n, stride_base_s,
            num_valid, shard_width, vocab_start, R, inv_temp
        );
    } else {
        tree_markov_shard_stage1_kernel<__half><<<nblk, 256, 0, s>>>(
            cur_tok_ptr, cur_depth_ptr,
            (const __half*)w1, (const __half*)w2, (const __half*)base,
            blk_out, stride_w1_v, stride_w2_n, stride_base_s,
            num_valid, shard_width, vocab_start, R, inv_temp
        );
    }
    tree_markov_shard_stage2_kernel<<<1, 256, 0, s>>>(blk_out, tp_buf, nblk, tp_rank, tp_size);
}

void dsv41_tree_beam_step_update(
    const float* tp_buf, const int64_t* anchor_id,
    int64_t* draft_tokens, int64_t* linear_trunk,
    int32_t* tree_parent, int32_t* tree_depth,
    int32_t* tree_ancestors, int32_t* tree_children, uint8_t* tree_anc_mask,
    float* cand_score, int64_t* cand_tok, int32_t* cand_parent, int32_t* cand_depth,
    int8_t* cand_used, int8_t* cand_is_alt, int32_t* frontier_size,
    int64_t* cur_tok_ptr, int32_t* cur_depth_ptr, float* cur_score_ptr,
    int32_t* cur_node_ptr, int8_t* cur_alt_ptr,
    float* node_score_out, int32_t* live_by_k_out, const float* cost_by_k,
    float mask_save_ms, int32_t min_live,
    int m_idx, int n_spec, int tp_size, float alt_log_pen, void* stream
) {
    tree_beam_step_update_kernel<<<1, 32, 0, (cudaStream_t)stream>>>(
        tp_buf, anchor_id, draft_tokens, linear_trunk,
        tree_parent, tree_depth, tree_ancestors, tree_children, tree_anc_mask,
        cand_score, cand_tok, cand_parent, cand_depth, cand_used, cand_is_alt, frontier_size,
        cur_tok_ptr, cur_depth_ptr, cur_score_ptr, cur_node_ptr, cur_alt_ptr,
        node_score_out, live_by_k_out, cost_by_k, mask_save_ms, min_live,
        m_idx, n_spec, tp_size, alt_log_pen
    );
}

void dsv41_tree_rejection_sample(
    const int64_t* sampled_per_node, const int64_t* draft_input_ids, const int32_t* tree_children,
    const int32_t* step_live_k_ptr,
    int64_t* sampled_out, int32_t* num_sampled_out, int32_t* num_rejected_out,
    int32_t* win_nodes_out, int32_t* need_compact_out,
    int M, int max_cols, void* stream
) {
    tree_rejection_sample_kernel<<<1, 32, 0, (cudaStream_t)stream>>>(
        sampled_per_node, draft_input_ids, tree_children, step_live_k_ptr,
        sampled_out, num_sampled_out, num_rejected_out,
        win_nodes_out, need_compact_out, M, max_cols
    );
}

void dsv41_tree_build_compact_slots(
    const int32_t* win_nodes, const int32_t* num_sampled_ptr,
    const int64_t* swa_scratch, const int32_t* cr2_block_tbl,
    int32_t cr2_spb, int32_t cr2_scratch_blk, int32_t cr2_alloc_blks,
    const int32_t* prefix_len_ptr,
    int64_t* swa_src_out, int64_t* swa_dst_out,
    int64_t* cr2_src_out, int64_t* cr2_dst_out,
    int32_t* cr2_ncopy_out, int32_t* cr2_need_out, void* stream
) {
    tree_build_compact_slots_kernel<<<1, 32, 0, (cudaStream_t)stream>>>(
        win_nodes, num_sampled_ptr, swa_scratch, cr2_block_tbl,
        cr2_spb, cr2_scratch_blk, cr2_alloc_blks, prefix_len_ptr,
        swa_src_out, swa_dst_out, cr2_src_out, cr2_dst_out, cr2_ncopy_out, cr2_need_out
    );
}

void dsv41_tree_compact_interleaved_kv(
    const uint64_t* cache_ptrs, const int64_t* block_strides, const int32_t* states_per_blk,
    const int64_t* src_slots, const int64_t* dst_slots,
    const int32_t* n_copy_ptr, const int32_t* need_ptr,
    int num_layers, int record_bytes, void* stream
) {
    if (num_layers <= 0) return;
    size_t smem = (size_t)MAX_TREE_M * (size_t)record_bytes;
    tree_compact_interleaved_kv_kernel<<<num_layers, 256, smem, (cudaStream_t)stream>>>(
        cache_ptrs, block_strides, states_per_blk, src_slots, dst_slots,
        n_copy_ptr, need_ptr, record_bytes
    );
}

void dsv41_tree_compact_indexer_k(
    const uint64_t* cache_ptrs, const int64_t* block_strides, const int32_t* states_per_blk,
    const int64_t* src_slots, const int64_t* dst_slots,
    const int32_t* n_copy_ptr, const int32_t* need_ptr,
    int num_layers, void* stream
) {
    if (num_layers <= 0) return;
    tree_compact_indexer_k_kernel<<<num_layers, 128, 0, (cudaStream_t)stream>>>(
        cache_ptrs, block_strides, states_per_blk, src_slots, dst_slots, n_copy_ptr, need_ptr
    );
}

void dsv41_tree_commit_cr2_ring(
    const float* raw_staging, const uint64_t* ring_ptrs, const int64_t* ring_bstrides,
    const int32_t* ring_blks, int32_t state_block_size,
    const int32_t* win_nodes, const int32_t* num_sampled_ptr, const int32_t* prefix_len_ptr,
    int num_cr2, void* stream
) {
    if (num_cr2 <= 0) return;
    tree_commit_cr2_ring_kernel<<<num_cr2, 256, 0, (cudaStream_t)stream>>>(
        raw_staging, ring_ptrs, ring_bstrides, ring_blks, state_block_size,
        win_nodes, num_sampled_ptr, prefix_len_ptr
    );
}

void dsv41_tree_compact_bf16_rows(
    const uint64_t* tensor_ptrs, const int64_t* row_strides,
    const int32_t* win_nodes, const int32_t* num_sampled_ptr, const int32_t* need_ptr,
    int num_tensors, int hidden_dim, void* stream
) {
    if (num_tensors <= 0) return;
    tree_compact_bf16_rows_kernel<<<num_tensors, 256, 0, (cudaStream_t)stream>>>(
        tensor_ptrs, row_strides, win_nodes, num_sampled_ptr, need_ptr, hidden_dim
    );
}


void dsv41_tree_apply_positions(
    int64_t* positions, const int32_t* tree_depth,
    int64_t* saved_pos_out, int32_t* prefix_len_out, int M, void* stream
) {
    tree_apply_positions_kernel<<<1, 32, 0, (cudaStream_t)stream>>>(
        positions, tree_depth, saved_pos_out, prefix_len_out, M
    );
}

void dsv41_tree_restore_positions(
    int64_t* positions, const int64_t* saved_pos, int M, void* stream
) {
    tree_restore_positions_kernel<<<1, 32, 0, (cudaStream_t)stream>>>(
        positions, saved_pos, M
    );
}

void dsv41_tree_build_cr2_meta(
    const int32_t* seq_lens, const int32_t* tree_depth, const int32_t* tree_mode_flag,
    const int32_t* src_bt, int32_t* dst_bt,
    int64_t* slot_mapping_out, int32_t* decode_seq_lens_out,
    int M, int cr2_spb, int token_block_size, int max_blocks,
    int bt_rows, int dst_bt_stride, void* stream
) {
    tree_build_cr2_meta_kernel<<<1, 32, 0, (cudaStream_t)stream>>>(
        seq_lens, tree_depth, tree_mode_flag, src_bt, dst_bt, slot_mapping_out, decode_seq_lens_out,
        M, cr2_spb, token_block_size, max_blocks, bt_rows, dst_bt_stride
    );
}

void dsv41_tree_build_group_compact_slots(
    const int32_t* win_nodes, const int32_t* num_sampled_ptr, const int32_t* prefix_len_ptr,
    const int32_t* tree_mode_flag,
    const int64_t* scratch_slots, const int32_t* cr2_block_tbl,
    int32_t M, int32_t cr2_spb, int32_t token_block_size, int32_t max_blocks, int32_t is_cr2,
    int64_t* src_out, int64_t* dst_out, int32_t* ncopy_out, int32_t* need_out, void* stream
) {
    tree_build_group_compact_slots_kernel<<<1, 32, 0, (cudaStream_t)stream>>>(
        win_nodes, num_sampled_ptr, prefix_len_ptr, tree_mode_flag, scratch_slots, cr2_block_tbl,
        M, cr2_spb, token_block_size, max_blocks, is_cr2, src_out, dst_out, ncopy_out, need_out
    );
}

void dsv41_tree_commit_cr2_ring_bt(
    const float* raw_staging, const uint64_t* ring_ptrs, const int64_t* ring_bstrides,
    const uint64_t* ring_bt_ptrs, int32_t state_block_size, int32_t static_ring_blk,
    const int32_t* tree_mode_flag,
    const int32_t* win_nodes, const int32_t* num_sampled_ptr, const int32_t* prefix_len_ptr,
    int num_cr2, void* stream
) {
    if (num_cr2 <= 0) return;
    tree_commit_cr2_ring_bt_kernel<<<num_cr2, 256, 0, (cudaStream_t)stream>>>(
        raw_staging, ring_ptrs, ring_bstrides, ring_bt_ptrs, state_block_size,
        static_ring_blk, tree_mode_flag,
        win_nodes, num_sampled_ptr, prefix_len_ptr
    );
}

void dsv41_tree_set_cr1_indexer_lens(
    const int32_t* seq_lens, const int32_t* tree_mode_flag, int32_t* decode_seq_lens_out, int M, void* stream
) {
    tree_set_cr1_indexer_lens_kernel<<<1, 32, 0, (cudaStream_t)stream>>>(
        seq_lens, tree_mode_flag, decode_seq_lens_out, M
    );
}


void dsv41_tree_reconstruct_win_nodes(
    const int64_t* sampled_out, const int32_t* num_sampled_ptr,
    const int64_t* draft_input_ids, const int32_t* tree_children,
    int32_t* win_nodes_out, int32_t* need_compact_out, int M, void* stream
) {
    tree_reconstruct_win_nodes_kernel<<<1, 32, 0, (cudaStream_t)stream>>>(
        sampled_out, num_sampled_ptr, draft_input_ids, tree_children,
        win_nodes_out, need_compact_out, M
    );
}


void dsv41_tree_markov_step_symm(
    const int64_t* cur_tok_ptr, const int32_t* cur_depth_ptr,
    const void* w1, const void* w2, const void* base,
    float* blk_out,
    int w1_stride, int w2_stride, int base_stride,
    int num_valid, int shard_width, int vocab_start, int R,
    int nblk, int tp_rank, int tp_size, float inv_temp, int is_bf16,
    const uint64_t* symm_peers, int32_t* symm_gen,
    const int64_t* anchor_id, int64_t* draft_tokens, int64_t* linear_trunk,
    int32_t* tree_parent, int32_t* tree_depth,
    int32_t* tree_ancestors, int32_t* tree_children, uint8_t* tree_anc_mask,
    float* cand_score, int64_t* cand_tok, int32_t* cand_parent, int32_t* cand_depth,
    int8_t* cand_used, int8_t* cand_is_alt, int32_t* frontier_size,
    int64_t* cur_tok_mut, int32_t* cur_depth_mut, float* cur_score_ptr,
    int32_t* cur_node_ptr, int8_t* cur_alt_ptr,
    int m_idx, int n_spec, float alt_log_pen, void* stream
) {
    cudaStream_t st = (cudaStream_t)stream;
    if (is_bf16) {
        tree_markov_shard_stage1_kernel<__nv_bfloat16><<<nblk, 256, 0, st>>>(
            cur_tok_ptr, cur_depth_ptr,
            (const __nv_bfloat16*)w1, (const __nv_bfloat16*)w2, (const __nv_bfloat16*)base,
            blk_out, w1_stride, w2_stride, base_stride,
            num_valid, shard_width, vocab_start, R, inv_temp
        );
    } else {
        tree_markov_shard_stage1_kernel<__half><<<nblk, 256, 0, st>>>(
            cur_tok_ptr, cur_depth_ptr,
            (const __half*)w1, (const __half*)w2, (const __half*)base,
            blk_out, w1_stride, w2_stride, base_stride,
            num_valid, shard_width, vocab_start, R, inv_temp
        );
    }
    tree_markov_stage2_symm_beam_kernel<<<1, 256, 0, st>>>(
        blk_out, nblk, tp_rank, tp_size, symm_peers, symm_gen,
        anchor_id, draft_tokens, linear_trunk,
        tree_parent, tree_depth, tree_ancestors, tree_children, tree_anc_mask,
        cand_score, cand_tok, cand_parent, cand_depth, cand_used, cand_is_alt,
        frontier_size, cur_tok_mut, cur_depth_mut, cur_score_ptr, cur_node_ptr, cur_alt_ptr,
        nullptr, nullptr, nullptr, 0.0f, 1,
        m_idx, n_spec, alt_log_pen
    );
}


void dsv41_tree_filter_topk_tail(
    int32_t* topk_ptr, int64_t topk_stride0,
    const int32_t* prefix_len_ptr, const uint8_t* tree_anc_mask, const int32_t* tree_depth,
    const int32_t* tree_mode_ptr,
    int rows, int row_offset, int M, int topk_k, int compress_ratio, void* stream
) {
    if (rows <= 0 || topk_k <= 0) return;
    tree_filter_topk_tail_kernel<<<rows, 256, 0, (cudaStream_t)stream>>>(
        topk_ptr, topk_stride0, prefix_len_ptr, tree_anc_mask, tree_depth, tree_mode_ptr,
        row_offset, M, topk_k, compress_ratio
    );
}

void dsv41_tree_apply_paged_tail_mask(
    float* logits, int64_t logits_stride0, int64_t logits_stride1, int64_t logits_cols,
    const int32_t* prefix_len_ptr, const uint8_t* tree_anc_mask, const int32_t* tree_depth,
    const int32_t* tree_mode_ptr,
    int rows, int row_offset, int M, int compress_ratio, void* stream
) {
    if (rows <= 0 || M <= 0) return;
    tree_apply_paged_tail_mask_kernel<<<rows, 32, 0, (cudaStream_t)stream>>>(
        logits, logits_stride0, logits_stride1, logits_cols,
        prefix_len_ptr, tree_anc_mask, tree_depth, tree_mode_ptr,
        row_offset, M, compress_ratio
    );
}

void dsv41_tree_apply_candidate_tail_mask(
    float* logits, int64_t logits_stride0, int64_t logits_stride1, int64_t logits_cols,
    const int32_t* cand_blocks, int64_t cand_stride0, int num_cand_blocks,
    const int32_t* prefix_len_ptr, const uint8_t* tree_anc_mask,
    const int32_t* tree_mode_ptr,
    int rows, int row_offset, int M, int cand_blk_sz, void* stream
) {
    if (rows <= 0 || M <= 0 || num_cand_blocks <= 0) return;
    tree_apply_candidate_tail_mask_kernel<<<rows, 256, 0, (cudaStream_t)stream>>>(
        logits, logits_stride0, logits_stride1, logits_cols,
        cand_blocks, cand_stride0, num_cand_blocks,
        prefix_len_ptr, tree_anc_mask, tree_mode_ptr,
        row_offset, M, cand_blk_sz
    );
}

void dsv41_tree_commit_proposed(
    const int32_t* src_parent, const int32_t* src_depth,
    const int32_t* src_ancestors, const int32_t* src_children, const uint8_t* src_anc_mask,
    const int32_t* src_live_by_k, const int64_t* src_linear_trunk,
    int32_t* dst_parent, int32_t* dst_depth,
    int32_t* dst_ancestors, int32_t* dst_children, uint8_t* dst_anc_mask,
    int32_t* dst_live_by_k, int64_t* dst_linear_trunk,
    int k_trunk, void* stream
) {
    tree_commit_proposed_kernel<<<1, 256, 0, (cudaStream_t)stream>>>(
        src_parent, src_depth, src_ancestors, src_children, src_anc_mask, src_live_by_k, src_linear_trunk,
        dst_parent, dst_depth, dst_ancestors, dst_children, dst_anc_mask, dst_live_by_k, dst_linear_trunk,
        k_trunk
    );
}

void dsv41_tree_begin_step(
    const int32_t* req_parent, const int32_t* req_depth,
    const int32_t* req_ancestors, const int32_t* req_children, const uint8_t* req_anc_mask,
    const int32_t* req_live_by_k,
    int32_t* dst_parent, int32_t* dst_depth,
    int32_t* dst_ancestors, int32_t* dst_children, uint8_t* dst_anc_mask,
    int32_t* tree_mode_flag, int32_t* step_live_k_out, uint8_t* is_padding_out,
    int64_t* positions, int64_t* saved_pos_out, int32_t* prefix_len_out,
    int M, int use_conf_mask, int enable_linear_fastpath, void* stream
) {
    tree_begin_step_kernel<<<1, 256, 0, (cudaStream_t)stream>>>(
        req_parent, req_depth, req_ancestors, req_children, req_anc_mask, req_live_by_k,
        dst_parent, dst_depth, dst_ancestors, dst_children, dst_anc_mask,
        tree_mode_flag, step_live_k_out, is_padding_out,
        positions, saved_pos_out, prefix_len_out, M, use_conf_mask, enable_linear_fastpath
    );
}

void dsv41_tree_post_verify(
    // Win reconstruction
    const int64_t* sampled_out, const int32_t* num_sampled_ptr,
    const void* draft_input_ids, int input_is_i32,
    const int32_t* tree_children, int32_t* win_nodes_out, int32_t* need_compact_out,
    const int32_t* prefix_len_ptr, int M,
    // Slot mappings [num_groups, stride0]
    const int64_t* slot_mappings, int64_t sm_stride0,
    // SWA flat layers (record_bytes=528)
    const uint64_t* swa_ptrs, const int64_t* swa_bstrides, const int32_t* swa_spbs, const int32_t* swa_gids, int n_swa,
    // CR1 KV flat layers (record_bytes=288)
    const uint64_t* cr1_kv_ptrs, const int64_t* cr1_kv_bstrides, const int32_t* cr1_kv_spbs, const int32_t* cr1_kv_gids, int n_cr1_kv,
    // CR1 IDX flat layers
    const uint64_t* cr1_idx_ptrs, const int64_t* cr1_idx_bstrides, const int32_t* cr1_idx_spbs, const int32_t* cr1_idx_gids, int n_cr1_idx,
    // CR2 shared block table + KV/IDX layers
    const int32_t* cr2_bt, int cr2_spb, int cr2_tbs, int cr2_max_blocks,
    int64_t* cr2_src_buf, int64_t* cr2_dst_buf, int32_t* cr2_ncopy_buf, int32_t* cr2_need_buf,
    const uint64_t* cr2_kv_ptrs, const int64_t* cr2_kv_bstrides, const int32_t* cr2_kv_spbs, int n_cr2_kv,
    const uint64_t* cr2_idx_ptrs, const int64_t* cr2_idx_bstrides, const int32_t* cr2_idx_spbs, int n_cr2_idx,
    // CR2 rings (supports BOTH HMA block-table and VLLM_DSV41_STATIC_COMP_RING=1 static_ring_blk>=0!)
    const float* raw_staging, const uint64_t* ring_ptrs, const int64_t* ring_bstrides,
    const uint64_t* ring_bt_ptrs, int state_block_size, int static_ring_blk, int num_cr2_rings,
    // Hidden states compaction
    const uint64_t* bf16_ptrs, const int64_t* bf16_strides, int num_bf16, int hidden_dim,
    // Position restore & tree clear
    int64_t* positions, const int64_t* saved_pos, int32_t* tree_mode_flag, int32_t* tree_parent_buf,
    void* stream
) {
    cudaStream_t st = (cudaStream_t)stream;
    tree_reconstruct_win_nodes_any_kernel<<<1, 32, 0, st>>>(
        sampled_out, num_sampled_ptr, draft_input_ids, input_is_i32,
        tree_children, tree_mode_flag, win_nodes_out, need_compact_out, M
    );
    if (n_swa > 0) {
        tree_compact_uncomp_interleaved_kernel<<<n_swa, 256, (size_t)MAX_TREE_M * 528, st>>>(
            swa_ptrs, swa_bstrides, swa_spbs, swa_gids,
            slot_mappings, sm_stride0, win_nodes_out, num_sampled_ptr, need_compact_out, 528
        );
    }
    if (n_cr1_kv > 0) {
        tree_compact_uncomp_interleaved_kernel<<<n_cr1_kv, 256, (size_t)MAX_TREE_M * 288, st>>>(
            cr1_kv_ptrs, cr1_kv_bstrides, cr1_kv_spbs, cr1_kv_gids,
            slot_mappings, sm_stride0, win_nodes_out, num_sampled_ptr, need_compact_out, 288
        );
    }
    if (n_cr1_idx > 0) {
        tree_compact_uncomp_idx_kernel<<<n_cr1_idx, 128, 0, st>>>(
            cr1_idx_ptrs, cr1_idx_bstrides, cr1_idx_spbs, cr1_idx_gids,
            slot_mappings, sm_stride0, win_nodes_out, num_sampled_ptr, need_compact_out
        );
    }
    if ((n_cr2_kv > 0 || n_cr2_idx > 0) && cr2_bt != nullptr) {
        tree_build_group_compact_slots_kernel<<<1, 32, 0, st>>>(
            win_nodes_out, num_sampled_ptr, prefix_len_ptr, tree_mode_flag, nullptr, cr2_bt,
            M, cr2_spb, cr2_tbs, cr2_max_blocks, 1,
            cr2_src_buf, cr2_dst_buf, cr2_ncopy_buf, cr2_need_buf
        );
        if (n_cr2_kv > 0) {
            tree_compact_interleaved_kv_kernel<<<n_cr2_kv, 256, (size_t)MAX_TREE_M * 288, st>>>(
                cr2_kv_ptrs, cr2_kv_bstrides, cr2_kv_spbs,
                cr2_src_buf, cr2_dst_buf, cr2_ncopy_buf, cr2_need_buf, 288
            );
        }
        if (n_cr2_idx > 0) {
            tree_compact_indexer_k_kernel<<<n_cr2_idx, 128, 0, st>>>(
                cr2_idx_ptrs, cr2_idx_bstrides, cr2_idx_spbs,
                cr2_src_buf, cr2_dst_buf, cr2_ncopy_buf, cr2_need_buf
            );
        }
    }
    if (num_cr2_rings > 0) {
        tree_commit_cr2_ring_bt_kernel<<<num_cr2_rings, 256, 0, st>>>(
            raw_staging, ring_ptrs, ring_bstrides, ring_bt_ptrs, state_block_size,
            static_ring_blk, tree_mode_flag,
            win_nodes_out, num_sampled_ptr, prefix_len_ptr
        );
    }
    if (num_bf16 > 0) {
        tree_compact_bf16_rows_kernel<<<num_bf16, 256, 0, st>>>(
            bf16_ptrs, bf16_strides, win_nodes_out, num_sampled_ptr, need_compact_out, hidden_dim
        );
    }
    tree_restore_and_clear_kernel<<<1, 32, 0, st>>>(
        positions, saved_pos, tree_mode_flag, tree_parent_buf, M
    );
}

void dsv41_tree_markov_sample_symm(
    const int64_t* anchor_id,
    int64_t* cur_tok_ptr, int32_t* cur_depth_ptr,
    const void* w1, const void* w2, const void* base,
    float* blk_out,
    int w1_stride, int w2_stride, int base_stride,
    int num_valid, int shard_width, int vocab_start, int rank_dim,
    int nblk, int tp_rank, int tp_size, float inv_temp, int is_bf16,
    const uint64_t* symm_peers, int32_t* symm_gen,
    int64_t* draft_tokens, int64_t* linear_trunk,
    int32_t* tree_parent, int32_t* tree_depth,
    int32_t* tree_ancestors, int32_t* tree_children, uint8_t* tree_anc_mask,
    float* cand_score, int64_t* cand_tok, int32_t* cand_parent, int32_t* cand_depth,
    int8_t* cand_used, int8_t* cand_is_alt, int32_t* frontier_size,
    float* cur_score_ptr, int32_t* cur_node_ptr, int8_t* cur_alt_ptr,
    float* node_score_out, int32_t* live_by_k_out, const float* cost_by_k,
    float mask_save_ms, int32_t min_live,
    int n_steps, float alt_log_pen, void* stream
) {
    cudaStream_t st = (cudaStream_t)stream;
    tree_beam_init_cursor_kernel<<<1, 1, 0, st>>>(anchor_id, cur_tok_ptr, cur_depth_ptr);
    for (int m_idx = 1; m_idx <= n_steps; ++m_idx) {
        if (is_bf16) {
            tree_markov_shard_stage1_kernel<__nv_bfloat16><<<nblk, 256, 0, st>>>(
                cur_tok_ptr, cur_depth_ptr,
                reinterpret_cast<const __nv_bfloat16*>(w1),
                reinterpret_cast<const __nv_bfloat16*>(w2),
                reinterpret_cast<const __nv_bfloat16*>(base),
                blk_out, w1_stride, w2_stride, base_stride,
                num_valid, shard_width, vocab_start, rank_dim, inv_temp
            );
        } else {
            tree_markov_shard_stage1_kernel<__half><<<nblk, 256, 0, st>>>(
                cur_tok_ptr, cur_depth_ptr,
                reinterpret_cast<const __half*>(w1),
                reinterpret_cast<const __half*>(w2),
                reinterpret_cast<const __half*>(base),
                blk_out, w1_stride, w2_stride, base_stride,
                num_valid, shard_width, vocab_start, rank_dim, inv_temp
            );
        }
        tree_markov_stage2_symm_beam_kernel<<<1, 256, 0, st>>>(
            blk_out, nblk, tp_rank, tp_size, symm_peers, symm_gen,
            anchor_id, draft_tokens, linear_trunk,
            tree_parent, tree_depth, tree_ancestors, tree_children, tree_anc_mask,
            cand_score, cand_tok, cand_parent, cand_depth, cand_used, cand_is_alt, frontier_size,
            cur_tok_ptr, cur_depth_ptr, cur_score_ptr, cur_node_ptr, cur_alt_ptr,
            node_score_out, live_by_k_out, cost_by_k, mask_save_ms, min_live,
            m_idx, n_steps, alt_log_pen
        );
    }
}

} // extern "C"
