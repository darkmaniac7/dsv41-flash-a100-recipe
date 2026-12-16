// SPDX-License-Identifier: Apache-2.0
/*
 * SM80 decode kernels for DeepSeek-V4.1-Flash:
 *   1. qchain_fused / qchain_fused_split (with optional fused Q-RoPE + KV-RoPE-MXFP8-Insert!):
 *        Single-launch fused_wqa_wkv (5120->1792) -> exact normorder RMSNorm (q=1280, kv=512)
 *        -> [+ optional KV RoPE + MXFP8 528B paged insert]
 *        -> wq_b (1280->8192) or wq_b_idx (1280->8192+4096) [+ optional in-register Q-RoPE]
 *        Supports TB=1 (M<=8) and TB=2 (M<=16), 100% CUDA-graph safe, 0 spills.
 *   2. markov_gemv_blockmax:
 *        L2-streaming warp-per-row CUDA replacement for Triton _markov_gemv_blockmax (R=256, B=1..8).
 *   3. bf16_gemv_lmhead:
 *        cp.async + ldmatrix + mma.sync.m16n8k16 thin-M (M<=8) BF16 GEMV for [M, K] @ [N, K]^T.
 *   4. dspark_ctx_kv_norm_rope_insert_3l:
 *        Single-launch 3-layer DSpark context KV RMSNorm + GPT-J RoPE + MXFP8 528B paged insert.
 */
#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <torch/library.h>

#include <cmath>
#include <cstdint>

namespace kopt {

// ---- Low-level PTX helpers (identical to dense_mxfp8.cu) ----
__device__ __forceinline__ uint32_t lop3_or_and(uint32_t a, uint32_t m, uint32_t b) {
  uint32_t r;
  asm("lop3.b32 %0, %1, %2, %3, 0xEA;\n" : "=r"(r) : "r"(a), "r"(m), "r"(b));
  return r;
}
__device__ __forceinline__ uint32_t fp8_lo(uint32_t w) {
  return lop3_or_and(w << 8, 0x80008000u, (w << 4) & 0x07F007F0u);
}
__device__ __forceinline__ uint32_t fp8_hi(uint32_t w) {
  return lop3_or_and(w, 0x80008000u, (w >> 4) & 0x07F007F0u);
}
__device__ __forceinline__ uint32_t hmul2u(uint32_t a, uint32_t b) {
  uint32_t r;
  asm("fma.rn.bf16x2 %0, %1, %2, %3;\n" : "=r"(r) : "r"(a), "r"(b), "r"(0x80008000u));
  return r;
}
__device__ __forceinline__ void mma_bf16(float* c, uint32_t a0, uint32_t a1, uint32_t a2,
                                         uint32_t a3, uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void cp16(uint32_t dst, const void* src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(dst), "l"(src) : "memory");
}
__device__ __forceinline__ void cp16z(uint32_t dst, const void* src, int n) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(dst), "l"(src), "r"(n)
               : "memory");
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template <int N>
__device__ __forceinline__ void cp_wait() {
  asm volatile("cp.async.wait_group %0;\n" ::"n"(N) : "memory");
}
__device__ __forceinline__ void ldsm4(uint32_t addr, uint32_t* d) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
               : "r"(addr)
               : "memory");
}
__device__ __forceinline__ void ldsm2(uint32_t addr, uint32_t* d) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
               : "=r"(d[0]), "=r"(d[1])
               : "r"(addr)
               : "memory");
}
__device__ __forceinline__ int ld_acq_s32(const int* ptr) {
  int v;
  asm volatile("ld.acquire.gpu.global.s32 %0, [%1];\n" : "=r"(v) : "l"(ptr) : "memory");
  return v;
}
__device__ __forceinline__ void red_rel_add_s32(int* ptr, int val) {
  asm volatile("red.release.gpu.global.add.s32 [%0], %1;\n" ::"l"(ptr), "r"(val) : "memory");
}
__device__ __forceinline__ void st_release_s32(int* ptr, int val) {
  asm volatile("st.release.gpu.global.s32 [%0], %1;\n" ::"l"(ptr), "r"(val) : "memory");
}
__device__ __forceinline__ uint4 ld_cg_v4(const void* ptr) {
  uint4 v;
  asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(ptr)
               : "memory");
  return v;
}

// =========================================================================
// 1. Q-CHAIN FUSION (+ OPTIONAL FUSED Q-ROPE & KV-ROPE-MXFP8-INSERT)
// =========================================================================

struct QChainParams {
  const __nv_bfloat16* x;
  int64_t lda;
  int M;
  // Stage 1: fused_wqa_wkv (K1=5120, N1=1792)
  const uint4* w1;
  const uint8_t* s1;
  // Stage 2: RMSNorm weights (1280, 512)
  const __nv_bfloat16* q_norm_w;
  const __nv_bfloat16* kv_norm_w;
  float eps;
  // Stage 3: wq_b (K2=1280, N2=8192) or wq_b_idx (K2=1280, N2=12288, n0=8192)
  const uint4* w2;
  const uint8_t* s2;
  int N2, n0;
  // Outputs
  __nv_bfloat16* q_out;
  int64_t ldo_q;
  __nv_bfloat16* idx_out;
  int64_t ldo_idx;
  __nv_bfloat16* kv_out;
  int64_t ldo_kv;
  // Optional fused Q-RoPE + KV-RoPE-MXFP8-Insert (active iff swa_kv_cache != nullptr)
  uint8_t* swa_kv_cache;
  int64_t kv_blk_stride;
  const int64_t* slot_mapping;
  const int64_t* positions;
  const float* cos_sin_cache;
  int block_size;
  // Scratch (all pre-allocated per stream)
  float* part;              // sentinel-armed 0xFFFFFFFF scratch for Stage 1 S=4
  __nv_bfloat16* raw_buf;   // [TOK, 1792] L2 scratch
  __nv_bfloat16* qr_buf;    // [TOK, 1280] L2 scratch
  int* cnt;                 // 4 zero-initialized ints: done_q, done_kv, done_qnorm, done_exit
};

// Exact bit-for-bit match to Triton FusedQKVRMSNormKernel (BLOCK=2048, 8 warps -> 256 threads)
// executed inside a 4-warp (128-thread) CTA.
template <int SIZE>
__device__ __forceinline__ void exact_rmsnorm_row_4w(
    const __nv_bfloat16* __restrict__ in_row,
    const __nv_bfloat16* __restrict__ w_ptr,
    __nv_bfloat16* __restrict__ out_row,
    float eps,
    float* __restrict__ smem_wsum,
    int tid, int lane, int warp) {
  static_assert(SIZE <= 2048 && (SIZE % 8 == 0));
  float x0[8];
  float p0 = 0.0f;
  const int off0 = tid * 8;
  if (off0 < SIZE) {
    const uint4 v = ld_cg_v4(in_row + off0);
    const uint32_t u[4] = {v.x, v.y, v.z, v.w};
    float sq[8];
#pragma unroll
    for (int i = 0; i < 4; i++) {
      float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u[i]));
      x0[2 * i] = f.x;
      x0[2 * i + 1] = f.y;
      sq[2 * i] = __fmul_rn(f.x, f.x);
      sq[2 * i + 1] = __fmul_rn(f.y, f.y);
    }
    p0 = __fadd_rn(__fadd_rn(__fadd_rn(sq[0], sq[1]), __fadd_rn(sq[2], sq[3])),
                   __fadd_rn(__fadd_rn(sq[4], sq[5]), __fadd_rn(sq[6], sq[7])));
  }
  p0 = __fadd_rn(p0, __shfl_xor_sync(0xffffffff, p0, 16));
  p0 = __fadd_rn(p0, __shfl_xor_sync(0xffffffff, p0, 8));
  p0 = __fadd_rn(p0, __shfl_xor_sync(0xffffffff, p0, 4));
  p0 = __fadd_rn(p0, __shfl_xor_sync(0xffffffff, p0, 2));
  p0 = __fadd_rn(p0, __shfl_xor_sync(0xffffffff, p0, 1));
  if (lane == 0) smem_wsum[warp] = p0;

  float x1[8];
  float p1 = 0.0f;
  const int off1 = (tid + 128) * 8;
  if constexpr (SIZE > 1024) {
    if (off1 < SIZE) {
      const uint4 v = ld_cg_v4(in_row + off1);
      const uint32_t u[4] = {v.x, v.y, v.z, v.w};
      float sq[8];
#pragma unroll
      for (int i = 0; i < 4; i++) {
        float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u[i]));
        x1[2 * i] = f.x;
        x1[2 * i + 1] = f.y;
        sq[2 * i] = __fmul_rn(f.x, f.x);
        sq[2 * i + 1] = __fmul_rn(f.y, f.y);
      }
      p1 = __fadd_rn(__fadd_rn(__fadd_rn(sq[0], sq[1]), __fadd_rn(sq[2], sq[3])),
                     __fadd_rn(__fadd_rn(sq[4], sq[5]), __fadd_rn(sq[6], sq[7])));
    }
    p1 = __fadd_rn(p1, __shfl_xor_sync(0xffffffff, p1, 16));
    p1 = __fadd_rn(p1, __shfl_xor_sync(0xffffffff, p1, 8));
    p1 = __fadd_rn(p1, __shfl_xor_sync(0xffffffff, p1, 4));
    p1 = __fadd_rn(p1, __shfl_xor_sync(0xffffffff, p1, 2));
    p1 = __fadd_rn(p1, __shfl_xor_sync(0xffffffff, p1, 1));
  }
  if (lane == 0) smem_wsum[warp + 4] = p1;
  __syncthreads();

  const float g04 = __fadd_rn(smem_wsum[0], smem_wsum[4]);
  const float g15 = __fadd_rn(smem_wsum[1], smem_wsum[5]);
  const float g26 = __fadd_rn(smem_wsum[2], smem_wsum[6]);
  const float g37 = __fadd_rn(smem_wsum[3], smem_wsum[7]);
  const float total = __fadd_rn(__fadd_rn(g04, g26), __fadd_rn(g15, g37));
  const float var = __fdiv_rn(total, (float)SIZE);
  float rrms;
  asm("rsqrt.approx.f32 %0, %1;" : "=f"(rrms) : "f"(__fadd_rn(var, eps)));

  if (off0 < SIZE) {
    const uint4 wv = *reinterpret_cast<const uint4*>(w_ptr + off0);
    const uint32_t wu[4] = {wv.x, wv.y, wv.z, wv.w};
    uint32_t ou[4];
#pragma unroll
    for (int i = 0; i < 4; i++) {
      float2 wf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wu[i]));
      float y0 = __fmul_rn(__fmul_rn(x0[2 * i], rrms), wf.x);
      float y1 = __fmul_rn(__fmul_rn(x0[2 * i + 1], rrms), wf.y);
      __nv_bfloat162 b = __floats2bfloat162_rn(y0, y1);
      ou[i] = *reinterpret_cast<const uint32_t*>(&b);
    }
    *reinterpret_cast<uint4*>(out_row + off0) = make_uint4(ou[0], ou[1], ou[2], ou[3]);
  }
  if constexpr (SIZE > 1024) {
    if (off1 < SIZE) {
      const uint4 wv = *reinterpret_cast<const uint4*>(w_ptr + off1);
      const uint32_t wu[4] = {wv.x, wv.y, wv.z, wv.w};
      uint32_t ou[4];
#pragma unroll
      for (int i = 0; i < 4; i++) {
        float2 wf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wu[i]));
        float y0 = __fmul_rn(__fmul_rn(x1[2 * i], rrms), wf.x);
        float y1 = __fmul_rn(__fmul_rn(x1[2 * i + 1], rrms), wf.y);
        __nv_bfloat162 b = __floats2bfloat162_rn(y0, y1);
        ou[i] = *reinterpret_cast<const uint32_t*>(&b);
      }
      *reinterpret_cast<uint4*>(out_row + off1) = make_uint4(ou[0], ou[1], ou[2], ou[3]);
    }
  }
}

// Exact bit-for-bit match to dsv41_r2::fast_qrope_kv_mxfp8_insert_kernel KV path (4 warps = 128 threads)
__device__ __forceinline__ void kv_rope_mxfp8_insert_4w(
    const __nv_bfloat16* __restrict__ kv_row,
    uint8_t* __restrict__ swa_kv_cache,
    int64_t kv_blk_stride,
    int64_t slot,
    int64_t pos,
    const float* __restrict__ cos_sin_cache,
    int block_size,
    int warp, int lane) {
  if (slot < 0) return;
  const int64_t blk = slot / block_size;
  const int64_t off = slot - blk * block_size;
  uint8_t* dst = swa_kv_cache + blk * kv_blk_stride + off * 528;
  const float* cs = cos_sin_cache + pos * 64;
#pragma unroll
  for (int it = 0; it < 4; ++it) {
    const int g = warp + it * 4;
    const int col = g * 32 + lane;
    float v = __bfloat162float(kv_row[col]);
    if (g >= 14) {
      const float partner = __shfl_xor_sync(0xffffffffu, v, 1);
      const int pair = ((g - 14) << 4) + (lane >> 1);
      const float c = __ldg(cs + pair);
      const float s = __ldg(cs + 32 + pair);
      const float even = (lane & 1) ? partner : v;
      const float odd = (lane & 1) ? v : partner;
      v = (lane & 1) ? (odd * c + even * s) : (even * c - odd * s);
      v = __bfloat162float(__float2bfloat16(v));
    }
    float am = fabsf(v);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
    }
    const uint32_t bits = __float_as_uint(fmaxf(am, 1e-4f) * (1.0f / 448.0f));
    const uint32_t ue8m0 = ((bits + 0x7FFFFFu) >> 23) & 0xFFu;
    const float inv = __uint_as_float((254u - ue8m0) << 23);
    const uint8_t q8 =
        static_cast<uint8_t>(__nv_cvt_float_to_fp8(v * inv, __NV_SATFINITE, __NV_E4M3));
    dst[col] = q8;
    if (lane == 0) dst[512 + g] = static_cast<uint8_t>(ue8m0);
  }
}

// Reusable device-side ksplit_nobarrier tile body (W warps) with optional in-register Q-RoPE
template <int W, int T_PER_CTA, int ST, int GPU, int S, bool SPLIT, int TB, bool FUSE_QROPE = false>
__device__ __forceinline__ void run_ksplit_tile(
    const __nv_bfloat16* __restrict__ x_ptr, int64_t lda, int M,
    const uint4* __restrict__ w_ptr, const uint8_t* __restrict__ s_ptr,
    int K, int N, int n0,
    __nv_bfloat16* __restrict__ out_ptr, int64_t ldo,
    __nv_bfloat16* __restrict__ out2_ptr, int64_t ldo2,
    float* __restrict__ part_ptr,
    const int64_t* __restrict__ positions,
    const float* __restrict__ cos_sin_cache,
    uint4* __restrict__ smem,
    int cs, int tile_block, int lane, int warp) {
  constexpr int WPT = W / T_PER_CTA;
  constexpr int TOK = TB * 8;
  constexpr int SW = GPU * (132 + 32 * TB);
  constexpr int OFF_S = 128 * GPU;
  constexpr int OFF_X = 132 * GPU;
  const int g = lane >> 2, c4 = lane & 3;
  const int wt_idx = warp / WPT;
  const int wk_idx = warp % WPT;
  const int tile = tile_block * T_PER_CTA + wt_idx;

  const int GU = (K >> 5) / GPU;
  const int tot_k = S * WPT;
  const int my_k = cs * WPT + wk_idx;
  const int u0 = (my_k * GU) / tot_k;
  const int u1 = ((my_k + 1) * GU) / tot_k;
  int l_left = u1 - u0;

  uint4* const wring = smem + warp * ST * SW;
  const uint32_t ring = (uint32_t)__cvta_generic_to_shared(wring);

  const int q0 = lane, q1 = 32 + lane;
  const uint32_t d_w0 = (q0 ^ ((q0 >> 3) & 1)) * 16, d_w1 = (q1 ^ ((q1 >> 3) & 1)) * 16;
  const uint32_t d_s = (OFF_S + lane) * 16;
  const uint32_t d_x = (OFF_X + g * 4 + (c4 ^ ((g >> 1) & 3))) * 16;
  const int sw = (lane >> 2) & 1;
  const int r_w0 = (2 * lane) ^ sw, r_w1 = (2 * lane + 1) ^ sw;
  const uint32_t r_x = (OFF_X + (lane & 7) * 4 + ((lane >> 3) ^ (((lane & 7) >> 1) & 3))) * 16;

  const int64_t rowN = N;
  const uint4* l_pw = w_ptr + (int64_t)u0 * (2 * GPU) * rowN + tile * 64 + lane;
  const uint8_t* l_ps = s_ptr + (int64_t)u0 * GPU * N + tile * 64 + lane * 16;
  int xb_n[TB];
  const __nv_bfloat16* l_px[TB];
#pragma unroll
  for (int b = 0; b < TB; b++) {
    const int row = b * 8 + g;
    xb_n[b] = row < M ? 16 : 0;
    l_px[b] = x_ptr + (int64_t)(row < M ? row : 0) * lda + u0 * GPU * 32 + c4 * 8;
  }

  auto issue = [&](const int slot) {
    if (l_left > 0) {
      const uint32_t dst = ring + slot * SW * 16;
#pragma unroll
      for (int r = 0; r < 2 * GPU; r++) {
        cp16(dst + r * 1024 + d_w0, l_pw + r * rowN);
        cp16(dst + r * 1024 + d_w1, l_pw + r * rowN + 32);
      }
      if (lane < 4) {
#pragma unroll
        for (int gi = 0; gi < GPU; gi++) cp16(dst + d_s + gi * 64, l_ps + gi * N);
      }
#pragma unroll
      for (int gi = 0; gi < GPU; gi++)
#pragma unroll
        for (int b = 0; b < TB; b++)
          cp16z(dst + d_x + (gi * TB + b) * 512, l_px[b] + gi * 32, xb_n[b]);
      l_left--;
      l_pw += 2 * GPU * rowN;
      l_ps += GPU * N;
#pragma unroll
      for (int b = 0; b < TB; b++) l_px[b] += GPU * 32;
    }
    cp_commit();
  };
#pragma unroll
  for (int s = 0; s < ST - 1; s++) issue(s);

  float acc[TB][4][4];
#pragma unroll
  for (int bb = 0; bb < TB; bb++)
#pragma unroll
    for (int j = 0; j < 4; j++)
#pragma unroll
      for (int v = 0; v < 4; v++) acc[bb][j][v] = 0.f;

  int n = u1 - u0;
  while (n > 0) {
#pragma unroll
    for (int s = 0; s < ST; s++) {
      if (n > 0) {
        cp_wait<ST - 2>();
        __syncwarp();
        issue((s + ST - 1) % ST);
        const uint4* stp = wring + s * SW;
        const uint32_t st = ring + s * SW * 16;
#pragma unroll
        for (int gi = 0; gi < GPU; gi++) {
          const uint2 sv = reinterpret_cast<const uint2*>(stp + OFF_S + gi * 4)[g];
          uint32_t sd[8];
          const uint32_t e[2] = {sv.x, sv.y};
          constexpr uint32_t sel[4] = {0x4040u, 0x4242u, 0x4141u, 0x4343u};
#pragma unroll
          for (int j = 0; j < 8; j++)
            sd[j] = __byte_perm(e[j >> 2], 0, sel[j & 3]) * 128u + 0x3c003c00u;
          uint32_t xb[TB][4];
#pragma unroll
          for (int bb = 0; bb < TB; bb++)
            ldsm4(st + r_x + (gi * TB + bb) * 512, xb[bb]);
          uint4 wv[2][2];
#pragma unroll
          for (int i = 0; i < 2; i++) {
            wv[i][0] = stp[(gi * 2 + i) * 64 + r_w0];
            wv[i][1] = stp[(gi * 2 + i) * 64 + r_w1];
          }
#pragma unroll
          for (int i = 0; i < 2; i++) {
            const uint32_t wd[8] = {wv[i][0].x, wv[i][0].y, wv[i][0].z, wv[i][0].w,
                                    wv[i][1].x, wv[i][1].y, wv[i][1].z, wv[i][1].w};
#pragma unroll
            for (int jj = 0; jj < 4; jj++) {
              const uint32_t qa = wd[2 * jj], qb = wd[2 * jj + 1];
              const uint32_t a0 = hmul2u(fp8_lo(qa), sd[2 * jj]);
              const uint32_t a1 = hmul2u(fp8_lo(qb), sd[2 * jj + 1]);
              const uint32_t a2 = hmul2u(fp8_hi(qa), sd[2 * jj]);
              const uint32_t a3 = hmul2u(fp8_hi(qb), sd[2 * jj + 1]);
#pragma unroll
              for (int bb = 0; bb < TB; bb++)
                mma_bf16(acc[bb][jj], a0, a1, a2, a3, xb[bb][2 * i], xb[bb][2 * i + 1]);
            }
          }
        }
        n--;
      }
    }
  }
  cp_wait<0>();
  __syncthreads();

  float* tw = reinterpret_cast<float*>(smem) + warp * TOK * 68;
#pragma unroll
  for (int bb = 0; bb < TB; bb++)
#pragma unroll
    for (int jj = 0; jj < 4; jj++)
#pragma unroll
      for (int v = 0; v < 4; v++) {
        const int col = 16 * jj + 8 * (v >> 1) + g, tok = bb * 8 + 2 * c4 + (v & 1);
        tw[tok * 68 + col] = acc[bb][jj][v];
      }
  __syncthreads();

  float* tile_base = reinterpret_cast<float*>(smem) + (wt_idx * WPT) * TOK * 68;
  __nv_bfloat16* out_t = out_ptr + tile * 64;
  int64_t ldo_t = ldo;
  bool is_q_rope_tile = false;
  if constexpr (SPLIT) {
    if (tile * 64 >= n0) {
      out_t = out2_ptr + (tile * 64 - n0);
      ldo_t = ldo2;
    } else if constexpr (FUSE_QROPE) {
      is_q_rope_tile = ((tile & 7) == 7);
    }
  } else if constexpr (FUSE_QROPE) {
    is_q_rope_tile = ((tile & 7) == 7);
  }

  if constexpr (S == 1) {
    for (int row = wk_idx; row < M; row += WPT) {
      float2 sum = *reinterpret_cast<const float2*>(tile_base + row * 68 + 2 * lane);
#pragma unroll
      for (int w = 1; w < WPT; w++) {
        const float2 v = *reinterpret_cast<const float2*>(tile_base + (w * TOK + row) * 68 + 2 * lane);
        sum.x += v.x;
        sum.y += v.y;
      }
      __nv_bfloat162 b2 = __floats2bfloat162_rn(sum.x, sum.y);
      if constexpr (FUSE_QROPE) {
        if (is_q_rope_tile) {
          const int64_t pos = positions[row];
          const float* cs_p = cos_sin_cache + pos * 64;
          const float c = __ldg(cs_p + lane);
          const float s = __ldg(cs_p + 32 + lane);
          const float2 v = __bfloat1622float2(b2);
          b2 = __floats2bfloat162_rn(v.x * c - v.y * s, v.y * c + v.x * s);
        }
      }
      *reinterpret_cast<__nv_bfloat162*>(out_t + (int64_t)row * ldo_t + 2 * lane) = b2;
    }
  } else {
    if (cs > 0) {
      float* p_dst = part_ptr + (int64_t)(tile * (S - 1) + (cs - 1)) * (TOK * 64);
      for (int row = wk_idx; row < M; row += WPT) {
        float2 sum = *reinterpret_cast<const float2*>(tile_base + row * 68 + 2 * lane);
#pragma unroll
        for (int w = 1; w < WPT; w++) {
          const float2 v = *reinterpret_cast<const float2*>(tile_base + (w * TOK + row) * 68 + 2 * lane);
          sum.x += v.x;
          sum.y += v.y;
        }
        uint2* dst2 = reinterpret_cast<uint2*>(p_dst + row * 64) + lane;
        const uint32_t sx = __float_as_uint(sum.x), sy = __float_as_uint(sum.y);
        asm volatile("st.relaxed.gpu.global.v2.u32 [%0], {%1,%2};\n"
                     ::"l"(dst2), "r"(sx), "r"(sy) : "memory");
      }
    } else {
      for (int row = wk_idx; row < M; row += WPT) {
        float2 sum = *reinterpret_cast<const float2*>(tile_base + row * 68 + 2 * lane);
#pragma unroll
        for (int w = 1; w < WPT; w++) {
          const float2 v = *reinterpret_cast<const float2*>(tile_base + (w * TOK + row) * 68 + 2 * lane);
          sum.x += v.x;
          sum.y += v.y;
        }
        uint2 u[S - 1];
        bool pending;
        do {
          pending = false;
#pragma unroll
          for (int k = 0; k < S - 1; k++) {
            const uint2* src = reinterpret_cast<const uint2*>(
                part_ptr + (int64_t)(tile * (S - 1) + k) * (TOK * 64) + row * 64) + lane;
            asm volatile("ld.relaxed.gpu.global.v2.u32 {%0,%1}, [%2];\n"
                         : "=r"(u[k].x), "=r"(u[k].y) : "l"(src) : "memory");
            pending |= (u[k].x == 0xFFFFFFFFu) | (u[k].y == 0xFFFFFFFFu);
          }
        } while (pending);
#pragma unroll
        for (int k = 0; k < S - 1; k++) {
          sum.x += __uint_as_float(u[k].x);
          sum.y += __uint_as_float(u[k].y);
          uint2* dst = reinterpret_cast<uint2*>(
              part_ptr + (int64_t)(tile * (S - 1) + k) * (TOK * 64) + row * 64) + lane;
          constexpr uint32_t SENT = 0xFFFFFFFFu;
          asm volatile("st.relaxed.gpu.global.v2.u32 [%0], {%1,%2};\n"
                       ::"l"(dst), "r"(SENT), "r"(SENT) : "memory");
        }
        *reinterpret_cast<__nv_bfloat162*>(out_t + (int64_t)row * ldo_t + 2 * lane) =
            __floats2bfloat162_rn(sum.x, sum.y);
      }
    }
  }
}

template <int TB, bool SPLIT, bool FUSE_ROPE_KV>
__global__ void __launch_bounds__(128) qchain_fused_kernel(const QChainParams p) {
  // Both SPLIT and !SPLIT use GRID=112 so 100% of CTAs execute Stage 1 (zero spinning CTAs during Stage 1!)
  // and Stage 3 uses TP3=2, GPU3=2, ST3=3 (64 CTAs for plain, 96 CTAs for split -> single wave on 108-128 SMs!).
  constexpr int GRID = 112;
  constexpr int ST1 = (TB == 1) ? 4 : 3;
  constexpr int ST3 = 3;
  constexpr int TP3 = 2;
  constexpr int GPU3 = 2;
  constexpr int STAGE3_CTAS = SPLIT ? 96 : 64;
  extern __shared__ __align__(128) uint4 smem[];
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int bid = blockIdx.x;
  const int M = p.M;
  const int n_norm_ctas = M < 8 ? M : 8;

  // ---- STAGE 1: fused_wqa_wkv (5120 -> 1792, 28 tiles x S=4 = 112 CTAs) ----
  const int cs = bid & 3;
  const int tile = bid >> 2;
  run_ksplit_tile<4, 1, ST1, 1, 4, false, TB, false>(
      p.x, p.lda, M, p.w1, p.s1, 5120, 1792, 0,
      p.raw_buf, 1792, nullptr, 0, p.part, nullptr, nullptr, smem, cs, tile, lane, warp);
  if (cs == 0) {
    __threadfence();
    __syncthreads();
    if (tid == 0) {
      red_rel_add_s32(tile < 20 ? &p.cnt[0] : &p.cnt[1], 1);
    }
  }
  __syncthreads();

  // ---- STAGE 2: Exact normorder RMSNorm on disjoint CTAs 96..111 (ZERO overlap with Stage 3 CTAs 0..95!) ----
  // This hides 100% of kv_norm + kv_rope_mxfp8_insert latency behind Stage 3 wq_b!
  float* smem_wsum = reinterpret_cast<float*>(smem);
  if (bid >= 96 && bid < 96 + n_norm_ctas) {
    const int r0 = bid - 96;
    if (tid == 0) {
      while (ld_acq_s32(&p.cnt[0]) < 20) {}
    }
    __syncthreads();
    for (int r = r0; r < M; r += 8) {
      exact_rmsnorm_row_4w<1280>(p.raw_buf + (int64_t)r * 1792, p.q_norm_w,
                                 p.qr_buf + (int64_t)r * 1280, p.eps, smem_wsum, tid, lane, warp);
      __syncthreads();
    }
    __threadfence();
    __syncthreads();
    if (tid == 0) red_rel_add_s32(&p.cnt[2], 1);
  } else if (bid >= 104 && bid < 104 + n_norm_ctas) {
    const int r0 = bid - 104;
    if (tid == 0) {
      while (ld_acq_s32(&p.cnt[1]) < 8) {}
    }
    __syncthreads();
    for (int r = r0; r < M; r += 8) {
      __nv_bfloat16* kv_r = p.kv_out + (int64_t)r * p.ldo_kv;
      exact_rmsnorm_row_4w<512>(p.raw_buf + (int64_t)r * 1792 + 1280, p.kv_norm_w,
                                kv_r, p.eps, smem_wsum, tid, lane, warp);
      __syncthreads();
      if constexpr (FUSE_ROPE_KV) {
        kv_rope_mxfp8_insert_4w(kv_r, p.swa_kv_cache, p.kv_blk_stride,
                                p.slot_mapping[r], p.positions[r],
                                p.cos_sin_cache, p.block_size, warp, lane);
        __syncthreads();
      }
    }
  }

  // ---- STAGE 3: wq_b (1280->8192, 64 CTAs) or wq_b_idx (1280->8192+4096, 96 CTAs) [+ Q-RoPE] ----
  if (bid < STAGE3_CTAS) {
    if (tid == 0) {
      while (ld_acq_s32(&p.cnt[2]) < n_norm_ctas) {}
    }
    __syncthreads();
    if constexpr (!SPLIT) {
      run_ksplit_tile<4, TP3, ST3, GPU3, 1, false, TB, FUSE_ROPE_KV>(
          p.qr_buf, 1280, M, p.w2, p.s2, 1280, p.N2, 0,
          p.q_out, p.ldo_q, nullptr, 0, p.part, p.positions, p.cos_sin_cache, smem, 0, bid, lane, warp);
    } else {
      run_ksplit_tile<4, TP3, ST3, GPU3, 1, true, TB, FUSE_ROPE_KV>(
          p.qr_buf, 1280, M, p.w2, p.s2, 1280, p.N2, p.n0,
          p.q_out, p.ldo_q, p.idx_out, p.ldo_idx, p.part, p.positions, p.cos_sin_cache, smem, 0, bid, lane, warp);
    }
  }

  // ---- CLEAN RESET OF BARRIER COUNTERS (last CTA resets cnt[0..3]=0) ----
  __syncthreads();
  if (tid == 0) {
    if (atomicAdd(&p.cnt[3], 1) == GRID - 1) {
      st_release_s32(&p.cnt[0], 0);
      st_release_s32(&p.cnt[1], 0);
      st_release_s32(&p.cnt[2], 0);
      st_release_s32(&p.cnt[3], 0);
      __threadfence();
    }
  }
}

template <int TB, bool SPLIT, bool FUSE_ROPE_KV>
static void launch_qchain(const QChainParams& p, cudaStream_t st) {
  constexpr int GRID = 112;
  constexpr int TOK = TB * 8;
  constexpr int ST1 = (TB == 1) ? 4 : 3;
  constexpr int ST3 = 3;
  constexpr int GPU3 = 2;
  constexpr int SW1 = 1 * (132 + 32 * TB);
  constexpr int SW3 = GPU3 * (132 + 32 * TB);
  constexpr int SM_A = 4 * ST1 * SW1 * 16;
  constexpr int SM_B = 4 * ST3 * SW3 * 16;
  constexpr int SM_C = 4 * TOK * 68 * 4;
  constexpr int SMEM = (SM_A > SM_B ? (SM_A > SM_C ? SM_A : SM_C) : (SM_B > SM_C ? SM_B : SM_C));

  auto kern = qchain_fused_kernel<TB, SPLIT, FUSE_ROPE_KV>;
  static int occ = [&] {
    cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM);
    int n = 0;
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&n, kern, 128, SMEM);
    return n;
  }();
  const int sms = at::cuda::getCurrentDeviceProperties()->multiProcessorCount;
  TORCH_CHECK(occ > 0 && GRID <= occ * sms,
              "qchain_fused: grid must be co-resident (occ=", occ, ", sms=", sms, ", grid=", GRID, ")");
  kern<<<GRID, 128, SMEM, st>>>(p);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void qchain_fused_op(
    at::Tensor const& x,
    at::Tensor const& w1, at::Tensor const& s1,
    at::Tensor const& q_norm_w, at::Tensor const& kv_norm_w,
    double eps,
    at::Tensor const& w2, at::Tensor const& s2,
    at::Tensor& q_out, at::Tensor& kv_out,
    at::Tensor& part, at::Tensor& part4, at::Tensor& cnt) {
  const int M = (int)x.size(0);
  TORCH_CHECK(M >= 1 && M <= 16, "qchain_fused: M must be in 1..16");
  const at::cuda::OptionalCUDAGuard guard(x.device());
  auto st = at::cuda::getCurrentCUDAStream();
  __nv_bfloat16* scratch_bf16 = reinterpret_cast<__nv_bfloat16*>(part4.data_ptr<float>());
  QChainParams p{
      reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()), x.stride(0), M,
      reinterpret_cast<const uint4*>(w1.data_ptr()), reinterpret_cast<const uint8_t*>(s1.data_ptr()),
      reinterpret_cast<const __nv_bfloat16*>(q_norm_w.data_ptr()),
      reinterpret_cast<const __nv_bfloat16*>(kv_norm_w.data_ptr()),
      (float)eps,
      reinterpret_cast<const uint4*>(w2.data_ptr()), reinterpret_cast<const uint8_t*>(s2.data_ptr()),
      8192, 0,
      reinterpret_cast<__nv_bfloat16*>(q_out.data_ptr()), q_out.stride(0),
      nullptr, 0,
      reinterpret_cast<__nv_bfloat16*>(kv_out.data_ptr()), kv_out.stride(0),
      nullptr, 0, nullptr, nullptr, nullptr, 0,
      part.data_ptr<float>(), scratch_bf16, scratch_bf16 + 32768, cnt.data_ptr<int>() + 960,
  };
  if (M <= 8) launch_qchain<1, false, false>(p, st);
  else launch_qchain<2, false, false>(p, st);
}

void qchain_fused_split_op(
    at::Tensor const& x,
    at::Tensor const& w1, at::Tensor const& s1,
    at::Tensor const& q_norm_w, at::Tensor const& kv_norm_w,
    double eps,
    at::Tensor const& w2, at::Tensor const& s2,
    at::Tensor& q_out, at::Tensor& idx_out, at::Tensor& kv_out,
    at::Tensor& part, at::Tensor& part4, at::Tensor& cnt) {
  const int M = (int)x.size(0);
  TORCH_CHECK(M >= 1 && M <= 16, "qchain_fused_split: M must be in 1..16");
  const at::cuda::OptionalCUDAGuard guard(x.device());
  auto st = at::cuda::getCurrentCUDAStream();
  __nv_bfloat16* scratch_bf16 = reinterpret_cast<__nv_bfloat16*>(part4.data_ptr<float>());
  QChainParams p{
      reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()), x.stride(0), M,
      reinterpret_cast<const uint4*>(w1.data_ptr()), reinterpret_cast<const uint8_t*>(s1.data_ptr()),
      reinterpret_cast<const __nv_bfloat16*>(q_norm_w.data_ptr()),
      reinterpret_cast<const __nv_bfloat16*>(kv_norm_w.data_ptr()),
      (float)eps,
      reinterpret_cast<const uint4*>(w2.data_ptr()), reinterpret_cast<const uint8_t*>(s2.data_ptr()),
      12288, 8192,
      reinterpret_cast<__nv_bfloat16*>(q_out.data_ptr()), q_out.stride(0),
      reinterpret_cast<__nv_bfloat16*>(idx_out.data_ptr()), idx_out.stride(0),
      reinterpret_cast<__nv_bfloat16*>(kv_out.data_ptr()), kv_out.stride(0),
      nullptr, 0, nullptr, nullptr, nullptr, 0,
      part.data_ptr<float>(), scratch_bf16, scratch_bf16 + 32768, cnt.data_ptr<int>() + 960,
  };
  if (M <= 8) launch_qchain<1, true, false>(p, st);
  else launch_qchain<2, true, false>(p, st);
}

void qchain_fused_rope_kv_op(
    at::Tensor const& x,
    at::Tensor const& w1, at::Tensor const& s1,
    at::Tensor const& q_norm_w, at::Tensor const& kv_norm_w,
    double eps,
    at::Tensor const& w2, at::Tensor const& s2,
    at::Tensor& q_out, at::Tensor& kv_out,
    at::Tensor& swa_kv_cache, at::Tensor const& slot_mapping,
    at::Tensor const& positions, at::Tensor const& cos_sin_cache,
    int64_t block_size,
    at::Tensor& part, at::Tensor& part4, at::Tensor& cnt) {
  const int M = (int)x.size(0);
  TORCH_CHECK(M >= 1 && M <= 16, "qchain_fused_rope_kv: M must be in 1..16");
  const at::cuda::OptionalCUDAGuard guard(x.device());
  auto st = at::cuda::getCurrentCUDAStream();
  __nv_bfloat16* scratch_bf16 = reinterpret_cast<__nv_bfloat16*>(part4.data_ptr<float>());
  QChainParams p{
      reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()), x.stride(0), M,
      reinterpret_cast<const uint4*>(w1.data_ptr()), reinterpret_cast<const uint8_t*>(s1.data_ptr()),
      reinterpret_cast<const __nv_bfloat16*>(q_norm_w.data_ptr()),
      reinterpret_cast<const __nv_bfloat16*>(kv_norm_w.data_ptr()),
      (float)eps,
      reinterpret_cast<const uint4*>(w2.data_ptr()), reinterpret_cast<const uint8_t*>(s2.data_ptr()),
      8192, 0,
      reinterpret_cast<__nv_bfloat16*>(q_out.data_ptr()), q_out.stride(0),
      nullptr, 0,
      reinterpret_cast<__nv_bfloat16*>(kv_out.data_ptr()), kv_out.stride(0),
      swa_kv_cache.data_ptr<uint8_t>(), swa_kv_cache.stride(0),
      slot_mapping.data_ptr<int64_t>(), positions.data_ptr<int64_t>(),
      cos_sin_cache.data_ptr<float>(), (int)block_size,
      part.data_ptr<float>(), scratch_bf16, scratch_bf16 + 32768, cnt.data_ptr<int>() + 960,
  };
  if (M <= 8) launch_qchain<1, false, true>(p, st);
  else launch_qchain<2, false, true>(p, st);
}

void qchain_fused_split_rope_kv_op(
    at::Tensor const& x,
    at::Tensor const& w1, at::Tensor const& s1,
    at::Tensor const& q_norm_w, at::Tensor const& kv_norm_w,
    double eps,
    at::Tensor const& w2, at::Tensor const& s2,
    at::Tensor& q_out, at::Tensor& idx_out, at::Tensor& kv_out,
    at::Tensor& swa_kv_cache, at::Tensor const& slot_mapping,
    at::Tensor const& positions, at::Tensor const& cos_sin_cache,
    int64_t block_size,
    at::Tensor& part, at::Tensor& part4, at::Tensor& cnt) {
  const int M = (int)x.size(0);
  TORCH_CHECK(M >= 1 && M <= 16, "qchain_fused_split_rope_kv: M must be in 1..16");
  const at::cuda::OptionalCUDAGuard guard(x.device());
  auto st = at::cuda::getCurrentCUDAStream();
  __nv_bfloat16* scratch_bf16 = reinterpret_cast<__nv_bfloat16*>(part4.data_ptr<float>());
  QChainParams p{
      reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()), x.stride(0), M,
      reinterpret_cast<const uint4*>(w1.data_ptr()), reinterpret_cast<const uint8_t*>(s1.data_ptr()),
      reinterpret_cast<const __nv_bfloat16*>(q_norm_w.data_ptr()),
      reinterpret_cast<const __nv_bfloat16*>(kv_norm_w.data_ptr()),
      (float)eps,
      reinterpret_cast<const uint4*>(w2.data_ptr()), reinterpret_cast<const uint8_t*>(s2.data_ptr()),
      12288, 8192,
      reinterpret_cast<__nv_bfloat16*>(q_out.data_ptr()), q_out.stride(0),
      reinterpret_cast<__nv_bfloat16*>(idx_out.data_ptr()), idx_out.stride(0),
      reinterpret_cast<__nv_bfloat16*>(kv_out.data_ptr()), kv_out.stride(0),
      swa_kv_cache.data_ptr<uint8_t>(), swa_kv_cache.stride(0),
      slot_mapping.data_ptr<int64_t>(), positions.data_ptr<int64_t>(),
      cos_sin_cache.data_ptr<float>(), (int)block_size,
      part.data_ptr<float>(), scratch_bf16, scratch_bf16 + 32768, cnt.data_ptr<int>() + 960,
  };
  if (M <= 8) launch_qchain<1, true, true>(p, st);
  else launch_qchain<2, true, true>(p, st);
}

// =========================================================================
// 1B. WO_A + WO_B FUSION (TP=4: G=2, 4096->1024/grp -> 2048->5120, M<=32)
// =========================================================================
struct WoABParams {
  const __nv_bfloat16* x;   // [M, 2, 4096]
  int64_t sxm, sxg;
  int M;
  const uint4* wa;          // [2, 4096/16, 1024] Marlin 8-bit
  const uint8_t* sa;        // [2, 4096/32, 1024]
  const uint4* wb;          // [2048/16, 5120] Marlin 8-bit
  const uint8_t* sb;        // [2048/32, 5120]
  __nv_bfloat16* out;       // [M, 5120]
  int64_t ldo;
  float* part;              // sentinel-armed 0xFFFFFFFF scratch
  __nv_bfloat16* z_buf;     // [TOK, 2048] L2 scratch in part4
  int* cnt;                 // 2 zero-initialized ints: cnt[0]=done_woa, cnt[1]=done_exit
};

template <int TB, int W, int ST>
__global__ void __launch_bounds__(W * 32) woab_fused_kernel(const WoABParams p) {
  constexpr int GRID = 96;  // Stage 1: 2 groups * 16 tiles * S=3 = 96 CTAs; Stage 2: 80 tiles
  constexpr int S1 = 3;
  constexpr int TOK = TB * 8;
  extern __shared__ __align__(128) uint4 smem[];
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int bid = blockIdx.x;
  const int M = p.M;

  // Stage 1: wo_a (G=2, K=4096, N=1024/grp, S=3 -> 96 CTAs)
  const int cs = bid % S1;
  const int tile_g = bid / S1;
  const int grp = tile_g >> 4;
  const int tile = tile_g & 15;
  const uint4* wa_g = p.wa + (int64_t)grp * (4096 / 16) * 1024;
  const uint8_t* sa_g = p.sa + (int64_t)grp * (4096 / 32) * 1024;
  float* part_g = p.part + (int64_t)grp * 16 * (S1 - 1) * (TOK * 64);

  run_ksplit_tile<W, 1, ST, 1, S1, false, TB, false>(
      p.x + (int64_t)grp * p.sxg, p.sxm, M, wa_g, sa_g, 4096, 1024, 0,
      p.z_buf + grp * 1024, 2048, nullptr, 0, part_g, nullptr, nullptr, smem, cs, tile, lane, warp);

  if (cs == 0) {
    __threadfence();
    __syncthreads();
    if (tid == 0) red_rel_add_s32(&p.cnt[0], 1);
  }
  __syncthreads();

  // Stage 2: wo_b (K=2048, N=5120, 80 tiles, S=1) reading z_buf from L2 via cp.async.cg
  if (bid < 80) {
    if (tid == 0) {
      while (ld_acq_s32(&p.cnt[0]) < 32) {}
    }
    __syncthreads();
    run_ksplit_tile<W, 1, ST, 1, 1, false, TB, false>(
        p.z_buf, 2048, M, p.wb, p.sb, 2048, 5120, 0,
        p.out, p.ldo, nullptr, 0, p.part, nullptr, nullptr, smem, 0, bid, lane, warp);
  }

  // Clean reset of barrier counters
  __syncthreads();
  if (tid == 0) {
    if (atomicAdd(&p.cnt[1], 1) == GRID - 1) {
      st_release_s32(&p.cnt[0], 0);
      st_release_s32(&p.cnt[1], 0);
      __threadfence();
    }
  }
}

template <int TB, int W, int ST>
static void launch_woab(const WoABParams& p, cudaStream_t st) {
  constexpr int GRID = 96;
  constexpr int TOK = TB * 8;
  constexpr int SW = 132 + 32 * TB;
  constexpr int SM1 = W * ST * SW * 16;
  constexpr int SM2 = W * TOK * 68 * 4;
  constexpr int SMEM = SM1 > SM2 ? SM1 : SM2;
  auto kern = woab_fused_kernel<TB, W, ST>;
  static int occ = [&] {
    cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM);
    int n = 0;
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&n, kern, W * 32, SMEM);
    return n;
  }();
  const int sms = at::cuda::getCurrentDeviceProperties()->multiProcessorCount;
  TORCH_CHECK(occ > 0 && GRID <= occ * sms,
              "woab_fused: grid must be co-resident (occ=", occ, ", sms=", sms, ")");
  kern<<<GRID, W * 32, SMEM, st>>>(p);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void woab_fused_op(
    at::Tensor const& x,
    at::Tensor const& wa, at::Tensor const& sa,
    at::Tensor const& wb, at::Tensor const& sb,
    at::Tensor& out,
    at::Tensor& part, at::Tensor& part4, at::Tensor& cnt) {
  const int M = (int)x.size(0);
  TORCH_CHECK(M >= 1 && M <= 32 && x.size(1) == 2 && x.size(2) == 4096,
              "woab_fused: x must be [1..32, 2, 4096]");
  const at::cuda::OptionalCUDAGuard guard(x.device());
  auto st = at::cuda::getCurrentCUDAStream();
  WoABParams p{
      reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()), x.stride(0), x.stride(1), M,
      reinterpret_cast<const uint4*>(wa.data_ptr()), reinterpret_cast<const uint8_t*>(sa.data_ptr()),
      reinterpret_cast<const uint4*>(wb.data_ptr()), reinterpret_cast<const uint8_t*>(sb.data_ptr()),
      reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), out.stride(0),
      part.data_ptr<float>(),
      reinterpret_cast<__nv_bfloat16*>(part4.data_ptr<float>()),
      cnt.data_ptr<int>() + 964,
  };
  if (M <= 8) launch_woab<1, 8, 3>(p, st);
  else if (M <= 16) launch_woab<2, 4, 3>(p, st);
  else launch_woab<4, 4, 3>(p, st);
}

// =========================================================================
// 2. FAST L2-STREAMING MARKOV GEMV + BLOCKMAX (R = 256, B = 1..8)
// =========================================================================

__device__ __forceinline__ int32_t monotone_bits(float val) {
  if (isnan(val)) return 0x7FC00000;
  int32_t bits = __float_as_int(val);
  if (bits < 0) bits ^= 0x7FFFFFFF;
  return bits;
}

__device__ __forceinline__ uint4 ld_ca_v4(const void* ptr) {
  uint4 v;
  asm volatile("ld.global.ca.v4.u32 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(ptr));
  return v;
}

template <int B_MAX>
__global__ void __launch_bounds__(256) markov_gemv_blockmax_kernel(
    const int64_t* __restrict__ prev_ptr,
    const __nv_bfloat16* __restrict__ w1_ptr,
    const __nv_bfloat16* __restrict__ w2_ptr,
    const __nv_bfloat16* __restrict__ base_ptr,
    int64_t* __restrict__ part_ptr,
    int64_t stride_w1_v,
    int64_t stride_w2_n,
    int64_t stride_base_b,
    int64_t stride_base_s,
    int step,
    int num_valid,
    int shard_width,
    int B) {
  constexpr int WARPS = 8;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int bid = blockIdx.x;
  const int nblk = gridDim.x;

  float ef[B_MAX][8];
  const __nv_bfloat16* base_b[B_MAX];
  int64_t best[B_MAX];
#pragma unroll
  for (int b = 0; b < B_MAX; b++) {
    best[b] = INT64_MIN;
    if (b < B) {
      int64_t tok = prev_ptr[b];
      uint4 ev = *reinterpret_cast<const uint4*>(w1_ptr + tok * stride_w1_v + 8 * lane);
      const uint32_t eu[4] = {ev.x, ev.y, ev.z, ev.w};
#pragma unroll
      for (int i = 0; i < 4; i++) {
        float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&eu[i]));
        ef[b][2 * i] = f.x;
        ef[b][2 * i + 1] = f.y;
      }
      base_b[b] = base_ptr + (int64_t)b * stride_base_b + (int64_t)step * stride_base_s;
    }
  }

  const int rows_per_cta = (shard_width + nblk - 1) / nblk;
  const int row_lo = bid * rows_per_cta;
  const int row_hi = min(row_lo + rows_per_cta, shard_width);

  int n = row_lo + warp;
  if constexpr (B_MAX == 1) {
    for (; n + 3 * WARPS < row_hi; n += 4 * WARPS) {
      const uint4 wv0 = ld_ca_v4(w2_ptr + (int64_t)n * stride_w2_n + 8 * lane);
      const uint4 wv1 = ld_ca_v4(w2_ptr + (int64_t)(n + WARPS) * stride_w2_n + 8 * lane);
      const uint4 wv2 = ld_ca_v4(w2_ptr + (int64_t)(n + 2 * WARPS) * stride_w2_n + 8 * lane);
      const uint4 wv3 = ld_ca_v4(w2_ptr + (int64_t)(n + 3 * WARPS) * stride_w2_n + 8 * lane);
      float a[4] = {0.f, 0.f, 0.f, 0.f};
      const uint4 wvs[4] = {wv0, wv1, wv2, wv3};
#pragma unroll
      for (int k = 0; k < 4; k++) {
        const uint32_t u[4] = {wvs[k].x, wvs[k].y, wvs[k].z, wvs[k].w};
#pragma unroll
        for (int i = 0; i < 4; i++) {
          float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u[i]));
          a[k] = fmaf(f.x, ef[0][2 * i], a[k]);
          a[k] = fmaf(f.y, ef[0][2 * i + 1], a[k]);
        }
      }
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
#pragma unroll
        for (int k = 0; k < 4; k++) a[k] += __shfl_xor_sync(0xffffffff, a[k], off);
      }
      if (lane == 0) {
#pragma unroll
        for (int k = 0; k < 4; k++) {
          const int nk = n + k * WARPS;
          float prod = __bfloat162float(__float2bfloat16_rn(a[k]));
          float bv = __bfloat162float(__ldg(base_b[0] + nk));
          float val = (nk < num_valid) ? __bfloat162float(__float2bfloat16_rn(prod + bv)) : -INFINITY;
          int64_t pk = (int64_t(monotone_bits(val)) << 32) | int64_t(0x7FFFFFFF - nk);
          if (pk > best[0]) best[0] = pk;
        }
      }
    }
  }
  for (; n + WARPS < row_hi; n += 2 * WARPS) {
    const uint4 wv0 = ld_ca_v4(w2_ptr + (int64_t)n * stride_w2_n + 8 * lane);
    const uint4 wv1 = ld_ca_v4(w2_ptr + (int64_t)(n + WARPS) * stride_w2_n + 8 * lane);

    const uint32_t u0[4] = {wv0.x, wv0.y, wv0.z, wv0.w};
    const uint32_t u1[4] = {wv1.x, wv1.y, wv1.z, wv1.w};
    float wf0[8], wf1[8];
#pragma unroll
    for (int i = 0; i < 4; i++) {
      float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u0[i]));
      float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u1[i]));
      wf0[2 * i] = f0.x; wf0[2 * i + 1] = f0.y;
      wf1[2 * i] = f1.x; wf1[2 * i + 1] = f1.y;
    }
#pragma unroll
    for (int b = 0; b < B_MAX; b++) {
      if (b < B) {
        float a0 = 0.0f, a1 = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; i++) {
          a0 = fmaf(wf0[i], ef[b][i], a0);
          a1 = fmaf(wf1[i], ef[b][i], a1);
        }
        a0 += __shfl_xor_sync(0xffffffff, a0, 16);
        a1 += __shfl_xor_sync(0xffffffff, a1, 16);
        a0 += __shfl_xor_sync(0xffffffff, a0, 8);
        a1 += __shfl_xor_sync(0xffffffff, a1, 8);
        a0 += __shfl_xor_sync(0xffffffff, a0, 4);
        a1 += __shfl_xor_sync(0xffffffff, a1, 4);
        a0 += __shfl_xor_sync(0xffffffff, a0, 2);
        a1 += __shfl_xor_sync(0xffffffff, a1, 2);
        a0 += __shfl_xor_sync(0xffffffff, a0, 1);
        a1 += __shfl_xor_sync(0xffffffff, a1, 1);
        if (lane == 0) {
          {
            float prod = __bfloat162float(__float2bfloat16_rn(a0));
            float bv = __bfloat162float(__ldg(base_b[b] + n));
            float val = (n < num_valid) ? __bfloat162float(__float2bfloat16_rn(prod + bv)) : -INFINITY;
            int64_t pk = (int64_t(monotone_bits(val)) << 32) | int64_t(0x7FFFFFFF - n);
            if (pk > best[b]) best[b] = pk;
          }
          {
            const int n1 = n + WARPS;
            float prod = __bfloat162float(__float2bfloat16_rn(a1));
            float bv = __bfloat162float(__ldg(base_b[b] + n1));
            float val = (n1 < num_valid) ? __bfloat162float(__float2bfloat16_rn(prod + bv)) : -INFINITY;
            int64_t pk = (int64_t(monotone_bits(val)) << 32) | int64_t(0x7FFFFFFF - n1);
            if (pk > best[b]) best[b] = pk;
          }
        }
      }
    }
  }
  for (; n < row_hi; n += WARPS) {
    const uint4 wv0 = ld_ca_v4(w2_ptr + (int64_t)n * stride_w2_n + 8 * lane);
    const uint32_t u0[4] = {wv0.x, wv0.y, wv0.z, wv0.w};
    float wf0[8];
#pragma unroll
    for (int i = 0; i < 4; i++) {
      float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u0[i]));
      wf0[2 * i] = f0.x; wf0[2 * i + 1] = f0.y;
    }
#pragma unroll
    for (int b = 0; b < B_MAX; b++) {
      if (b < B) {
        float a0 = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; i++) a0 = fmaf(wf0[i], ef[b][i], a0);
        a0 += __shfl_xor_sync(0xffffffff, a0, 16);
        a0 += __shfl_xor_sync(0xffffffff, a0, 8);
        a0 += __shfl_xor_sync(0xffffffff, a0, 4);
        a0 += __shfl_xor_sync(0xffffffff, a0, 2);
        a0 += __shfl_xor_sync(0xffffffff, a0, 1);
        if (lane == 0) {
          float prod = __bfloat162float(__float2bfloat16_rn(a0));
          float bv = __bfloat162float(__ldg(base_b[b] + n));
          float val = (n < num_valid) ? __bfloat162float(__float2bfloat16_rn(prod + bv)) : -INFINITY;
          int64_t pk = (int64_t(monotone_bits(val)) << 32) | int64_t(0x7FFFFFFF - n);
          if (pk > best[b]) best[b] = pk;
        }
      }
    }
  }

  __shared__ int64_t smem_best[B_MAX][WARPS];
  if (lane == 0) {
#pragma unroll
    for (int b = 0; b < B_MAX; b++) {
      if (b < B) smem_best[b][warp] = best[b];
    }
  }
  __syncthreads();
  if (tid < B) {
    int64_t m = smem_best[tid][0];
#pragma unroll
    for (int w = 1; w < WARPS; w++) {
      if (smem_best[tid][w] > m) m = smem_best[tid][w];
    }
    part_ptr[(int64_t)tid * nblk + bid] = m;
  }
}

void markov_gemv_blockmax_op(
    at::Tensor const& prev,
    at::Tensor const& w1,
    at::Tensor const& w2,
    at::Tensor const& base,
    at::Tensor& part,
    int64_t step,
    int64_t num_valid) {
  const int B = (int)prev.size(0);
  const int shard_width = (int)w2.size(0);
  const int R = (int)w2.size(1);
  const int nblk = (int)part.size(1);
  TORCH_CHECK(R == 256 && B >= 1 && B <= 8, "markov_gemv_blockmax: R==256 and 1<=B<=8");
  const at::cuda::OptionalCUDAGuard guard(w2.device());
  auto st = at::cuda::getCurrentCUDAStream();
  const auto* prev_p = prev.data_ptr<int64_t>();
  const auto* w1_p = reinterpret_cast<const __nv_bfloat16*>(w1.data_ptr());
  const auto* w2_p = reinterpret_cast<const __nv_bfloat16*>(w2.data_ptr());
  const auto* base_p = reinterpret_cast<const __nv_bfloat16*>(base.data_ptr());
  auto* part_p = part.data_ptr<int64_t>();
  if (B == 1) {
    markov_gemv_blockmax_kernel<1><<<nblk, 256, 0, st>>>(
        prev_p, w1_p, w2_p, base_p, part_p,
        w1.stride(0), w2.stride(0), base.stride(0), base.stride(1),
        (int)step, (int)num_valid, shard_width, B);
  } else if (B <= 2) {
    markov_gemv_blockmax_kernel<2><<<nblk, 256, 0, st>>>(
        prev_p, w1_p, w2_p, base_p, part_p,
        w1.stride(0), w2.stride(0), base.stride(0), base.stride(1),
        (int)step, (int)num_valid, shard_width, B);
  } else if (B <= 4) {
    markov_gemv_blockmax_kernel<4><<<nblk, 256, 0, st>>>(
        prev_p, w1_p, w2_p, base_p, part_p,
        w1.stride(0), w2.stride(0), base.stride(0), base.stride(1),
        (int)step, (int)num_valid, shard_width, B);
  } else {
    markov_gemv_blockmax_kernel<8><<<nblk, 256, 0, st>>>(
        prev_p, w1_p, w2_p, base_p, part_p,
        w1.stride(0), w2.stride(0), base.stride(0), base.stride(1),
        (int)step, (int)num_valid, shard_width, B);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// =========================================================================
// 3. THIN-M BF16 LM HEAD GEMV: [M, K] @ [N, K]^T (M <= 8, K % 32 == 0, N % 64 == 0)
// =========================================================================
template <int W, int ST>
__global__ void __launch_bounds__(W * 32) bf16_gemv_lmhead_kernel(
    const __nv_bfloat16* __restrict__ x, int64_t ldx, int M,
    const __nv_bfloat16* __restrict__ w, int64_t ldw, int K, int N,
    __nv_bfloat16* __restrict__ out, int64_t ldo) {
  constexpr int SW = 256 + 32;
  constexpr int OFF_X = 256;
  extern __shared__ __align__(128) uint4 smem[];
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int g = lane >> 2, c4 = lane & 3;
  const int tile_n = blockIdx.x * 64;

  const int total_k32 = K >> 5;
  const int k0 = (warp * total_k32) / W;
  const int k1 = ((warp + 1) * total_k32) / W;
  int l_left = k1 - k0;

  uint4* const wring = smem + warp * ST * SW;
  const uint32_t ring = (uint32_t)__cvta_generic_to_shared(wring);

  const uint32_t d_row_sw = (g * 4 + (c4 ^ ((g >> 1) & 3))) * 16;
  const int xb_n = (g < M) ? 16 : 0;
  const __nv_bfloat16* l_px = x + (int64_t)(g < M ? g : 0) * ldx + k0 * 32 + c4 * 8;
  const __nv_bfloat16* l_pw = w + (int64_t)(tile_n + g) * ldw + k0 * 32 + c4 * 8;

  const int r16 = lane & 15;
  const int kh = lane >> 4;
  const uint32_t r_w_lo = (r16 * 4 + (kh ^ ((r16 >> 1) & 3))) * 16;
  const uint32_t r_w_hi = (r16 * 4 + ((kh + 2) ^ ((r16 >> 1) & 3))) * 16;
  const int r8 = lane & 7;
  const int xh = (lane >> 3) & 1;
  const uint32_t r_x_lo = (OFF_X + r8 * 4 + (xh ^ ((r8 >> 1) & 3))) * 16;
  const uint32_t r_x_hi = (OFF_X + r8 * 4 + ((xh + 2) ^ ((r8 >> 1) & 3))) * 16;

  auto issue = [&](int slot) {
    if (l_left > 0) {
      const uint32_t dst = ring + slot * SW * 16;
#pragma unroll
      for (int grp = 0; grp < 8; grp++) {
        cp16(dst + grp * 512 + d_row_sw, l_pw + (int64_t)(grp * 8) * ldw);
      }
      cp16z(dst + OFF_X * 16 + d_row_sw, l_px, xb_n);
      l_left--;
      l_pw += 32;
      l_px += 32;
    }
    cp_commit();
  };
#pragma unroll
  for (int s = 0; s < ST - 1; s++) issue(s);

  float acc[4][4];
#pragma unroll
  for (int j = 0; j < 4; j++)
#pragma unroll
    for (int v = 0; v < 4; v++) acc[j][v] = 0.0f;

  int n = k1 - k0;
  while (n > 0) {
#pragma unroll
    for (int s = 0; s < ST; s++) {
      if (n > 0) {
        cp_wait<ST - 2>();
        __syncwarp();
        issue((s + ST - 1) % ST);
        const uint32_t st = ring + s * SW * 16;
        uint32_t bx0[2], bx1[2];
        ldsm2(st + r_x_lo, bx0);
        ldsm2(st + r_x_hi, bx1);
#pragma unroll
        for (int jj = 0; jj < 4; jj++) {
          uint32_t aw0[4], aw1[4];
          ldsm4(st + jj * 1024 + r_w_lo, aw0);
          ldsm4(st + jj * 1024 + r_w_hi, aw1);
          mma_bf16(acc[jj], aw0[0], aw0[1], aw0[2], aw0[3], bx0[0], bx0[1]);
          mma_bf16(acc[jj], aw1[0], aw1[1], aw1[2], aw1[3], bx1[0], bx1[1]);
        }
        n--;
      }
    }
  }
  cp_wait<0>();
  __syncthreads();

  float* tw = reinterpret_cast<float*>(smem) + warp * 8 * 68;
#pragma unroll
  for (int jj = 0; jj < 4; jj++)
#pragma unroll
    for (int v = 0; v < 4; v++) {
      const int col = 16 * jj + 8 * (v >> 1) + g;
      const int tok = 2 * c4 + (v & 1);
      tw[tok * 68 + col] = acc[jj][v];
    }
  __syncthreads();

  float* base_s = reinterpret_cast<float*>(smem);
  for (int row = warp; row < M; row += W) {
    float2 sum = *reinterpret_cast<const float2*>(base_s + row * 68 + 2 * lane);
#pragma unroll
    for (int w_i = 1; w_i < W; w_i++) {
      float2 v = *reinterpret_cast<const float2*>(base_s + (w_i * 8 + row) * 68 + 2 * lane);
      sum.x += v.x;
      sum.y += v.y;
    }
    *reinterpret_cast<__nv_bfloat162*>(out + (int64_t)row * ldo + tile_n + 2 * lane) =
        __floats2bfloat162_rn(sum.x, sum.y);
  }
}

void bf16_gemv_lmhead_op(
    at::Tensor const& x,
    at::Tensor const& w,
    at::Tensor& out) {
  const int M = (int)x.size(0);
  const int K = (int)x.size(1);
  const int N = (int)w.size(0);
  TORCH_CHECK(M >= 1 && M <= 8 && (K % 32 == 0) && (N % 64 == 0), "bf16_gemv_lmhead: shape");
  const at::cuda::OptionalCUDAGuard guard(x.device());
  auto st = at::cuda::getCurrentCUDAStream();
  constexpr int W = 4, ST = 3;
  constexpr int SMEM = W * ST * (256 + 32) * 16;
  auto kern = bf16_gemv_lmhead_kernel<W, ST>;
  static bool init = [&] {
    cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM);
    return true;
  }();
  (void)init;
  kern<<<N / 64, W * 32, SMEM, st>>>(
      reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()), x.stride(0), M,
      reinterpret_cast<const __nv_bfloat16*>(w.data_ptr()), w.stride(0), K, N,
      reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), out.stride(0));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// =========================================================================
// 4. FUSED 3-LAYER DSPARK CONTEXT KV RMSNORM + ROPE + MXFP8 PAGED INSERT
// =========================================================================
struct CtxKv3LParams {
  const __nv_bfloat16* all_kv;  // [T, 3, 512] contiguous (stride_t = 1536, stride_l = 512)
  const __nv_bfloat16* w[3];
  uint8_t* cache[3];
  int64_t blk_stride[3];
  const int64_t* slot[3];
  int slot_len[3];
  const int64_t* positions;
  const float* cos_sin_cache;
  float eps;
  int block_size;
};

__global__ void __launch_bounds__(128) dspark_ctx_kv_norm_rope_insert_3l_kernel(const CtxKv3LParams p) {
  const int m = blockIdx.x;
  const int l = blockIdx.y;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  if (p.slot[l] == nullptr || m >= p.slot_len[l]) return;
  const int64_t sl = p.slot[l][m];
  if (sl < 0) return;

  __shared__ float smem_wsum[8];
  __shared__ __nv_bfloat16 smem_kv[512];

  const __nv_bfloat16* in_row = p.all_kv + (int64_t)m * 1536 + (int64_t)l * 512;
  exact_rmsnorm_row_4w<512>(in_row, p.w[l], smem_kv, p.eps, smem_wsum, tid, lane, warp);
  __syncthreads();
  kv_rope_mxfp8_insert_4w(smem_kv, p.cache[l], p.blk_stride[l], sl, p.positions[m],
                          p.cos_sin_cache, p.block_size, warp, lane);
}

void dspark_ctx_kv_norm_rope_insert_3l_op(
    at::Tensor const& all_kv,
    at::Tensor const& w0, at::Tensor const& w1, at::Tensor const& w2,
    at::Tensor& c0, at::Tensor& c1, at::Tensor& c2,
    at::Tensor const& s0, at::Tensor const& s1, at::Tensor const& s2,
    at::Tensor const& positions, at::Tensor const& cos_sin_cache,
    double eps, int64_t block_size) {
  const int T = (int)all_kv.size(0);
  if (T == 0) return;
  TORCH_CHECK(all_kv.is_contiguous() && all_kv.numel() == (int64_t)T * 1536, "all_kv [T, 3, 512]");
  const at::cuda::OptionalCUDAGuard guard(all_kv.device());
  auto st = at::cuda::getCurrentCUDAStream();
  CtxKv3LParams p;
  p.all_kv = reinterpret_cast<const __nv_bfloat16*>(all_kv.data_ptr());
  p.w[0] = reinterpret_cast<const __nv_bfloat16*>(w0.data_ptr());
  p.w[1] = reinterpret_cast<const __nv_bfloat16*>(w1.data_ptr());
  p.w[2] = reinterpret_cast<const __nv_bfloat16*>(w2.data_ptr());
  p.cache[0] = c0.data_ptr<uint8_t>(); p.blk_stride[0] = c0.stride(0);
  p.cache[1] = c1.data_ptr<uint8_t>(); p.blk_stride[1] = c1.stride(0);
  p.cache[2] = c2.data_ptr<uint8_t>(); p.blk_stride[2] = c2.stride(0);
  p.slot[0] = s0.data_ptr<int64_t>(); p.slot_len[0] = (int)s0.size(0);
  p.slot[1] = s1.data_ptr<int64_t>(); p.slot_len[1] = (int)s1.size(0);
  p.slot[2] = s2.data_ptr<int64_t>(); p.slot_len[2] = (int)s2.size(0);
  p.positions = positions.data_ptr<int64_t>();
  p.cos_sin_cache = cos_sin_cache.data_ptr<float>();
  p.eps = (float)eps;
  p.block_size = (int)block_size;
  dim3 grid(T, 3);
  dspark_ctx_kv_norm_rope_insert_3l_kernel<<<grid, 128, 0, st>>>(p);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace kopt

TORCH_LIBRARY(_dsv41_kopt, m) {
  m.def("qchain_fused(Tensor x, Tensor w1, Tensor s1, Tensor q_norm_w, Tensor kv_norm_w, float eps, Tensor w2, Tensor s2, Tensor(q!) q_out, Tensor(k!) kv_out, Tensor(p!) part, Tensor(p4!) part4, Tensor(c!) cnt) -> ()");
  m.def("qchain_fused_split(Tensor x, Tensor w1, Tensor s1, Tensor q_norm_w, Tensor kv_norm_w, float eps, Tensor w2, Tensor s2, Tensor(q!) q_out, Tensor(i!) idx_out, Tensor(k!) kv_out, Tensor(p!) part, Tensor(p4!) part4, Tensor(c!) cnt) -> ()");
  m.def("qchain_fused_rope_kv(Tensor x, Tensor w1, Tensor s1, Tensor q_norm_w, Tensor kv_norm_w, float eps, Tensor w2, Tensor s2, Tensor(q!) q_out, Tensor(k!) kv_out, Tensor(kv!) swa_kv_cache, Tensor slot_mapping, Tensor positions, Tensor cos_sin_cache, int block_size, Tensor(p!) part, Tensor(p4!) part4, Tensor(c!) cnt) -> ()");
  m.def("qchain_fused_split_rope_kv(Tensor x, Tensor w1, Tensor s1, Tensor q_norm_w, Tensor kv_norm_w, float eps, Tensor w2, Tensor s2, Tensor(q!) q_out, Tensor(i!) idx_out, Tensor(k!) kv_out, Tensor(kv!) swa_kv_cache, Tensor slot_mapping, Tensor positions, Tensor cos_sin_cache, int block_size, Tensor(p!) part, Tensor(p4!) part4, Tensor(c!) cnt) -> ()");
  m.def("woab_fused(Tensor x, Tensor wa, Tensor sa, Tensor wb, Tensor sb, Tensor(o!) out, Tensor(p!) part, Tensor(p4!) part4, Tensor(c!) cnt) -> ()");
  m.def("markov_gemv_blockmax(Tensor prev, Tensor w1, Tensor w2, Tensor base, Tensor(p!) part, int step, int num_valid) -> ()");
  m.def("bf16_gemv_lmhead(Tensor x, Tensor w, Tensor(o!) out) -> ()");
  m.def("dspark_ctx_kv_norm_rope_insert_3l(Tensor all_kv, Tensor w0, Tensor w1, Tensor w2, Tensor(c0!) c0, Tensor(c1!) c1, Tensor(c2!) c2, Tensor s0, Tensor s1, Tensor s2, Tensor positions, Tensor cos_sin_cache, float eps, int block_size) -> ()");
}
TORCH_LIBRARY_IMPL(_dsv41_kopt, CUDA, m) {
  m.impl("qchain_fused", &kopt::qchain_fused_op);
  m.impl("qchain_fused_split", &kopt::qchain_fused_split_op);
  m.impl("qchain_fused_rope_kv", &kopt::qchain_fused_rope_kv_op);
  m.impl("qchain_fused_split_rope_kv", &kopt::qchain_fused_split_rope_kv_op);
  m.impl("woab_fused", &kopt::woab_fused_op);
  m.impl("markov_gemv_blockmax", &kopt::markov_gemv_blockmax_op);
  m.impl("bf16_gemv_lmhead", &kopt::bf16_gemv_lmhead_op);
  m.impl("dspark_ctx_kv_norm_rope_insert_3l", &kopt::dspark_ctx_kv_norm_rope_insert_3l_op);
}
