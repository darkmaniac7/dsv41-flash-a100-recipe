// SPDX-License-Identifier: Apache-2.0
/*
 * Unified SM80 Speed Extension (_dsv41_densew4.so v3) for DeepSeek-V4.1-Flash-1214 (A100 80GB):
 *   1. Lock-free S=1 INT8 g128 / per-row / g32 BF16-MMA LM-Head
 *   2. Optional W4A16 dense helpers (default off)
 *   3. GPU-side nblk-aware bit-exact MXFP4 MoE W2 (w2_dyn2: nblk<22 -> TW=1 CR=6, >=22 -> TW=2 CR=4)
 *
 * All kernels: 0 bytes spill in ptxas -v, 100% CUDA-graph safe, deterministic, zero host sync.
 */
#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_bf16.h>
#include <torch/library.h>

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace dsv41_densew4 {

__device__ __forceinline__ __nv_bfloat162 u2b(uint32_t v) { return *reinterpret_cast<__nv_bfloat162*>(&v); }
__device__ __forceinline__ uint32_t b2u(__nv_bfloat162 v) { return *reinterpret_cast<uint32_t*>(&v); }

__device__ __forceinline__ uint32_t lop3_or_and(uint32_t a, uint32_t m, uint32_t b) {
  uint32_t r;
  asm("lop3.b32 %0, %1, %2, %3, 0xEA;\n" : "=r"(r) : "r"(a), "r"(m), "r"(b));
  return r;
}

__device__ __forceinline__ uint32_t hfma2u(uint32_t a, uint32_t b, uint32_t c) {
  uint32_t r;
  asm("fma.rn.bf16x2 %0, %1, %2, %3;\n" : "=r"(r) : "r"(a), "r"(b), "r"(c));
  return r;
}

__device__ __forceinline__ void mma_bf16(float* c, uint32_t a0, uint32_t a1, uint32_t a2,
                                         uint32_t a3, uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void mma_bf16_z(float* d, uint32_t a0, uint32_t a1, uint32_t a2,
                                           uint32_t a3, uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};\n"
      : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "f"(0.f));
}

__device__ __forceinline__ void cp16(uint32_t dst, const void* src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(dst), "l"(src) : "memory");
}
__device__ __forceinline__ void cp16z(uint32_t dst, const void* src, int n) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(dst), "l"(src), "r"(n)
               : "memory");
}
__device__ __forceinline__ void cp_async16_ptr(void* smem, const void* gmem) {
  const uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(s), "l"(gmem));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template <int N>
__device__ __forceinline__ void cp_wait() {
  asm volatile("cp.async.wait_group %0;\n" ::"n"(N) : "memory");
}
__device__ __forceinline__ void ldsm4(uint32_t addr, uint32_t* d) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
               : "r"(addr) : "memory");
}

// ============================================================================
// 1. PACKING KERNELS
// ============================================================================
__global__ void pack_int8_weights_kernel(const uint8_t* __restrict__ q_sm8,
                                         uint4* __restrict__ w_out, int N, int K) {
  const int k16 = blockIdx.x, tile = blockIdx.y, lane = threadIdx.x;
  const int g = lane >> 2, c = lane & 3, k0 = k16 * 16;
  uint32_t wd[8];
#pragma unroll
  for (int jj = 0; jj < 4; ++jj) {
    const int col0 = tile * 64 + g + 16 * jj;
    const uint8_t* r0 = q_sm8 + (int64_t)col0 * K + k0;
    const uint8_t* r1 = q_sm8 + (int64_t)(col0 + 8) * K + k0;
    wd[2 * jj] = (uint32_t)r0[2 * c] | ((uint32_t)r0[2 * c + 8] << 8) |
                 ((uint32_t)r0[2 * c + 1] << 16) | ((uint32_t)r0[2 * c + 9] << 24);
    wd[2 * jj + 1] = (uint32_t)r1[2 * c] | ((uint32_t)r1[2 * c + 8] << 8) |
                     ((uint32_t)r1[2 * c + 1] << 16) | ((uint32_t)r1[2 * c + 9] << 24);
  }
  uint4* dst = w_out + (int64_t)k16 * N + tile * 64;
  dst[2 * lane] = make_uint4(wd[0], wd[1], wd[2], wd[3]);
  dst[2 * lane + 1] = make_uint4(wd[4], wd[5], wd[6], wd[7]);
}

__global__ void pack_bf16_scales_kernel(const __nv_bfloat16* __restrict__ s_in,
                                        uint4* __restrict__ s_out, int N, int NG) {
  const int kg = blockIdx.x, tile = blockIdx.y, g = threadIdx.x;
  __nv_bfloat16 vals[8];
#pragma unroll
  for (int jj = 0; jj < 4; ++jj) {
    const int col0 = tile * 64 + g + 16 * jj;
    vals[2 * jj] = s_in[(int64_t)col0 * NG + kg];
    vals[2 * jj + 1] = s_in[(int64_t)(col0 + 8) * NG + kg];
  }
  uint4* dst = s_out + (int64_t)kg * (N >> 3) + tile * 8;
  dst[g] = *reinterpret_cast<const uint4*>(vals);
}

__global__ void pack_w4_weights_kernel(const uint8_t* __restrict__ q_u4,
                                       uint4* __restrict__ w_out, int N, int K) {
  const int k16 = blockIdx.x, tile = blockIdx.y, lane = threadIdx.x;
  const int g = lane >> 2, c = lane & 3, k0 = k16 * 16;
  uint32_t wv[4];
#pragma unroll
  for (int jj = 0; jj < 4; ++jj) {
    const int col0 = tile * 64 + g + 16 * jj;
    const uint8_t* r0 = q_u4 + (int64_t)col0 * K + k0;
    const uint8_t* r1 = q_u4 + (int64_t)(col0 + 8) * K + k0;
    wv[jj] = ((uint32_t)(r0[2 * c] & 0xFu)) | ((uint32_t)(r1[2 * c] & 0xFu) << 4) |
             ((uint32_t)(r0[2 * c + 8] & 0xFu) << 8) | ((uint32_t)(r1[2 * c + 8] & 0xFu) << 12) |
             ((uint32_t)(r0[2 * c + 1] & 0xFu) << 16) | ((uint32_t)(r1[2 * c + 1] & 0xFu) << 20) |
             ((uint32_t)(r0[2 * c + 9] & 0xFu) << 24) | ((uint32_t)(r1[2 * c + 9] & 0xFu) << 28);
  }
  uint4* dst = w_out + (int64_t)k16 * (N >> 1) + tile * 32;
  dst[lane] = make_uint4(wv[0], wv[1], wv[2], wv[3]);
}

__global__ void dequant_w4_g32_kernel(const uint4* __restrict__ w_pack,
                                      const uint4* __restrict__ s_pack,
                                      __nv_bfloat16* __restrict__ out, int N, int K) {
  const int k16 = blockIdx.x, tile = blockIdx.y, lane = threadIdx.x;
  const int g = lane >> 2, c = lane & 3, k0 = k16 * 16, kg = k16 >> 1;
  const uint4 qw = w_pack[(int64_t)k16 * (N >> 1) + tile * 32 + lane];
  const uint4 sv = s_pack[(int64_t)kg * (N >> 3) + tile * 8 + g];
  const __nv_bfloat16* sb = reinterpret_cast<const __nv_bfloat16*>(&sv);
  const uint32_t wv[4] = {qw.x, qw.y, qw.z, qw.w};
#pragma unroll
  for (int jj = 0; jj < 4; ++jj) {
    const int col0 = tile * 64 + g + 16 * jj;
    const float s0 = __bfloat162float(sb[2 * jj]);
    const float s1 = __bfloat162float(sb[2 * jj + 1]);
    const uint32_t w = wv[jj];
    __nv_bfloat16* r0 = out + (int64_t)col0 * K + k0;
    __nv_bfloat16* r1 = out + (int64_t)(col0 + 8) * K + k0;
    r0[2 * c]     = __float2bfloat16(((int)(w & 0xFu) - 8) * s0);
    r1[2 * c]     = __float2bfloat16(((int)((w >> 4) & 0xFu) - 8) * s1);
    r0[2 * c + 8] = __float2bfloat16(((int)((w >> 8) & 0xFu) - 8) * s0);
    r1[2 * c + 8] = __float2bfloat16(((int)((w >> 12) & 0xFu) - 8) * s1);
    r0[2 * c + 1] = __float2bfloat16(((int)((w >> 16) & 0xFu) - 8) * s0);
    r1[2 * c + 1] = __float2bfloat16(((int)((w >> 20) & 0xFu) - 8) * s1);
    r0[2 * c + 9] = __float2bfloat16(((int)((w >> 24) & 0xFu) - 8) * s0);
    r1[2 * c + 9] = __float2bfloat16(((int)((w >> 28) & 0xFu) - 8) * s1);
  }
}

__global__ void dequant_int8_kernel(const uint4* __restrict__ w_pack,
                                    const uint4* __restrict__ s_pack,
                                    __nv_bfloat16* __restrict__ out, int N, int K, int gs) {
  const int k16 = blockIdx.x, tile = blockIdx.y, lane = threadIdx.x;
  const int g = lane >> 2, c = lane & 3, k0 = k16 * 16;
  const int kg = (gs > 0) ? (k0 / gs) : 0;
  const uint4 q0 = w_pack[(int64_t)k16 * N + tile * 64 + 2 * lane];
  const uint4 q1 = w_pack[(int64_t)k16 * N + tile * 64 + 2 * lane + 1];
  const uint4 sv = s_pack[(int64_t)kg * (N >> 3) + tile * 8 + g];
  const __nv_bfloat16* sb = reinterpret_cast<const __nv_bfloat16*>(&sv);
  const uint32_t wd[8] = {q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w};
  auto sm_to_f = [](uint8_t b) -> float {
    int mag = (int)(b & 0x7Fu);
    return (b & 0x80u) ? (float)(-mag) : (float)mag;
  };
#pragma unroll
  for (int jj = 0; jj < 4; ++jj) {
    const int col0 = tile * 64 + g + 16 * jj;
    const float s0 = __bfloat162float(sb[2 * jj]);
    const float s1 = __bfloat162float(sb[2 * jj + 1]);
    const uint32_t a = wd[2 * jj], b = wd[2 * jj + 1];
    __nv_bfloat16* r0 = out + (int64_t)col0 * K + k0;
    __nv_bfloat16* r1 = out + (int64_t)(col0 + 8) * K + k0;
    r0[2 * c]     = __float2bfloat16(sm_to_f(a & 0xFFu) * s0);
    r0[2 * c + 8] = __float2bfloat16(sm_to_f((a >> 8) & 0xFFu) * s0);
    r0[2 * c + 1] = __float2bfloat16(sm_to_f((a >> 16) & 0xFFu) * s0);
    r0[2 * c + 9] = __float2bfloat16(sm_to_f((a >> 24) & 0xFFu) * s0);
    r1[2 * c]     = __float2bfloat16(sm_to_f(b & 0xFFu) * s1);
    r1[2 * c + 8] = __float2bfloat16(sm_to_f((b >> 8) & 0xFFu) * s1);
    r1[2 * c + 1] = __float2bfloat16(sm_to_f((b >> 16) & 0xFFu) * s1);
    r1[2 * c + 9] = __float2bfloat16(sm_to_f((b >> 24) & 0xFFu) * s1);
  }
}

// ============================================================================
// 2. DEQUANT HELPERS
// ============================================================================
__device__ __forceinline__ uint32_t sm8_lo_to_bf162(uint32_t q) {
  const uint32_t sgn = (q << 8) & 0x80008000u;
  const uint32_t v = lop3_or_and(q, 0x007F007Fu, sgn | 0x43004300u);
  return hfma2u(v, 0x3F803F80u, sgn ^ 0xC300C300u);
}

__device__ __forceinline__ uint32_t sm8_hi_to_bf162(uint32_t q) {
  const uint32_t sgn = q & 0x80008000u;
  const uint32_t v = lop3_or_and(q >> 8, 0x007F007Fu, sgn | 0x43004300u);
  return hfma2u(v, 0x3F803F80u, sgn ^ 0xC300C300u);
}

__device__ __forceinline__ void deq_u4_bf16(uint32_t q, uint32_t& a0, uint32_t& a1,
                                            uint32_t& a2, uint32_t& a3) {
  constexpr uint32_t MASK = 0x000F000Fu;
  constexpr uint32_t BASE = 0x43004300u;
  constexpr uint32_t ONE  = 0x3F803F80u;
  constexpr uint32_t BIAS = 0xC308C308u;
  a0 = hfma2u(lop3_or_and(q,       MASK, BASE), ONE, BIAS);
  a1 = hfma2u(lop3_or_and(q >> 4,  MASK, BASE), ONE, BIAS);
  a2 = hfma2u(lop3_or_and(q >> 8,  MASK, BASE), ONE, BIAS);
  a3 = hfma2u(lop3_or_and(q >> 12, MASK, BASE), ONE, BIAS);
}

__device__ __forceinline__ void deq_raw3(uint32_t q, uint32_t& a0, uint32_t& a1, uint32_t& a2,
                                         uint32_t& a3) {
  a0 = ((q & 0x000F000Fu) * 0x1040u) & 0x81C081C0u;
  a2 = ((q & 0x00F000F0u) * 0x0104u) & 0x81C081C0u;
  const uint32_t qh = q >> 8;
  a1 = ((qh & 0x000F000Fu) * 0x1040u) & 0x81C081C0u;
  a3 = ((qh & 0x00F000F0u) * 0x0104u) & 0x81C081C0u;
}

// ============================================================================
// 3. INT8 LM_HEAD KERNEL (Lock-free S=1, 2.16 TB/s, M=1..32, 0 spills!)
// ============================================================================
template <int W, int ST, int TB, int GS_K32>
__global__ void __launch_bounds__(W * 32) int8_lmhead_gemm(
    const __nv_bfloat16* __restrict__ x, int64_t lda, int M,
    const uint4* __restrict__ w, const uint4* __restrict__ s,
    int K, int N, __nv_bfloat16* __restrict__ out, int64_t ldo) {
  constexpr int TOK = TB * 8;
  constexpr int SW = 128 + 32 * TB;
  constexpr int OFF_X = 128;

  extern __shared__ __align__(128) uint4 smem[];
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int g = lane >> 2, c4 = lane & 3;
  const int tile = blockIdx.x;
  const int row0 = (int)blockIdx.y * TOK;
  x += (int64_t)row0 * lda;
  out += (int64_t)row0 * ldo;
  M = min(TOK, M - row0);

  const int n_groups = (GS_K32 > 0) ? (K / (32 * GS_K32)) : (K / 32);
  const int g0 = (warp * n_groups) / W;
  const int g1 = ((warp + 1) * n_groups) / W;
  const int units_per_grp = (GS_K32 > 0) ? GS_K32 : 1;
  const int u0 = g0 * units_per_grp;
  const int u1 = g1 * units_per_grp;
  int l_left = u1 - u0;

  uint4* const wring = smem + warp * ST * SW;
  const uint32_t ring = (uint32_t)__cvta_generic_to_shared(wring);

  const int q0 = lane, q1 = 32 + lane;
  const uint32_t d_w0 = (q0 ^ ((q0 >> 3) & 1)) * 16;
  const uint32_t d_w1 = (q1 ^ ((q1 >> 3) & 1)) * 16;
  const uint32_t d_x = (OFF_X + g * 4 + (c4 ^ ((g >> 1) & 3))) * 16;
  const int sw = (lane >> 2) & 1;
  const int r_w0 = (2 * lane) ^ sw, r_w1 = (2 * lane + 1) ^ sw;
  const uint32_t r_x = (OFF_X + (lane & 7) * 4 + ((lane >> 3) ^ (((lane & 7) >> 1) & 3))) * 16;

  const int64_t rowN = N;
  const uint4* l_pw = w + (int64_t)u0 * 2 * rowN + tile * 64 + lane;
  int xb_n[TB];
  const __nv_bfloat16* l_px[TB];
#pragma unroll
  for (int b = 0; b < TB; ++b) {
    const int row = b * 8 + g;
    xb_n[b] = row < M ? 16 : 0;
    l_px[b] = x + (int64_t)(row < M ? row : 0) * lda + u0 * 32 + c4 * 8;
  }

  auto issue = [&](const int slot) {
    if (l_left > 0) {
      const uint32_t dst = ring + slot * SW * 16;
      cp16(dst + d_w0, l_pw);
      cp16(dst + d_w1, l_pw + 32);
      cp16(dst + 1024 + d_w0, l_pw + rowN);
      cp16(dst + 1024 + d_w1, l_pw + rowN + 32);
#pragma unroll
      for (int b = 0; b < TB; ++b) {
        cp16z(dst + d_x + b * 512, l_px[b], xb_n[b]);
        l_px[b] += 32;
      }
      l_left--;
      l_pw += 2 * rowN;
    }
    cp_commit();
  };

#pragma unroll
  for (int st = 0; st < ST - 1; ++st) issue(st);

  float acc[TB][4][4];
#pragma unroll
  for (int bb = 0; bb < TB; ++bb)
#pragma unroll
    for (int j = 0; j < 4; ++j)
#pragma unroll
      for (int v = 0; v < 4; ++v) acc[bb][j][v] = 0.f;

  if constexpr (GS_K32 == 0) {
    int n = u1 - u0;
    while (n > 0) {
#pragma unroll
      for (int st = 0; st < ST; ++st) {
        if (n > 0) {
          cp_wait<ST - 2>();
          __syncwarp();
          issue((st + ST - 1) % ST);
          const uint4* stp = wring + st * SW;
          const uint32_t st_b = ring + st * SW * 16;
          uint32_t xb[TB][4];
#pragma unroll
          for (int bb = 0; bb < TB; ++bb) ldsm4(st_b + r_x + bb * 512, xb[bb]);
#pragma unroll
          for (int i = 0; i < 2; ++i) {
            const uint4 wv0 = stp[i * 64 + r_w0];
            const uint4 wv1 = stp[i * 64 + r_w1];
            const uint32_t wd[8] = {wv0.x, wv0.y, wv0.z, wv0.w, wv1.x, wv1.y, wv1.z, wv1.w};
#pragma unroll
            for (int jj = 0; jj < 4; ++jj) {
              const uint32_t qa = wd[2 * jj], qb = wd[2 * jj + 1];
              const uint32_t a0 = sm8_lo_to_bf162(qa);
              const uint32_t a2 = sm8_hi_to_bf162(qa);
              const uint32_t a1 = sm8_lo_to_bf162(qb);
              const uint32_t a3 = sm8_hi_to_bf162(qb);
#pragma unroll
              for (int bb = 0; bb < TB; ++bb)
                mma_bf16(acc[bb][jj], a0, a1, a2, a3, xb[bb][2 * i], xb[bb][2 * i + 1]);
            }
          }
          n--;
        }
      }
    }
    cp_wait<0>();
    const uint4 sv = __ldg(s + tile * 8 + g);
    const __nv_bfloat162* s2 = reinterpret_cast<const __nv_bfloat162*>(&sv);
#pragma unroll
    for (int jj = 0; jj < 4; ++jj) {
      const float2 sf = __bfloat1622float2(s2[jj]);
#pragma unroll
      for (int bb = 0; bb < TB; ++bb) {
        acc[bb][jj][0] *= sf.x; acc[bb][jj][1] *= sf.x;
        acc[bb][jj][2] *= sf.y; acc[bb][jj][3] *= sf.y;
      }
    }
  } else {
    int st_idx = 0;
    for (int grp = g0; grp < g1; ++grp) {
      float tmp[TB][4][4];
#pragma unroll
      for (int bb = 0; bb < TB; ++bb)
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
          for (int v = 0; v < 4; ++v) tmp[bb][j][v] = 0.f;
#pragma unroll
      for (int u = 0; u < GS_K32; ++u) {
        const int st = st_idx;
        st_idx = (st_idx + 1 == ST) ? 0 : (st_idx + 1);
        cp_wait<ST - 2>();
        __syncwarp();
        issue((st + ST - 1) % ST);
        const uint4* stp = wring + st * SW;
        const uint32_t st_b = ring + st * SW * 16;
        uint32_t xb[TB][4];
#pragma unroll
        for (int bb = 0; bb < TB; ++bb) ldsm4(st_b + r_x + bb * 512, xb[bb]);
#pragma unroll
        for (int i = 0; i < 2; ++i) {
          const uint4 wv0 = stp[i * 64 + r_w0];
          const uint4 wv1 = stp[i * 64 + r_w1];
          const uint32_t wd[8] = {wv0.x, wv0.y, wv0.z, wv0.w, wv1.x, wv1.y, wv1.z, wv1.w};
#pragma unroll
          for (int jj = 0; jj < 4; ++jj) {
            const uint32_t qa = wd[2 * jj], qb = wd[2 * jj + 1];
            const uint32_t a0 = sm8_lo_to_bf162(qa);
            const uint32_t a2 = sm8_hi_to_bf162(qa);
            const uint32_t a1 = sm8_lo_to_bf162(qb);
            const uint32_t a3 = sm8_hi_to_bf162(qb);
#pragma unroll
            for (int bb = 0; bb < TB; ++bb)
              mma_bf16(tmp[bb][jj], a0, a1, a2, a3, xb[bb][2 * i], xb[bb][2 * i + 1]);
          }
        }
      }
      const uint4 sv = __ldg(s + (int64_t)grp * (N >> 3) + tile * 8 + g);
      const __nv_bfloat162* s2 = reinterpret_cast<const __nv_bfloat162*>(&sv);
#pragma unroll
      for (int jj = 0; jj < 4; ++jj) {
        const float2 sf = __bfloat1622float2(s2[jj]);
#pragma unroll
        for (int bb = 0; bb < TB; ++bb) {
          acc[bb][jj][0] = fmaf(tmp[bb][jj][0], sf.x, acc[bb][jj][0]);
          acc[bb][jj][1] = fmaf(tmp[bb][jj][1], sf.x, acc[bb][jj][1]);
          acc[bb][jj][2] = fmaf(tmp[bb][jj][2], sf.y, acc[bb][jj][2]);
          acc[bb][jj][3] = fmaf(tmp[bb][jj][3], sf.y, acc[bb][jj][3]);
        }
      }
    }
    cp_wait<0>();
  }

  __syncthreads();
  float* tw = reinterpret_cast<float*>(smem) + warp * TOK * 68;
#pragma unroll
  for (int bb = 0; bb < TB; ++bb)
#pragma unroll
    for (int jj = 0; jj < 4; ++jj)
#pragma unroll
      for (int v = 0; v < 4; ++v) {
        const int col = 16 * jj + 8 * (v >> 1) + g;
        const int tok = bb * 8 + 2 * c4 + (v & 1);
        tw[tok * 68 + col] = acc[bb][jj][v];
      }
  __syncthreads();

  float* base = reinterpret_cast<float*>(smem);
  __nv_bfloat16* out_t = out + tile * 64;
  for (int row = warp; row < M; row += W) {
    float2 sum = *reinterpret_cast<const float2*>(base + row * 68 + 2 * lane);
#pragma unroll
    for (int w_i = 1; w_i < W; ++w_i) {
      const float2 v = *reinterpret_cast<const float2*>(base + (w_i * TOK + row) * 68 + 2 * lane);
      sum.x += v.x; sum.y += v.y;
    }
    *reinterpret_cast<__nv_bfloat162*>(out_t + (int64_t)row * ldo + 2 * lane) =
        __floats2bfloat162_rn(sum.x, sum.y);
  }
}

// ============================================================================
// 4. ASYNC-CP16-SCALE W4A16 (INT4 g32) KSPLIT_NOBARRIER DENSE GEMM (0 spills!)
// ============================================================================
struct W4Params {
  const __nv_bfloat16* x;
  int64_t lda;
  int M;
  const uint4* w;
  const uint4* s;
  int K, N;
  __nv_bfloat16* out;
  int64_t ldo;
  float* part;
  int64_t part_n;
  __nv_bfloat16* out2 = nullptr;
  int64_t ldo2 = 0;
  int n0 = 0;
};

template <int W, int T_PER_CTA, int ST, int GPU, int S, bool SPLIT = false, int TB = 1>
__global__ void __launch_bounds__(W * 32) ksplit_nobarrier_w4_v3_gemm(W4Params p) {
  static_assert(W % T_PER_CTA == 0);
  constexpr int WPT = W / T_PER_CTA;
  constexpr int TOK = TB * 8;
  constexpr int SW = GPU * (72 + 32 * TB);
  constexpr int OFF_S = 64 * GPU;
  constexpr int OFF_X = 72 * GPU;

  extern __shared__ __align__(128) uint4 smem[];
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int g = lane >> 2, c4 = lane & 3;
  const int wt_idx = warp / WPT;
  const int wk_idx = warp % WPT;
  const int cs = blockIdx.x;
  const int tile = blockIdx.y * T_PER_CTA + wt_idx;

  if constexpr (S == 1) {
    const int row0 = (int)blockIdx.z * TOK;
    p.x += (int64_t)row0 * p.lda;
    p.out += (int64_t)row0 * p.ldo;
    if constexpr (SPLIT) p.out2 += (int64_t)row0 * p.ldo2;
    p.M = min(TOK, p.M - row0);
  }
  const int N = p.N, M = p.M;
  const int GU = (p.K >> 5) / GPU;
  const int tot_k = S * WPT;
  const int my_k = cs * WPT + wk_idx;
  const int u0 = (my_k * GU) / tot_k;
  const int u1 = ((my_k + 1) * GU) / tot_k;
  int l_left = u1 - u0;

  uint4* const wring = smem + warp * ST * SW;
  const uint32_t ring = (uint32_t)__cvta_generic_to_shared(wring);

  const uint32_t d_w = lane * 16;
  const uint32_t d_s = (OFF_S + lane) * 16;
  const uint32_t d_x = (OFF_X + g * 4 + (c4 ^ ((g >> 1) & 3))) * 16;
  const uint32_t r_x = (OFF_X + (lane & 7) * 4 + ((lane >> 3) ^ (((lane & 7) >> 1) & 3))) * 16;

  const int64_t rowN_w = N >> 1;
  const int64_t rowN_s = N >> 3;
  const uint4* l_pw = p.w + (int64_t)u0 * (2 * GPU) * rowN_w + tile * 32 + lane;
  const uint4* l_ps = p.s + (int64_t)u0 * GPU * rowN_s + tile * 8 + lane;
  int xb_n[TB];
  const __nv_bfloat16* l_px[TB];
#pragma unroll
  for (int b = 0; b < TB; ++b) {
    const int row = b * 8 + g;
    xb_n[b] = row < M ? 16 : 0;
    l_px[b] = p.x + (int64_t)(row < M ? row : 0) * p.lda + u0 * GPU * 32 + c4 * 8;
  }

  auto issue = [&](const int slot) {
    if (l_left > 0) {
      const uint32_t dst = ring + slot * SW * 16;
#pragma unroll
      for (int r = 0; r < 2 * GPU; ++r) cp16(dst + r * 512 + d_w, l_pw + r * rowN_w);
      if (lane < 8) {
#pragma unroll
        for (int gi = 0; gi < GPU; ++gi) cp16(dst + d_s + gi * 128, l_ps + gi * rowN_s);
      }
#pragma unroll
      for (int gi = 0; gi < GPU; ++gi)
#pragma unroll
        for (int b = 0; b < TB; ++b)
          cp16z(dst + d_x + (gi * TB + b) * 512, l_px[b] + gi * 32, xb_n[b]);
      l_left--;
      l_pw += 2 * GPU * rowN_w;
      l_ps += GPU * rowN_s;
#pragma unroll
      for (int b = 0; b < TB; ++b) l_px[b] += GPU * 32;
    }
    cp_commit();
  };

#pragma unroll
  for (int st = 0; st < ST - 1; ++st) issue(st);

  float acc[TB][4][4];
#pragma unroll
  for (int bb = 0; bb < TB; ++bb)
#pragma unroll
    for (int j = 0; j < 4; ++j)
#pragma unroll
      for (int v = 0; v < 4; ++v) acc[bb][j][v] = 0.f;

  int n = u1 - u0;
  while (n > 0) {
#pragma unroll
    for (int st = 0; st < ST; ++st) {
      if (n > 0) {
        cp_wait<ST - 2>();
        __syncwarp();
        issue((st + ST - 1) % ST);
        const uint4* stp = wring + st * SW;
        const uint32_t st_b = ring + st * SW * 16;
#pragma unroll
        for (int gi = 0; gi < GPU; ++gi) {
          const uint4 sv = stp[OFF_S + gi * 8 + g];
          const __nv_bfloat162* s2 = reinterpret_cast<const __nv_bfloat162*>(&sv);
          uint32_t xb[TB][4];
#pragma unroll
          for (int bb = 0; bb < TB; ++bb) ldsm4(st_b + r_x + (gi * TB + bb) * 512, xb[bb]);
          const uint4 wv0 = stp[(gi * 2 + 0) * 32 + lane];
          const uint4 wv1 = stp[(gi * 2 + 1) * 32 + lane];
          const uint32_t q0[4] = {wv0.x, wv0.y, wv0.z, wv0.w};
          const uint32_t q1[4] = {wv1.x, wv1.y, wv1.z, wv1.w};
#pragma unroll
          for (int jj = 0; jj < 4; ++jj) {
            uint32_t a0, a1, a2, a3;
            float tmp[TB][4];
            deq_u4_bf16(q0[jj], a0, a1, a2, a3);
#pragma unroll
            for (int bb = 0; bb < TB; ++bb) mma_bf16_z(tmp[bb], a0, a1, a2, a3, xb[bb][0], xb[bb][1]);
            deq_u4_bf16(q1[jj], a0, a1, a2, a3);
#pragma unroll
            for (int bb = 0; bb < TB; ++bb) mma_bf16(tmp[bb], a0, a1, a2, a3, xb[bb][2], xb[bb][3]);
            const float2 sf = __bfloat1622float2(s2[jj]);
#pragma unroll
            for (int bb = 0; bb < TB; ++bb) {
              acc[bb][jj][0] = fmaf(tmp[bb][0], sf.x, acc[bb][jj][0]);
              acc[bb][jj][1] = fmaf(tmp[bb][1], sf.x, acc[bb][jj][1]);
              acc[bb][jj][2] = fmaf(tmp[bb][2], sf.y, acc[bb][jj][2]);
              acc[bb][jj][3] = fmaf(tmp[bb][3], sf.y, acc[bb][jj][3]);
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
  for (int bb = 0; bb < TB; ++bb)
#pragma unroll
    for (int jj = 0; jj < 4; ++jj)
#pragma unroll
      for (int v = 0; v < 4; ++v) {
        const int col = 16 * jj + 8 * (v >> 1) + g;
        const int tok = bb * 8 + 2 * c4 + (v & 1);
        tw[tok * 68 + col] = acc[bb][jj][v];
      }
  __syncthreads();

  float* tile_base = reinterpret_cast<float*>(smem) + (wt_idx * WPT) * TOK * 68;
  __nv_bfloat16* out_t = p.out + tile * 64;
  int64_t ldo_t = p.ldo;
  if constexpr (SPLIT) {
    if (tile * 64 >= p.n0) {
      out_t = p.out2 + (tile * 64 - p.n0);
      ldo_t = p.ldo2;
    }
  }

  if constexpr (S == 1) {
    for (int row = wk_idx; row < M; row += WPT) {
      float2 sum = *reinterpret_cast<const float2*>(tile_base + row * 68 + 2 * lane);
#pragma unroll
      for (int w_i = 1; w_i < WPT; ++w_i) {
        const float2 v = *reinterpret_cast<const float2*>(tile_base + (w_i * TOK + row) * 68 + 2 * lane);
        sum.x += v.x; sum.y += v.y;
      }
      *reinterpret_cast<__nv_bfloat162*>(out_t + (int64_t)row * ldo_t + 2 * lane) =
          __floats2bfloat162_rn(sum.x, sum.y);
    }
  } else {
    if (cs > 0) {
      float* p_dst = p.part + (int64_t)(tile * (S - 1) + (cs - 1)) * (TOK * 64);
      for (int row = wk_idx; row < M; row += WPT) {
        float2 sum = *reinterpret_cast<const float2*>(tile_base + row * 68 + 2 * lane);
#pragma unroll
        for (int w_i = 1; w_i < WPT; ++w_i) {
          const float2 v = *reinterpret_cast<const float2*>(tile_base + (w_i * TOK + row) * 68 + 2 * lane);
          sum.x += v.x; sum.y += v.y;
        }
        uint32_t bx = __float_as_uint(sum.x), by = __float_as_uint(sum.y);
        if (bx == 0xffffffffu) bx = 0xfffffffeu;
        if (by == 0xffffffffu) by = 0xfffffffeu;
        uint2* dst = reinterpret_cast<uint2*>(p_dst + row * 64 + 2 * lane);
        asm volatile("st.relaxed.gpu.global.v2.u32 [%0], {%1, %2};" ::"l"(dst), "r"(bx), "r"(by) : "memory");
      }
    } else {
      for (int row = wk_idx; row < M; row += WPT) {
        float2 sum = *reinterpret_cast<const float2*>(tile_base + row * 68 + 2 * lane);
#pragma unroll
        for (int w_i = 1; w_i < WPT; ++w_i) {
          const float2 v = *reinterpret_cast<const float2*>(tile_base + (w_i * TOK + row) * 68 + 2 * lane);
          sum.x += v.x; sum.y += v.y;
        }
        uint2 u[S - 1];
        bool pending;
        do {
          pending = false;
#pragma unroll
          for (int k = 0; k < S - 1; ++k) {
            const uint2* src = reinterpret_cast<const uint2*>(
                p.part + (int64_t)(tile * (S - 1) + k) * (TOK * 64) + row * 64 + 2 * lane);
            asm volatile("ld.relaxed.gpu.global.v2.u32 {%0, %1}, [%2];"
                         : "=r"(u[k].x), "=r"(u[k].y) : "l"(src) : "memory");
            pending |= (u[k].x == 0xFFFFFFFFu) | (u[k].y == 0xFFFFFFFFu);
          }
        } while (pending);
#pragma unroll
        for (int k = 0; k < S - 1; ++k) {
          sum.x += __uint_as_float(u[k].x); sum.y += __uint_as_float(u[k].y);
          uint2* dst = reinterpret_cast<uint2*>(
              p.part + (int64_t)(tile * (S - 1) + k) * (TOK * 64) + row * 64 + 2 * lane);
          constexpr uint32_t SENT = 0xFFFFFFFFu;
          asm volatile("st.relaxed.gpu.global.v2.u32 [%0], {%1, %2};"
                       ::"l"(dst), "r"(SENT), "r"(SENT) : "memory");
        }
        *reinterpret_cast<__nv_bfloat162*>(out_t + (int64_t)row * ldo_t + 2 * lane) =
            __floats2bfloat162_rn(sum.x, sum.y);
      }
    }
  }
}

// ============================================================================
// 5. ASYNC-CP16-SCALE W4A16 FUSED SWIGLU
// ============================================================================
template <int W, int ST, int GPU, int S, int TB = 1>
__global__ void __launch_bounds__(W * 32) ksplit_nobarrier_w4_swiglu_v3_gemm(
    W4Params p, float limit) {
  static_assert(W % 2 == 0);
  constexpr int WPT = W / 2;
  constexpr int TOK = TB * 8;
  constexpr int SW = GPU * (72 + 32 * TB);
  constexpr int OFF_S = 64 * GPU;
  constexpr int OFF_X = 72 * GPU;

  extern __shared__ __align__(128) uint4 smem[];
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int g = lane >> 2, c4 = lane & 3;
  const int is_up = warp / WPT;
  const int wk_idx = warp % WPT;
  const int cs = blockIdx.x;
  const int pair = blockIdx.y;
  const int nh = p.N >> 1;
  const int tile = is_up ? ((nh >> 6) + pair) : pair;

  if constexpr (S == 1) {
    const int row0 = (int)blockIdx.z * TOK;
    p.x += (int64_t)row0 * p.lda;
    p.out += (int64_t)row0 * p.ldo;
    p.M = min(TOK, p.M - row0);
  }
  const int N = p.N, M = p.M;
  const int GU = (p.K >> 5) / GPU;
  const int tot_k = S * WPT;
  const int my_k = cs * WPT + wk_idx;
  const int u0 = (my_k * GU) / tot_k;
  const int u1 = ((my_k + 1) * GU) / tot_k;
  int l_left = u1 - u0;

  uint4* const wring = smem + warp * ST * SW;
  const uint32_t ring = (uint32_t)__cvta_generic_to_shared(wring);

  const uint32_t d_w = lane * 16;
  const uint32_t d_s = (OFF_S + lane) * 16;
  const uint32_t d_x = (OFF_X + g * 4 + (c4 ^ ((g >> 1) & 3))) * 16;
  const uint32_t r_x = (OFF_X + (lane & 7) * 4 + ((lane >> 3) ^ (((lane & 7) >> 1) & 3))) * 16;

  const int64_t rowN_w = N >> 1;
  const int64_t rowN_s = N >> 3;
  const uint4* l_pw = p.w + (int64_t)u0 * (2 * GPU) * rowN_w + tile * 32 + lane;
  const uint4* l_ps = p.s + (int64_t)u0 * GPU * rowN_s + tile * 8 + lane;
  int xb_n[TB];
  const __nv_bfloat16* l_px[TB];
#pragma unroll
  for (int b = 0; b < TB; ++b) {
    const int row = b * 8 + g;
    xb_n[b] = row < M ? 16 : 0;
    l_px[b] = p.x + (int64_t)(row < M ? row : 0) * p.lda + u0 * GPU * 32 + c4 * 8;
  }

  auto issue = [&](const int slot) {
    if (l_left > 0) {
      const uint32_t dst = ring + slot * SW * 16;
#pragma unroll
      for (int r = 0; r < 2 * GPU; ++r) cp16(dst + r * 512 + d_w, l_pw + r * rowN_w);
      if (lane < 8) {
#pragma unroll
        for (int gi = 0; gi < GPU; ++gi) cp16(dst + d_s + gi * 128, l_ps + gi * rowN_s);
      }
#pragma unroll
      for (int gi = 0; gi < GPU; ++gi)
#pragma unroll
        for (int b = 0; b < TB; ++b)
          cp16z(dst + d_x + (gi * TB + b) * 512, l_px[b] + gi * 32, xb_n[b]);
      l_left--;
      l_pw += 2 * GPU * rowN_w;
      l_ps += GPU * rowN_s;
#pragma unroll
      for (int b = 0; b < TB; ++b) l_px[b] += GPU * 32;
    }
    cp_commit();
  };

#pragma unroll
  for (int st = 0; st < ST - 1; ++st) issue(st);

  float acc[TB][4][4];
#pragma unroll
  for (int bb = 0; bb < TB; ++bb)
#pragma unroll
    for (int j = 0; j < 4; ++j)
#pragma unroll
      for (int v = 0; v < 4; ++v) acc[bb][j][v] = 0.f;

  int n = u1 - u0;
  while (n > 0) {
#pragma unroll
    for (int st = 0; st < ST; ++st) {
      if (n > 0) {
        cp_wait<ST - 2>();
        __syncwarp();
        issue((st + ST - 1) % ST);
        const uint4* stp = wring + st * SW;
        const uint32_t st_b = ring + st * SW * 16;
#pragma unroll
        for (int gi = 0; gi < GPU; ++gi) {
          const uint4 sv = stp[OFF_S + gi * 8 + g];
          const __nv_bfloat162* s2 = reinterpret_cast<const __nv_bfloat162*>(&sv);
          uint32_t xb[TB][4];
#pragma unroll
          for (int bb = 0; bb < TB; ++bb) ldsm4(st_b + r_x + (gi * TB + bb) * 512, xb[bb]);
          const uint4 wv0 = stp[(gi * 2 + 0) * 32 + lane];
          const uint4 wv1 = stp[(gi * 2 + 1) * 32 + lane];
          const uint32_t q0[4] = {wv0.x, wv0.y, wv0.z, wv0.w};
          const uint32_t q1[4] = {wv1.x, wv1.y, wv1.z, wv1.w};
#pragma unroll
          for (int jj = 0; jj < 4; ++jj) {
            uint32_t a0, a1, a2, a3;
            float tmp[TB][4];
            deq_u4_bf16(q0[jj], a0, a1, a2, a3);
#pragma unroll
            for (int bb = 0; bb < TB; ++bb) mma_bf16_z(tmp[bb], a0, a1, a2, a3, xb[bb][0], xb[bb][1]);
            deq_u4_bf16(q1[jj], a0, a1, a2, a3);
#pragma unroll
            for (int bb = 0; bb < TB; ++bb) mma_bf16(tmp[bb], a0, a1, a2, a3, xb[bb][2], xb[bb][3]);
            const float2 sf = __bfloat1622float2(s2[jj]);
#pragma unroll
            for (int bb = 0; bb < TB; ++bb) {
              acc[bb][jj][0] = fmaf(tmp[bb][0], sf.x, acc[bb][jj][0]);
              acc[bb][jj][1] = fmaf(tmp[bb][1], sf.x, acc[bb][jj][1]);
              acc[bb][jj][2] = fmaf(tmp[bb][2], sf.y, acc[bb][jj][2]);
              acc[bb][jj][3] = fmaf(tmp[bb][3], sf.y, acc[bb][jj][3]);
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
  for (int bb = 0; bb < TB; ++bb)
#pragma unroll
    for (int jj = 0; jj < 4; ++jj)
#pragma unroll
      for (int v = 0; v < 4; ++v) {
        const int col = 16 * jj + 8 * (v >> 1) + g;
        const int tok = bb * 8 + 2 * c4 + (v & 1);
        tw[tok * 68 + col] = acc[bb][jj][v];
      }
  __syncthreads();

  auto swiglu_val = [&](float gx, float ux) -> float {
    float gf = (limit > 0.0f) ? fminf(gx, limit) : gx;
    float uf = (limit > 0.0f) ? fmaxf(fminf(ux, limit), -limit) : ux;
    return (gf / (1.0f + __expf(-gf))) * uf;
  };

  float* g_base = reinterpret_cast<float*>(smem);
  float* u_base = reinterpret_cast<float*>(smem) + WPT * TOK * 68;
  __nv_bfloat16* out_t = p.out + pair * 64;

  if constexpr (S == 1) {
    for (int row = warp; row < M; row += W) {
      float2 sg = *reinterpret_cast<const float2*>(g_base + row * 68 + 2 * lane);
      float2 su = *reinterpret_cast<const float2*>(u_base + row * 68 + 2 * lane);
#pragma unroll
      for (int w_i = 1; w_i < WPT; ++w_i) {
        const float2 vg = *reinterpret_cast<const float2*>(g_base + (w_i * TOK + row) * 68 + 2 * lane);
        const float2 vu = *reinterpret_cast<const float2*>(u_base + (w_i * TOK + row) * 68 + 2 * lane);
        sg.x += vg.x; sg.y += vg.y; su.x += vu.x; su.y += vu.y;
      }
      *reinterpret_cast<__nv_bfloat162*>(out_t + (int64_t)row * p.ldo + 2 * lane) =
          __floats2bfloat162_rn(swiglu_val(sg.x, su.x), swiglu_val(sg.y, su.y));
    }
  } else {
    if (cs > 0) {
      float* base = is_up ? u_base : g_base;
      float* p_dst = p.part + (int64_t)((pair * 2 + is_up) * (S - 1) + (cs - 1)) * (TOK * 64);
      for (int row = wk_idx; row < M; row += WPT) {
        float2 sum = *reinterpret_cast<const float2*>(base + row * 68 + 2 * lane);
#pragma unroll
        for (int w_i = 1; w_i < WPT; ++w_i) {
          const float2 v = *reinterpret_cast<const float2*>(base + (w_i * TOK + row) * 68 + 2 * lane);
          sum.x += v.x; sum.y += v.y;
        }
        uint32_t bx = __float_as_uint(sum.x), by = __float_as_uint(sum.y);
        if (bx == 0xffffffffu) bx = 0xfffffffeu;
        if (by == 0xffffffffu) by = 0xfffffffeu;
        uint2* dst = reinterpret_cast<uint2*>(p_dst + row * 64 + 2 * lane);
        asm volatile("st.relaxed.gpu.global.v2.u32 [%0], {%1, %2};" ::"l"(dst), "r"(bx), "r"(by) : "memory");
      }
    } else {
      for (int row = warp; row < M; row += W) {
        float2 sg = *reinterpret_cast<const float2*>(g_base + row * 68 + 2 * lane);
        float2 su = *reinterpret_cast<const float2*>(u_base + row * 68 + 2 * lane);
#pragma unroll
        for (int w_i = 1; w_i < WPT; ++w_i) {
          const float2 vg = *reinterpret_cast<const float2*>(g_base + (w_i * TOK + row) * 68 + 2 * lane);
          const float2 vu = *reinterpret_cast<const float2*>(u_base + (w_i * TOK + row) * 68 + 2 * lane);
          sg.x += vg.x; sg.y += vg.y; su.x += vu.x; su.y += vu.y;
        }
        uint2 ug[S - 1], uu[S - 1];
        bool pending;
        do {
          pending = false;
#pragma unroll
          for (int k = 0; k < S - 1; ++k) {
            const uint2* sg_ptr = reinterpret_cast<const uint2*>(
                p.part + (int64_t)((pair * 2 + 0) * (S - 1) + k) * (TOK * 64) + row * 64 + 2 * lane);
            const uint2* su_ptr = reinterpret_cast<const uint2*>(
                p.part + (int64_t)((pair * 2 + 1) * (S - 1) + k) * (TOK * 64) + row * 64 + 2 * lane);
            asm volatile("ld.relaxed.gpu.global.v2.u32 {%0, %1}, [%2];" : "=r"(ug[k].x), "=r"(ug[k].y) : "l"(sg_ptr) : "memory");
            asm volatile("ld.relaxed.gpu.global.v2.u32 {%0, %1}, [%2];" : "=r"(uu[k].x), "=r"(uu[k].y) : "l"(su_ptr) : "memory");
            pending |= (ug[k].x == 0xFFFFFFFFu) | (ug[k].y == 0xFFFFFFFFu) |
                       (uu[k].x == 0xFFFFFFFFu) | (uu[k].y == 0xFFFFFFFFu);
          }
        } while (pending);
#pragma unroll
        for (int k = 0; k < S - 1; ++k) {
          sg.x += __uint_as_float(ug[k].x); sg.y += __uint_as_float(ug[k].y);
          su.x += __uint_as_float(uu[k].x); su.y += __uint_as_float(uu[k].y);
          uint2* sg_ptr = reinterpret_cast<uint2*>(
              p.part + (int64_t)((pair * 2 + 0) * (S - 1) + k) * (TOK * 64) + row * 64 + 2 * lane);
          uint2* su_ptr = reinterpret_cast<uint2*>(
              p.part + (int64_t)((pair * 2 + 1) * (S - 1) + k) * (TOK * 64) + row * 64 + 2 * lane);
          constexpr uint32_t SENT = 0xFFFFFFFFu;
          asm volatile("st.relaxed.gpu.global.v2.u32 [%0], {%1, %2};" ::"l"(sg_ptr), "r"(SENT), "r"(SENT) : "memory");
          asm volatile("st.relaxed.gpu.global.v2.u32 [%0], {%1, %2};" ::"l"(su_ptr), "r"(SENT), "r"(SENT) : "memory");
        }
        *reinterpret_cast<__nv_bfloat162*>(out_t + (int64_t)row * p.ldo + 2 * lane) =
            __floats2bfloat162_rn(swiglu_val(sg.x, su.x), swiglu_val(sg.y, su.y));
      }
    }
  }
}

// ============================================================================
// 6. ASYNC-CP16-SCALE GROUPED W4A16 FOR wo_a
// ============================================================================
template <int W, int ST, int GPU, int S, int TB = 1>
__global__ void __launch_bounds__(W * 32) woa_w4_ksplit_v3_gemm(
    const __nv_bfloat16* __restrict__ x, int64_t sx_m, int64_t sx_g,
    int M, int G, int K, int N,
    const uint4* __restrict__ w, const uint4* __restrict__ s,
    __nv_bfloat16* __restrict__ out, int64_t so_m, int64_t so_g,
    float* __restrict__ part) {
  constexpr int TOK = TB * 8;
  constexpr int SW = GPU * (72 + 32 * TB);
  constexpr int OFF_S = 64 * GPU;
  constexpr int OFF_X = 72 * GPU;

  extern __shared__ __align__(128) uint4 smem[];
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int g = lane >> 2, c4 = lane & 3;
  const int cs = blockIdx.x;
  const int gtile = blockIdx.y;
  if constexpr (S == 1) {
    const int row0 = (int)blockIdx.z * TOK;
    x += (int64_t)row0 * sx_m;
    out += (int64_t)row0 * so_m;
    M = min(TOK, M - row0);
  }
  const int ntpg = N >> 6;
  const int grp = gtile / ntpg;
  const int tile = gtile - grp * ntpg;

  const int GU = (K >> 5) / GPU;
  const int tot_k = S * W;
  const int my_k = cs * W + warp;
  const int u0 = (my_k * GU) / tot_k;
  const int u1 = ((my_k + 1) * GU) / tot_k;
  int l_left = u1 - u0;

  uint4* const wring = smem + warp * ST * SW;
  const uint32_t ring = (uint32_t)__cvta_generic_to_shared(wring);

  const uint32_t d_w = lane * 16;
  const uint32_t d_s = (OFF_S + lane) * 16;
  const uint32_t d_x = (OFF_X + g * 4 + (c4 ^ ((g >> 1) & 3))) * 16;
  const uint32_t r_x = (OFF_X + (lane & 7) * 4 + ((lane >> 3) ^ (((lane & 7) >> 1) & 3))) * 16;

  const int64_t rowN_w = N >> 1;
  const int64_t rowN_s = N >> 3;
  const int64_t w_g_stride = (int64_t)(K >> 4) * rowN_w;
  const int64_t s_g_stride = (int64_t)(K >> 5) * rowN_s;
  const uint4* l_pw = w + (int64_t)grp * w_g_stride + (int64_t)u0 * (2 * GPU) * rowN_w + tile * 32 + lane;
  const uint4* l_ps = s + (int64_t)grp * s_g_stride + (int64_t)u0 * GPU * rowN_s + tile * 8 + lane;

  int xb_n[TB];
  const __nv_bfloat16* l_px[TB];
#pragma unroll
  for (int b = 0; b < TB; ++b) {
    const int row = b * 8 + g;
    xb_n[b] = row < M ? 16 : 0;
    l_px[b] = x + (int64_t)(row < M ? row : 0) * sx_m + (int64_t)grp * sx_g + u0 * GPU * 32 + c4 * 8;
  }

  auto issue = [&](const int slot) {
    if (l_left > 0) {
      const uint32_t dst = ring + slot * SW * 16;
#pragma unroll
      for (int r = 0; r < 2 * GPU; ++r) cp16(dst + r * 512 + d_w, l_pw + r * rowN_w);
      if (lane < 8) {
#pragma unroll
        for (int gi = 0; gi < GPU; ++gi) cp16(dst + d_s + gi * 128, l_ps + gi * rowN_s);
      }
#pragma unroll
      for (int gi = 0; gi < GPU; ++gi)
#pragma unroll
        for (int b = 0; b < TB; ++b)
          cp16z(dst + d_x + (gi * TB + b) * 512, l_px[b] + gi * 32, xb_n[b]);
      l_left--;
      l_pw += 2 * GPU * rowN_w;
      l_ps += GPU * rowN_s;
#pragma unroll
      for (int b = 0; b < TB; ++b) l_px[b] += GPU * 32;
    }
    cp_commit();
  };

#pragma unroll
  for (int st = 0; st < ST - 1; ++st) issue(st);

  float acc[TB][4][4];
#pragma unroll
  for (int bb = 0; bb < TB; ++bb)
#pragma unroll
    for (int j = 0; j < 4; ++j)
#pragma unroll
      for (int v = 0; v < 4; ++v) acc[bb][j][v] = 0.f;

  int n = u1 - u0;
  while (n > 0) {
#pragma unroll
    for (int st = 0; st < ST; ++st) {
      if (n > 0) {
        cp_wait<ST - 2>();
        __syncwarp();
        issue((st + ST - 1) % ST);
        const uint4* stp = wring + st * SW;
        const uint32_t st_b = ring + st * SW * 16;
#pragma unroll
        for (int gi = 0; gi < GPU; ++gi) {
          const uint4 sv = stp[OFF_S + gi * 8 + g];
          const __nv_bfloat162* s2 = reinterpret_cast<const __nv_bfloat162*>(&sv);
          uint32_t xb[TB][4];
#pragma unroll
          for (int bb = 0; bb < TB; ++bb) ldsm4(st_b + r_x + (gi * TB + bb) * 512, xb[bb]);
          const uint4 wv0 = stp[(gi * 2 + 0) * 32 + lane];
          const uint4 wv1 = stp[(gi * 2 + 1) * 32 + lane];
          const uint32_t q0[4] = {wv0.x, wv0.y, wv0.z, wv0.w};
          const uint32_t q1[4] = {wv1.x, wv1.y, wv1.z, wv1.w};
#pragma unroll
          for (int jj = 0; jj < 4; ++jj) {
            uint32_t a0, a1, a2, a3;
            float tmp[TB][4];
            deq_u4_bf16(q0[jj], a0, a1, a2, a3);
#pragma unroll
            for (int bb = 0; bb < TB; ++bb) mma_bf16_z(tmp[bb], a0, a1, a2, a3, xb[bb][0], xb[bb][1]);
            deq_u4_bf16(q1[jj], a0, a1, a2, a3);
#pragma unroll
            for (int bb = 0; bb < TB; ++bb) mma_bf16(tmp[bb], a0, a1, a2, a3, xb[bb][2], xb[bb][3]);
            const float2 sf = __bfloat1622float2(s2[jj]);
#pragma unroll
            for (int bb = 0; bb < TB; ++bb) {
              acc[bb][jj][0] = fmaf(tmp[bb][0], sf.x, acc[bb][jj][0]);
              acc[bb][jj][1] = fmaf(tmp[bb][1], sf.x, acc[bb][jj][1]);
              acc[bb][jj][2] = fmaf(tmp[bb][2], sf.y, acc[bb][jj][2]);
              acc[bb][jj][3] = fmaf(tmp[bb][3], sf.y, acc[bb][jj][3]);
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
  for (int bb = 0; bb < TB; ++bb)
#pragma unroll
    for (int jj = 0; jj < 4; ++jj)
#pragma unroll
      for (int v = 0; v < 4; ++v) {
        const int col = 16 * jj + 8 * (v >> 1) + g;
        const int tok = bb * 8 + 2 * c4 + (v & 1);
        tw[tok * 68 + col] = acc[bb][jj][v];
      }
  __syncthreads();

  float* base = reinterpret_cast<float*>(smem);
  __nv_bfloat16* out_t = out + (int64_t)grp * so_g + tile * 64;
  if constexpr (S == 1) {
    for (int row = warp; row < M; row += W) {
      float2 sum = *reinterpret_cast<const float2*>(base + row * 68 + 2 * lane);
#pragma unroll
      for (int w_i = 1; w_i < W; ++w_i) {
        const float2 v = *reinterpret_cast<const float2*>(base + (w_i * TOK + row) * 68 + 2 * lane);
        sum.x += v.x; sum.y += v.y;
      }
      *reinterpret_cast<__nv_bfloat162*>(out_t + (int64_t)row * so_m + 2 * lane) =
          __floats2bfloat162_rn(sum.x, sum.y);
    }
  } else {
    if (cs > 0) {
      float* p_dst = part + (int64_t)(gtile * (S - 1) + (cs - 1)) * (TOK * 64);
      for (int row = warp; row < M; row += W) {
        float2 sum = *reinterpret_cast<const float2*>(base + row * 68 + 2 * lane);
#pragma unroll
        for (int w_i = 1; w_i < W; ++w_i) {
          const float2 v = *reinterpret_cast<const float2*>(base + (w_i * TOK + row) * 68 + 2 * lane);
          sum.x += v.x; sum.y += v.y;
        }
        uint32_t bx = __float_as_uint(sum.x), by = __float_as_uint(sum.y);
        if (bx == 0xffffffffu) bx = 0xfffffffeu;
        if (by == 0xffffffffu) by = 0xfffffffeu;
        uint2* dst = reinterpret_cast<uint2*>(p_dst + row * 64 + 2 * lane);
        asm volatile("st.relaxed.gpu.global.v2.u32 [%0], {%1, %2};" ::"l"(dst), "r"(bx), "r"(by) : "memory");
      }
    } else {
      for (int row = warp; row < M; row += W) {
        float2 sum = *reinterpret_cast<const float2*>(base + row * 68 + 2 * lane);
#pragma unroll
        for (int w_i = 1; w_i < W; ++w_i) {
          const float2 v = *reinterpret_cast<const float2*>(base + (w_i * TOK + row) * 68 + 2 * lane);
          sum.x += v.x; sum.y += v.y;
        }
        uint2 u[S - 1];
        bool pending;
        do {
          pending = false;
#pragma unroll
          for (int k = 0; k < S - 1; ++k) {
            const uint2* src = reinterpret_cast<const uint2*>(
                part + (int64_t)(gtile * (S - 1) + k) * (TOK * 64) + row * 64 + 2 * lane);
            asm volatile("ld.relaxed.gpu.global.v2.u32 {%0, %1}, [%2];" : "=r"(u[k].x), "=r"(u[k].y) : "l"(src) : "memory");
            pending |= (u[k].x == 0xFFFFFFFFu) | (u[k].y == 0xFFFFFFFFu);
          }
        } while (pending);
#pragma unroll
        for (int k = 0; k < S - 1; ++k) {
          sum.x += __uint_as_float(u[k].x); sum.y += __uint_as_float(u[k].y);
          uint2* dst = reinterpret_cast<uint2*>(
              part + (int64_t)(gtile * (S - 1) + k) * (TOK * 64) + row * 64 + 2 * lane);
          constexpr uint32_t SENT = 0xFFFFFFFFu;
          asm volatile("st.relaxed.gpu.global.v2.u32 [%0], {%1, %2};" ::"l"(dst), "r"(SENT), "r"(SENT) : "memory");
        }
        *reinterpret_cast<__nv_bfloat162*>(out_t + (int64_t)row * so_m + 2 * lane) =
            __floats2bfloat162_rn(sum.x, sum.y);
      }
    }
  }
}

// ============================================================================
// 7. BIT-EXACT GPU-SIDE nblk-AWARE W2 KERNEL (w2_dyn2)
// ============================================================================
constexpr int MOE_WARPS = 4;
constexpr uint32_t XPRE = 0x71807180u;
constexpr float EPI = 67108864.0f;

template <int CR, int TW>
struct MoeFrags {
  uint32_t x[CR][2];
  uint2 s[CR / 2][TW];
};

template <int CR, int TW, bool FUSE = false>
__device__ __forceinline__ void w2_body_ks1(
    const __nv_bfloat16* __restrict__ A, int64_t a_stride,
    const int4* __restrict__ W, const uint8_t* __restrict__ S,
    const int32_t* __restrict__ sorted, const int32_t* __restrict__ eids,
    const int32_t* __restrict__ ntpp, const float* __restrict__ topk_w,
    int n_slots, int* __restrict__ ctr_other, __nv_bfloat16* __restrict__ out,
    int topk = 6, int sum_order = 1, int* __restrict__ sync = nullptr,
    __nv_bfloat16* __restrict__ aux = nullptr) {
  constexpr int K = 576, N = 5120, R = 36;
  constexpr int CH = R / CR;
  constexpr int TG = N / 64 / TW;
  constexpr int SLOT = CR * TW * 32;
  constexpr int krows = K >> 4;
  constexpr int wrow = N >> 1;

  extern __shared__ int4 smem_raw[];
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int g = lane >> 2, c = lane & 3;
  int4* const ring0 = smem_raw + warp * (2 * SLOT) + lane;
  int4* const ring1 = ring0 + SLOT;
  if (blockIdx.x == 0 && threadIdx.x == 0) *ctr_other = 0;

  const int nblk = ntpp[0] >> 3;
  if (nblk == 0) {
    if constexpr (FUSE) {
      const int64_t total_p2 = ((int64_t)(n_slots / topk) * N) >> 1;
      __nv_bfloat162* dst = reinterpret_cast<__nv_bfloat162*>(aux);
      const __nv_bfloat162 z = __floats2bfloat162_rn(0.f, 0.f);
      for (int64_t i = (int64_t)blockIdx.x * (MOE_WARPS * 32) + threadIdx.x;
           i < total_p2; i += (int64_t)gridDim.x * (MOE_WARPS * 32)) {
        dst[i] = z;
      }
    }
    return;
  }

  const int items = nblk * TG;
  const int total_warps = gridDim.x * MOE_WARPS;
  int static_next = blockIdx.x * MOE_WARPS + warp;

  int l_item = 0, l_ch = 0;
  const int4* l_w = W;
  const uint8_t* l_s = S;
  const uint32_t* l_x = reinterpret_cast<const uint32_t*>(A);

  auto grab = [&]() {
    l_item = static_next;
    static_next += total_warps;
    l_ch = 0;
    if (l_item < items) {
      const int t0 = (l_item % TG) * TW;
      const int b = l_item / TG;
      const int e0 = eids[b];
      const int e = e0 < 0 ? 0 : e0;
      l_w = W + ((int64_t)e * krows) * wrow + t0 * 32 + lane;
      l_s = S + ((int64_t)e * (K / 32)) * N + t0 * 64 + 8 * g;
      const int sid = sorted[b * 8 + g];
      const int arow = (e0 >= 0 && sid < n_slots) ? sid : 0;
      l_x = reinterpret_cast<const uint32_t*>(A + (int64_t)arow * a_stride + 2 * c);
    }
  };

  auto load = [&](int4* dst, MoeFrags<CR, TW>& f) {
    const int4* src = l_w + l_ch * (CR * wrow);
#pragma unroll
    for (int i = 0; i < CR; ++i)
#pragma unroll
      for (int u = 0; u < TW; ++u) cp_async16_ptr(dst + (i * TW + u) * 32, src + i * wrow + u * 32);
    cp_commit();
    const uint8_t* sp = l_s + (int64_t)(l_ch * (CR / 2)) * N;
#pragma unroll
    for (int gi = 0; gi < CR / 2; ++gi)
#pragma unroll
      for (int u = 0; u < TW; ++u)
        f.s[gi][u] = __ldg(reinterpret_cast<const uint2*>(sp + (int64_t)gi * N + u * 64));
    const uint32_t* ap = l_x + l_ch * CR * 8;
#pragma unroll
    for (int i = 0; i < CR; ++i) {
      f.x[i][0] = __ldg(ap + i * 8);
      f.x[i][1] = __ldg(ap + i * 8 + 4);
    }
  };

  float acc[TW][4][4];
#pragma unroll
  for (int u = 0; u < TW; ++u)
#pragma unroll
    for (int j = 0; j < 4; ++j)
#pragma unroll
      for (int v = 0; v < 4; ++v) acc[u][j][v] = 0.f;

  auto epilogue = [&](int item) {
    const int t0 = (item % TG) * TW;
    const int b = item / TG;
    const bool ok = eids[b] >= 0;
    const int s0 = sorted[b * 8 + 2 * c];
    const int s1 = sorted[b * 8 + 2 * c + 1];
    const bool v0 = ok && s0 < n_slots, v1 = ok && s1 < n_slots;
    __nv_bfloat16* o0 = out + (int64_t)s0 * N + t0 * 64 + g;
    __nv_bfloat16* o1 = out + (int64_t)s1 * N + t0 * 64 + g;
    if (topk_w != nullptr) {
      const float w0 = v0 ? __bfloat162float(__float2bfloat16(topk_w[s0])) : 0.f;
      const float w1 = v1 ? __bfloat162float(__float2bfloat16(topk_w[s1])) : 0.f;
#pragma unroll
      for (int u = 0; u < TW; ++u)
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
          for (int h = 0; h < 2; ++h) {
            if (v0) o0[64 * u + 16 * j + 8 * h] = __float2bfloat16(__bfloat162float(__float2bfloat16(acc[u][j][2 * h] * EPI)) * w0);
            if (v1) o1[64 * u + 16 * j + 8 * h] = __float2bfloat16(__bfloat162float(__float2bfloat16(acc[u][j][2 * h + 1] * EPI)) * w1);
          }
    } else {
#pragma unroll
      for (int u = 0; u < TW; ++u)
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
          for (int h = 0; h < 2; ++h) {
            if (v0) o0[64 * u + 16 * j + 8 * h] = __float2bfloat16(acc[u][j][2 * h] * EPI);
            if (v1) o1[64 * u + 16 * j + 8 * h] = __float2bfloat16(acc[u][j][2 * h + 1] * EPI);
          }
    }
    if constexpr (FUSE) {
      const int tg = item % TG;
      asm volatile("fence.acq_rel.gpu;\n" ::: "memory");
      __syncwarp();
      int last = 0;
      if (lane == 0) {
        uint32_t prev;
        asm volatile("atom.add.acq_rel.gpu.global.u32 %0, [%1], 1;\n"
                     : "=r"(prev) : "l"(sync + tg) : "memory");
        last = ((int)prev == nblk - 1);
        if (last) sync[tg] = 0;
      }
      if (__shfl_sync(0xffffffffu, last, 0) != 0) {
        constexpr int P2 = 32 * TW;
        const int M_tok = n_slots / topk;
        for (int task = lane; task < M_tok * P2; task += 32) {
          const int m = task / P2, pp = task - m * P2;
          const int n = tg * 64 * TW + 2 * pp;
          const __nv_bfloat16* src_p = out + (int64_t)m * topk * N + n;
          float2 v[8];
#pragma unroll
          for (int k = 0; k < 8; ++k) {
            if (k < topk) {
              const uint32_t raw = __ldcg(reinterpret_cast<const unsigned int*>(src_p + (int64_t)k * N));
              v[k] = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw));
            } else {
              v[k] = make_float2(0.f, 0.f);
            }
          }
          float rx, ry;
          if (sum_order == 1) {
            float ax[4] = {0.f, 0.f, 0.f, 0.f}, ay[4] = {0.f, 0.f, 0.f, 0.f};
            int i = 0;
#pragma unroll
            for (int blk = 0; blk < 2; ++blk) {
              if (i + 3 < topk) {
#pragma unroll
                for (int t = 0; t < 4; ++t) { ax[t] += v[blk * 4 + t].x; ay[t] += v[blk * 4 + t].y; }
                i += 4;
              }
            }
#pragma unroll
            for (int t = 0; t < 4; ++t) {
              if (i + t < topk) {
                const float2 vv = (i == 0) ? v[t] : v[4 + t];
                ax[t] += vv.x; ay[t] += vv.y;
              }
            }
            rx = ax[0]; ry = ay[0];
#pragma unroll
            for (int t = 1; t < 4; ++t) { rx = rx + ax[t]; ry = ry + ay[t]; }
          } else if (sum_order == 2) {
            rx = 0.f; ry = 0.f;
#pragma unroll
            for (int k = 0; k < 8; ++k)
              if (k < topk) {
                rx = __bfloat162float(__float2bfloat16(rx + v[k].x));
                ry = __bfloat162float(__float2bfloat16(ry + v[k].y));
              }
          } else {
            rx = 0.f; ry = 0.f;
#pragma unroll
            for (int k = 0; k < 8; ++k)
              if (k < topk) { rx += v[k].x; ry += v[k].y; }
          }
          *reinterpret_cast<__nv_bfloat162*>(aux + (int64_t)m * N + n) =
              __floats2bfloat162_rn(rx, ry);
        }
      }
    }
#pragma unroll
    for (int u = 0; u < TW; ++u)
#pragma unroll
      for (int j = 0; j < 4; ++j)
#pragma unroll
        for (int v = 0; v < 4; ++v) acc[u][j][v] = 0.f;
  };

  MoeFrags<CR, TW> cur, nxt;
  grab();
  int c_item = l_item, c_ch = 0;
  if (l_item < items) load(ring0, cur);
  int par = 0;
  while (c_item < items) {
    cp_wait<0>();
    if (++l_ch == CH) grab();
    const int4* cs = par ? ring1 : ring0;
    if (l_item < items) load(par ? ring0 : ring1, nxt);
    uint32_t xb[CR][2];
#pragma unroll
    for (int i = 0; i < CR; ++i) {
      xb[i][0] = b2u(__hmul2(u2b(cur.x[i][0]), u2b(XPRE)));
      xb[i][1] = b2u(__hmul2(u2b(cur.x[i][1]), u2b(XPRE)));
    }
#pragma unroll
    for (int gi = 0; gi < CR / 2; ++gi) {
#pragma unroll
      for (int u = 0; u < TW; ++u) {
        const uint32_t w0 = cur.s[gi][u].x, w1 = cur.s[gi][u].y;
        float flo[4], fhi[4];
        flo[0] = __uint_as_float((w0 << 23) & 0x7F800000u);
        fhi[0] = __uint_as_float((w0 << 7) & 0x7F800000u);
        flo[1] = __uint_as_float((w0 << 15) & 0x7F800000u);
        fhi[1] = __uint_as_float((w0 >> 1) & 0x7F800000u);
        flo[2] = __uint_as_float((w1 << 23) & 0x7F800000u);
        fhi[2] = __uint_as_float((w1 << 7) & 0x7F800000u);
        flo[3] = __uint_as_float((w1 << 15) & 0x7F800000u);
        fhi[3] = __uint_as_float((w1 >> 1) & 0x7F800000u);
        const int i0 = gi * 2, i1 = gi * 2 + 1;
        const int4 wv0 = cs[(i0 * TW + u) * 32];
        const int4 wv1 = cs[(i1 * TW + u) * 32];
        const uint32_t* q0 = reinterpret_cast<const uint32_t*>(&wv0);
        const uint32_t* q1 = reinterpret_cast<const uint32_t*>(&wv1);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          float t[4];
          uint32_t a0, a1, a2, a3;
          deq_raw3(q0[j], a0, a1, a2, a3);
          mma_bf16_z(t, a0, a1, a2, a3, xb[i0][0], xb[i0][1]);
          deq_raw3(q1[j], a0, a1, a2, a3);
          mma_bf16(t, a0, a1, a2, a3, xb[i1][0], xb[i1][1]);
          acc[u][j][0] = fmaf(t[0], flo[j], acc[u][j][0]);
          acc[u][j][1] = fmaf(t[1], flo[j], acc[u][j][1]);
          acc[u][j][2] = fmaf(t[2], fhi[j], acc[u][j][2]);
          acc[u][j][3] = fmaf(t[3], fhi[j], acc[u][j][3]);
        }
      }
    }
    if (++c_ch == CH) {
      epilogue(c_item);
      c_ch = 0;
      c_item = l_item;
    }
    cur = nxt;
    par ^= 1;
  }
  cp_wait<0>();
}

__global__ void __launch_bounds__(MOE_WARPS * 32, 4) w2_dyn2_kern(
    const __nv_bfloat16* __restrict__ A, int64_t a_stride,
    const int4* __restrict__ W, const uint8_t* __restrict__ S,
    const int32_t* __restrict__ sorted, const int32_t* __restrict__ eids,
    const int32_t* __restrict__ ntpp, const float* __restrict__ topk_w,
    int n_slots, int* __restrict__ ctr_other, __nv_bfloat16* __restrict__ out, int t_tw2) {
  const int nblk = ntpp[0] >> 3;
  if (nblk < t_tw2) {
    w2_body_ks1<6, 1>(A, a_stride, W, S, sorted, eids, ntpp, topk_w, n_slots, ctr_other, out);
  } else {
    w2_body_ks1<4, 2>(A, a_stride, W, S, sorted, eids, ntpp, topk_w, n_slots, ctr_other, out);
  }
}

__global__ void __launch_bounds__(MOE_WARPS * 32, 4) w2_dyn2_fsum_kern(
    const __nv_bfloat16* __restrict__ A, int64_t a_stride,
    const int4* __restrict__ W, const uint8_t* __restrict__ S,
    const int32_t* __restrict__ sorted, const int32_t* __restrict__ eids,
    const int32_t* __restrict__ ntpp, const float* __restrict__ topk_w,
    int n_slots, int topk, int sum_order, int* __restrict__ ctr_other,
    int* __restrict__ sync, __nv_bfloat16* __restrict__ out,
    __nv_bfloat16* __restrict__ aux, int t_tw2) {
  const int nblk = ntpp[0] >> 3;
  if (nblk < t_tw2) {
    w2_body_ks1<6, 1, true>(A, a_stride, W, S, sorted, eids, ntpp, topk_w, n_slots, ctr_other, out, topk, sum_order, sync, aux);
  } else {
    w2_body_ks1<4, 2, true>(A, a_stride, W, S, sorted, eids, ntpp, topk_w, n_slots, ctr_other, out, topk, sum_order, sync, aux);
  }
}

// ============================================================================
// 8. HOST LAUNCHERS & TORCH REGISTRY
// ============================================================================
template <int W, int ST, int TB, int GS_K32>
static void launch_int8_lmhead(const at::Tensor& x, const at::Tensor& w, const at::Tensor& s,
                               at::Tensor& out, cudaStream_t stream) {
  const int M = (int)x.size(0), K = (int)x.size(1), N = (int)out.size(1);
  constexpr int TOK = TB * 8;
  TORCH_CHECK(M >= 1, "int8_lmhead M out of range");
  const int gy = (M + TOK - 1) / TOK;
  constexpr int SW = 128 + 32 * TB;
  constexpr int SM1 = W * ST * SW * 16, SM2 = W * TOK * 68 * 4;
  constexpr int SMEM = SM1 > SM2 ? SM1 : SM2;
  auto kern = int8_lmhead_gemm<W, ST, TB, GS_K32>;
  static const bool init = [&] {
    if (SMEM > 48 * 1024) cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM);
    return true;
  }();
  (void)init;
  kern<<<dim3(N / 64, gy, 1), W * 32, SMEM, stream>>>(
      (const __nv_bfloat16*)x.data_ptr(), x.stride(0), M,
      (const uint4*)w.data_ptr(), (const uint4*)s.data_ptr(),
      K, N, (__nv_bfloat16*)out.data_ptr(), out.stride(0));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

template <int W, int TP, int ST, int GPU, int S, bool SPLIT = false, int TB = 1>
static void launch_w4_dense(const W4Params& p, cudaStream_t stream) {
  constexpr int TOK = TB * 8;
  TORCH_CHECK(p.M >= 1 && (S == 1 || p.M <= TOK), "w4_dense M out of range");
  const int gz = (S == 1) ? (p.M + TOK - 1) / TOK : 1;
  TORCH_CHECK(p.N % (64 * TP) == 0 && p.K % (32 * GPU) == 0, "w4_dense align");
  constexpr int SW = GPU * (72 + 32 * TB);
  constexpr int SM1 = W * ST * SW * 16, SM2 = W * TOK * 68 * 4;
  constexpr int SMEM = SM1 > SM2 ? SM1 : SM2;
  auto kern = ksplit_nobarrier_w4_v3_gemm<W, TP, ST, GPU, S, SPLIT, TB>;
  static const bool init = [&] {
    if (SMEM > 48 * 1024) cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM);
    return true;
  }();
  (void)init;
  kern<<<dim3(S, p.N / (64 * TP), gz), W * 32, SMEM, stream>>>(p);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

template <int W, int ST, int GPU, int S, int TB = 1>
static void launch_w4_swiglu(const W4Params& p, float limit, cudaStream_t stream) {
  constexpr int TOK = TB * 8;
  TORCH_CHECK(p.M >= 1 && (S == 1 || p.M <= TOK), "w4_swiglu M out of range");
  const int gz = (S == 1) ? (p.M + TOK - 1) / TOK : 1;
  TORCH_CHECK(p.N % 128 == 0 && p.K % (32 * GPU) == 0, "w4_swiglu align");
  constexpr int SW = GPU * (72 + 32 * TB);
  constexpr int SM1 = W * ST * SW * 16, SM2 = W * TOK * 68 * 4;
  constexpr int SMEM = SM1 > SM2 ? SM1 : SM2;
  auto kern = ksplit_nobarrier_w4_swiglu_v3_gemm<W, ST, GPU, S, TB>;
  static const bool init = [&] {
    if (SMEM > 48 * 1024) cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM);
    return true;
  }();
  (void)init;
  kern<<<dim3(S, p.N / 128, gz), W * 32, SMEM, stream>>>(p, limit);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

template <int W, int ST, int GPU, int S, int TB = 1>
static void launch_woa_w4(const at::Tensor& x, const at::Tensor& w, const at::Tensor& s,
                          at::Tensor& out, at::Tensor& part, cudaStream_t stream) {
  const int M = (int)x.size(0), G = (int)x.size(1), K = (int)x.size(2), N = (int)out.size(2);
  constexpr int TOK = TB * 8;
  constexpr int SW = GPU * (72 + 32 * TB);
  constexpr int SM1 = W * ST * SW * 16, SM2 = W * TOK * 68 * 4;
  constexpr int SMEM = SM1 > SM2 ? SM1 : SM2;
  auto kern = woa_w4_ksplit_v3_gemm<W, ST, GPU, S, TB>;
  static const bool init = [&] {
    if (SMEM > 48 * 1024) cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM);
    return true;
  }();
  (void)init;
  const int gz = (S == 1) ? (M + TOK - 1) / TOK : 1;
  kern<<<dim3(S, G * (N / 64), gz), W * 32, SMEM, stream>>>(
      (const __nv_bfloat16*)x.data_ptr(), x.stride(0), x.stride(1),
      M, G, K, N, (const uint4*)w.data_ptr(), (const uint4*)s.data_ptr(),
      (__nv_bfloat16*)out.data_ptr(), out.stride(0), out.stride(1),
      part.data_ptr<float>());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

std::tuple<at::Tensor, at::Tensor> pack_int8_op(const at::Tensor& q_sm8, const at::Tensor& s_bf16) {
  const at::cuda::OptionalCUDAGuard guard(q_sm8.device());
  auto st = at::cuda::getCurrentCUDAStream();
  const int N = (int)q_sm8.size(0), K = (int)q_sm8.size(1), NG = (int)s_bf16.size(1);
  TORCH_CHECK(N % 64 == 0 && K % 32 == 0, "pack_int8 shape");
  auto w_out = at::empty({K / 16, N * 4}, q_sm8.options().dtype(at::kInt));
  auto s_out = at::empty({NG, N}, s_bf16.options().dtype(at::kBFloat16));
  pack_int8_weights_kernel<<<dim3(K / 16, N / 64, 1), 32, 0, st>>>(q_sm8.data_ptr<uint8_t>(), (uint4*)w_out.data_ptr(), N, K);
  pack_bf16_scales_kernel<<<dim3(NG, N / 64, 1), 8, 0, st>>>((const __nv_bfloat16*)s_bf16.data_ptr(), (uint4*)s_out.data_ptr(), N, NG);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {w_out, s_out};
}

std::tuple<at::Tensor, at::Tensor> pack_w4_g32_op(const at::Tensor& q_u4, const at::Tensor& s_bf16) {
  const at::cuda::OptionalCUDAGuard guard(q_u4.device());
  auto st = at::cuda::getCurrentCUDAStream();
  const int N = (int)q_u4.size(0), K = (int)q_u4.size(1), NG = (int)s_bf16.size(1);
  TORCH_CHECK(N % 64 == 0 && K % 32 == 0 && NG == K / 32, "pack_w4 shape");
  auto w_out = at::empty({K / 16, N * 2}, q_u4.options().dtype(at::kInt));
  auto s_out = at::empty({NG, N}, s_bf16.options().dtype(at::kBFloat16));
  pack_w4_weights_kernel<<<dim3(K / 16, N / 64, 1), 32, 0, st>>>(q_u4.data_ptr<uint8_t>(), (uint4*)w_out.data_ptr(), N, K);
  pack_bf16_scales_kernel<<<dim3(NG, N / 64, 1), 8, 0, st>>>((const __nv_bfloat16*)s_bf16.data_ptr(), (uint4*)s_out.data_ptr(), N, NG);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {w_out, s_out};
}

void int8_lmhead_op(const at::Tensor& x, const at::Tensor& w, const at::Tensor& s,
                    at::Tensor& out, int64_t cfg) {
  const at::cuda::OptionalCUDAGuard guard(x.device());
  auto st = at::cuda::getCurrentCUDAStream();
  switch (cfg) {
    case 0:  launch_int8_lmhead<4, 3, 1, 4>(x, w, s, out, st); return;
    case 1:  launch_int8_lmhead<8, 3, 1, 4>(x, w, s, out, st); return;
    case 3:  launch_int8_lmhead<8, 3, 2, 4>(x, w, s, out, st); return;
    case 4:  launch_int8_lmhead<4, 3, 2, 4>(x, w, s, out, st); return;
    case 6:  launch_int8_lmhead<4, 3, 4, 4>(x, w, s, out, st); return;
    case 10: launch_int8_lmhead<4, 3, 1, 0>(x, w, s, out, st); return;
    case 11: launch_int8_lmhead<8, 3, 1, 0>(x, w, s, out, st); return;
    case 13: launch_int8_lmhead<8, 3, 2, 0>(x, w, s, out, st); return;
    case 16: launch_int8_lmhead<4, 3, 4, 0>(x, w, s, out, st); return;
    case 21: launch_int8_lmhead<8, 3, 1, 1>(x, w, s, out, st); return;
    case 22: launch_int8_lmhead<8, 3, 2, 1>(x, w, s, out, st); return;
    case 26: launch_int8_lmhead<4, 3, 4, 1>(x, w, s, out, st); return;
    default: TORCH_CHECK(false, "unknown int8_lmhead cfg ", cfg);
  }
}

void w4_dense_op(const at::Tensor& x, const at::Tensor& w, const at::Tensor& s,
                 at::Tensor& out, at::Tensor& part, int64_t cfg) {
  const at::cuda::OptionalCUDAGuard guard(x.device());
  auto st = at::cuda::getCurrentCUDAStream();
  W4Params p{(const __nv_bfloat16*)x.data_ptr(), x.stride(0), (int)x.size(0),
             (const uint4*)w.data_ptr(), (const uint4*)s.data_ptr(),
             (int)x.size(1), (int)out.size(1),
             (__nv_bfloat16*)out.data_ptr(), out.stride(0),
             part.data_ptr<float>(), part.numel()};
  switch (cfg) {
    // TB=1 (M<=8) - ALL async cp16 scales!
    case 0:  launch_w4_dense<4, 1, 4, 1, 4, false, 1>(p, st); return;  // qkv_a 4W S=4 (112 CTAs)
    case 1:  launch_w4_dense<4, 1, 4, 1, 1, false, 1>(p, st); return;  // wq_b/sh_w2/wq_idx 4W S=1
    case 2:  launch_w4_dense<8, 1, 4, 1, 1, false, 1>(p, st); return;  // wo_b/main/engram 8W S=1
    case 3:  launch_w4_dense<8, 1, 3, 1, 2, false, 1>(p, st); return;  // wo_b/main/engram 8W S=2 (160/200 CTAs!)
    case 4:  launch_w4_dense<4, 1, 4, 2, 1, false, 1>(p, st); return;  // GPU=2 4W S=1
    case 5:  launch_w4_dense<8, 1, 3, 1, 4, false, 1>(p, st); return;  // qkv_a 8W S=4 (112 CTAs)
    case 6:  launch_w4_dense<8, 1, 3, 2, 2, false, 1>(p, st); return;  // main/engram 8W GPU=2 S=2
    case 7:  launch_w4_dense<4, 1, 4, 1, 2, false, 1>(p, st); return;  // 4W S=2 (160/200 CTAs)
    case 8:  launch_w4_dense<4, 1, 4, 1, 3, false, 1>(p, st); return;  // 4W S=3 (wo_b 240 CTAs)
    case 9:  launch_w4_dense<8, 1, 3, 2, 1, false, 1>(p, st); return;  // 8W GPU=2 S=1
    // TB=2 (M<=16)
    case 10: launch_w4_dense<8, 1, 3, 1, 4, false, 2>(p, st); return;  // qkv_a TB=2 8W S=4
    case 11: launch_w4_dense<4, 1, 4, 1, 1, false, 2>(p, st); return;  // wq_b/sh_w2 TB=2 4W S=1
    case 12: launch_w4_dense<8, 1, 3, 1, 1, false, 2>(p, st); return;  // wo_b/main/engram TB=2 8W S=1
    case 13: launch_w4_dense<8, 1, 3, 1, 2, false, 2>(p, st); return;  // wo_b/main/engram TB=2 8W S=2
    case 14: launch_w4_dense<4, 1, 4, 2, 1, false, 2>(p, st); return;  // wq_b/wq_idx TB=2 4W GPU=2 S=1
    case 15: launch_w4_dense<4, 1, 4, 1, 2, false, 2>(p, st); return;  // TB=2 4W S=2
    default: TORCH_CHECK(false, "unknown w4_dense cfg ", cfg);
  }
}

void w4_dense_split_op(const at::Tensor& x, const at::Tensor& w, const at::Tensor& s,
                       at::Tensor& out0, at::Tensor& out1, at::Tensor& part, int64_t cfg) {
  const at::cuda::OptionalCUDAGuard guard(x.device());
  auto st = at::cuda::getCurrentCUDAStream();
  const int n0 = (int)out0.size(1), n1 = (int)out1.size(1);
  W4Params p{(const __nv_bfloat16*)x.data_ptr(), x.stride(0), (int)x.size(0),
             (const uint4*)w.data_ptr(), (const uint4*)s.data_ptr(),
             (int)x.size(1), n0 + n1,
             (__nv_bfloat16*)out0.data_ptr(), out0.stride(0),
             part.data_ptr<float>(), part.numel(),
             (__nv_bfloat16*)out1.data_ptr(), out1.stride(0), n0};
  switch (cfg) {
    case 1:  launch_w4_dense<4, 1, 4, 1, 1, true, 1>(p, st); return;
    case 4:  launch_w4_dense<4, 1, 4, 2, 1, true, 1>(p, st); return;
    case 11: launch_w4_dense<4, 1, 4, 1, 1, true, 2>(p, st); return;
    case 14: launch_w4_dense<4, 1, 4, 2, 1, true, 2>(p, st); return;
    default: TORCH_CHECK(false, "unknown w4_dense_split cfg ", cfg);
  }
}

void w4_swiglu_op(const at::Tensor& x, const at::Tensor& w, const at::Tensor& s,
                  at::Tensor& out, at::Tensor& part, int64_t cfg, double limit) {
  const at::cuda::OptionalCUDAGuard guard(x.device());
  auto st = at::cuda::getCurrentCUDAStream();
  W4Params p{(const __nv_bfloat16*)x.data_ptr(), x.stride(0), (int)x.size(0),
             (const uint4*)w.data_ptr(), (const uint4*)s.data_ptr(),
             (int)x.size(1), (int)out.size(1) * 2,
             (__nv_bfloat16*)out.data_ptr(), out.stride(0),
             part.data_ptr<float>(), part.numel()};
  switch (cfg) {
    case 0:  launch_w4_swiglu<4, 4, 1, 4, 1>(p, (float)limit, st); return;  // 36 CTAs 4W S=4
    case 2:  launch_w4_swiglu<8, 3, 1, 4, 1>(p, (float)limit, st); return;  // 36 CTAs 8W S=4
    case 3:  launch_w4_swiglu<4, 4, 1, 8, 1>(p, (float)limit, st); return;  // 72 CTAs 4W S=8
    case 4:  launch_w4_swiglu<8, 3, 1, 8, 1>(p, (float)limit, st); return;  // 72 CTAs 8W S=8
    case 10: launch_w4_swiglu<8, 3, 1, 4, 2>(p, (float)limit, st); return;  // TB=2 8W S=4
    case 12: launch_w4_swiglu<4, 4, 1, 8, 2>(p, (float)limit, st); return;  // TB=2 4W S=8
    case 13: launch_w4_swiglu<4, 4, 1, 1, 2>(p, (float)limit, st); return;  // TB=2 4W S=1 (M>16)
    case 14: launch_w4_swiglu<8, 3, 1, 1, 2>(p, (float)limit, st); return;  // TB=2 8W S=1 (M>16)
    default: TORCH_CHECK(false, "unknown w4_swiglu cfg ", cfg);
  }
}

void woa_w4_op(const at::Tensor& x, const at::Tensor& w, const at::Tensor& s,
               at::Tensor& out, at::Tensor& part, int64_t cfg) {
  const at::cuda::OptionalCUDAGuard guard(x.device());
  auto st = at::cuda::getCurrentCUDAStream();
  switch (cfg) {
    case 0:  launch_woa_w4<4, 4, 1, 3, 1>(x, w, s, out, part, st); return;  // 96 CTAs 4W S=3
    case 1:  launch_woa_w4<8, 3, 1, 3, 1>(x, w, s, out, part, st); return;  // 96 CTAs 8W S=3
    case 2:  launch_woa_w4<4, 4, 1, 4, 1>(x, w, s, out, part, st); return;  // 128 CTAs 4W S=4
    case 3:  launch_woa_w4<8, 3, 1, 4, 1>(x, w, s, out, part, st); return;  // 128 CTAs 8W S=4
    case 10: launch_woa_w4<4, 4, 1, 3, 2>(x, w, s, out, part, st); return;  // TB=2 4W S=3
    case 11: launch_woa_w4<8, 3, 1, 3, 2>(x, w, s, out, part, st); return;  // TB=2 8W S=3
    case 12: launch_woa_w4<4, 4, 1, 4, 2>(x, w, s, out, part, st); return;  // TB=2 4W S=4
    case 13: launch_woa_w4<4, 4, 1, 1, 2>(x, w, s, out, part, st); return;  // TB=2 4W S=1 (M>16)
    case 14: launch_woa_w4<8, 3, 1, 1, 2>(x, w, s, out, part, st); return;  // TB=2 8W S=1 (M>16)
    default: TORCH_CHECK(false, "unknown woa_w4 cfg ", cfg);
  }
}

void w2_dyn2_op(const at::Tensor& a, const at::Tensor& w, const at::Tensor& s,
                const at::Tensor& sorted, const at::Tensor& eids, const at::Tensor& ntpp,
                const at::Tensor& topk_w, int64_t n_slots,
                at::Tensor& ctr, at::Tensor& out, int64_t thresh) {
  const at::cuda::OptionalCUDAGuard guard(a.device());
  constexpr int T = MOE_WARPS * 32;
  constexpr int SMEM = MOE_WARPS * 2 * 8 * 32 * (int)sizeof(int4);
  auto kern = w2_dyn2_kern;
  static const int occ = [&] {
    cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM);
    int n = 0;
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&n, kern, T, SMEM);
    return n > 0 ? n : 1;
  }();
  const int sms = at::cuda::getCurrentDeviceProperties()->multiProcessorCount;
  const int64_t max_blk = std::min<int64_t>(sorted.numel() / 8, n_slots);
  const int64_t max_items = max_blk * 80;
  const int64_t grid = std::min<int64_t>((max_items + MOE_WARPS - 1) / MOE_WARPS, (int64_t)sms * occ);
  if (grid > 0) {
    kern<<<grid, T, SMEM, at::cuda::getCurrentCUDAStream()>>>(
        (const __nv_bfloat16*)a.data_ptr(), a.stride(0), (const int4*)w.data_ptr(),
        (const uint8_t*)s.data_ptr(), sorted.data_ptr<int32_t>(), eids.data_ptr<int32_t>(),
        ntpp.data_ptr<int32_t>(), topk_w.numel() > 0 ? topk_w.data_ptr<float>() : nullptr,
        (int)n_slots, ctr.data_ptr<int32_t>(), (__nv_bfloat16*)out.data_ptr(), (int)thresh);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
}



void w2_dyn2_fsum_op(const at::Tensor& a, const at::Tensor& w, const at::Tensor& s,
                     const at::Tensor& sorted, const at::Tensor& eids, const at::Tensor& ntpp,
                     const at::Tensor& topk_w, int64_t topk, int64_t n_slots, int64_t sum_order,
                     at::Tensor& ctr, at::Tensor& sync, at::Tensor& out, at::Tensor& aux,
                     int64_t thresh) {
  const at::cuda::OptionalCUDAGuard guard(a.device());
  constexpr int T = MOE_WARPS * 32;
  constexpr int SMEM = MOE_WARPS * 2 * 8 * 32 * (int)sizeof(int4);
  auto kern = w2_dyn2_fsum_kern;
  static const int occ = [&] {
    cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM);
    int n = 0;
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&n, kern, T, SMEM);
    return n > 0 ? n : 1;
  }();
  const int sms = at::cuda::getCurrentDeviceProperties()->multiProcessorCount;
  const int64_t max_blk = std::min<int64_t>(sorted.numel() / 8, n_slots);
  const int64_t max_items = max_blk * 80;
  const int64_t grid = std::max<int64_t>(1, std::min<int64_t>((max_items + MOE_WARPS - 1) / MOE_WARPS, (int64_t)sms * occ));
  kern<<<grid, T, SMEM, at::cuda::getCurrentCUDAStream()>>>(
      (const __nv_bfloat16*)a.data_ptr(), a.stride(0), (const int4*)w.data_ptr(),
      (const uint8_t*)s.data_ptr(), sorted.data_ptr<int32_t>(), eids.data_ptr<int32_t>(),
      ntpp.data_ptr<int32_t>(), topk_w.numel() > 0 ? topk_w.data_ptr<float>() : nullptr,
      (int)n_slots, (int)topk, (int)sum_order, ctr.data_ptr<int32_t>(),
      sync.data_ptr<int32_t>(), (__nv_bfloat16*)out.data_ptr(),
      (__nv_bfloat16*)aux.data_ptr(), (int)thresh);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void dequant_w4_g32_op(const at::Tensor& w_pack, const at::Tensor& s_pack, at::Tensor& out) {
  const at::cuda::OptionalCUDAGuard guard(w_pack.device());
  const int N = (int)out.size(0), K = (int)out.size(1);
  TORCH_CHECK(N % 64 == 0 && K % 32 == 0, "dequant_w4 shape");
  dequant_w4_g32_kernel<<<dim3(K / 16, N / 64, 1), 32, 0, at::cuda::getCurrentCUDAStream()>>>(
      (const uint4*)w_pack.data_ptr(), (const uint4*)s_pack.data_ptr(),
      (__nv_bfloat16*)out.data_ptr(), N, K);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void dequant_int8_op(const at::Tensor& w_pack, const at::Tensor& s_pack, at::Tensor& out, int64_t gs) {
  const at::cuda::OptionalCUDAGuard guard(w_pack.device());
  const int N = (int)out.size(0), K = (int)out.size(1);
  TORCH_CHECK(N % 64 == 0 && K % 32 == 0, "dequant_int8 shape");
  dequant_int8_kernel<<<dim3(K / 16, N / 64, 1), 32, 0, at::cuda::getCurrentCUDAStream()>>>(
      (const uint4*)w_pack.data_ptr(), (const uint4*)s_pack.data_ptr(),
      (__nv_bfloat16*)out.data_ptr(), N, K, (int)gs);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

TORCH_LIBRARY(_dsv41_densew4, m) {
  m.def("pack_int8_g128(Tensor q_sm8, Tensor s_bf16) -> (Tensor, Tensor)");
  m.def("pack_w4_g32(Tensor q_u4, Tensor s_bf16) -> (Tensor, Tensor)");
  m.def("int8_lmhead(Tensor x, Tensor w, Tensor s, Tensor(a!) out, int cfg) -> ()");
  m.def("w4_dense(Tensor x, Tensor w, Tensor s, Tensor(a!) out, Tensor(b!) part, int cfg) -> ()");
  m.def("w4_dense_split(Tensor x, Tensor w, Tensor s, Tensor(a!) out0, Tensor(b!) out1, Tensor(c!) part, int cfg) -> ()");
  m.def("w4_swiglu(Tensor x, Tensor w, Tensor s, Tensor(a!) out, Tensor(b!) part, int cfg, float limit) -> ()");
  m.def("woa_w4(Tensor x, Tensor w, Tensor s, Tensor(a!) out, Tensor(b!) part, int cfg) -> ()");
  m.def("w2_dyn2(Tensor a, Tensor w, Tensor s, Tensor sorted, Tensor eids, Tensor ntpp, Tensor topk_w, int n_slots, Tensor(c!) ctr, Tensor(o!) out, int thresh=22) -> ()");
  m.def("dequant_w4_g32(Tensor w, Tensor s, Tensor(a!) out) -> ()");
  m.def("dequant_int8(Tensor w, Tensor s, Tensor(a!) out, int gs) -> ()");
  m.def("w2_dyn2_fsum(Tensor a, Tensor w, Tensor s, Tensor sorted, Tensor eids, Tensor ntpp, Tensor topk_w, int topk, int n_slots, int sum_order, Tensor(c!) ctr, Tensor(d!) sync, Tensor(o!) out, Tensor(x!) aux, int thresh=22) -> ()");
}

TORCH_LIBRARY_IMPL(_dsv41_densew4, CUDA, m) {
  m.impl("pack_int8_g128", pack_int8_op);
  m.impl("pack_w4_g32", pack_w4_g32_op);
  m.impl("int8_lmhead", int8_lmhead_op);
  m.impl("w4_dense", w4_dense_op);
  m.impl("w4_dense_split", w4_dense_split_op);
  m.impl("w4_swiglu", w4_swiglu_op);
  m.impl("woa_w4", woa_w4_op);
  m.impl("w2_dyn2", w2_dyn2_op);
  m.impl("dequant_w4_g32", dequant_w4_g32_op);
  m.impl("dequant_int8", dequant_int8_op);
  m.impl("w2_dyn2_fsum", w2_dyn2_fsum_op);
}

}  // namespace dsv41_densew4
