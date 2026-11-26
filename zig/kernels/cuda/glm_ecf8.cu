// GLM-5.3 lossless ECF8 v2.1 (256-weight coalesced warp tiles, 128x128 FP8_PB_WO block scales)
// fused decode/small-batch GEMV kernel (TF_GLM_ECF8=1). Same bits as raw FP8_PB_WO.
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <stdint.h>

namespace {

// Register-only SWAR 4-bit scatter: 2 instructions (IMAD + LOP3), zero constant-bank replays.
__device__ __forceinline__ uint32_t swar_bit4(uint32_t nib) {
    return (nib * 0x00204081u) & 0x01010101u;
}

__device__ __forceinline__ uint32_t swar_pack4(uint32_t sm16, uint32_t e4) {
    uint32_t s = ((sm16 & 0x0000FF00u) << 8) | (sm16 & 0x000000FFu);
    s = ((s & 0x00F000F0u) << 4) | (s & 0x000F000Fu);
    return ((s & 0x08080808u) << 4) | (s & 0x07070707u) | (e4 << 3);
}

__device__ __forceinline__ float dot4_fp8_bf16(uint32_t w4, __nv_bfloat162 x01, __nv_bfloat162 x23) {
    __nv_fp8x4_storage_t st = (__nv_fp8x4_storage_t)w4;
    __half2 h01 = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(st & 0xFFFFu), __NV_E4M3);
    __half2 h23 = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(st >> 16), __NV_E4M3);
    float2 wf0 = __half22float2(h01);
    float2 wf1 = __half22float2(h23);
    float2 xf0 = __bfloat1622float2(x01);
    float2 xf1 = __bfloat1622float2(x23);
    return fmaf(wf0.x, xf0.x, fmaf(wf0.y, xf0.y, fmaf(wf1.x, xf1.x, wf1.y * xf1.y)));
}

__device__ __forceinline__ uint2 unpack_tile_lane(
    const uint8_t* __restrict__ exp_headers,
    const uint32_t* __restrict__ sm_u32,
    const uint32_t* __restrict__ exp_offsets,
    const uint8_t* __restrict__ exp_payload,
    size_t t,
    int lane) {
    uint8_t hdr = exp_headers[t];
    uint8_t mode = hdr >> 4;
    uint8_t e_min = hdr & 0x0Fu;
    uint32_t off = exp_offsets[t];

    uint32_t sm4 = sm_u32[(t << 5) + lane];
    uint32_t d_lo = 0, d_hi = 0;
    if (mode >= 1) {
        uint8_t b0 = exp_payload[off + 0 * 32 + lane];
        d_lo = swar_bit4(b0 & 15u);
        d_hi = swar_bit4(b0 >> 4);
    }
    if (mode >= 2) {
        uint8_t b1 = exp_payload[off + 1 * 32 + lane];
        d_lo |= swar_bit4(b1 & 15u) << 1;
        d_hi |= swar_bit4(b1 >> 4) << 1;
    }
    if (mode >= 3) {
        uint8_t b2 = exp_payload[off + 2 * 32 + lane];
        d_lo |= swar_bit4(b2 & 15u) << 2;
        d_hi |= swar_bit4(b2 >> 4) << 2;
    }
    if (mode >= 4) {
        uint8_t b3 = exp_payload[off + 3 * 32 + lane];
        d_lo |= swar_bit4(b3 & 15u) << 3;
        d_hi |= swar_bit4(b3 >> 4) << 3;
    }
    uint32_t emin4 = (mode == 4) ? 0u : ((uint32_t)e_min * 0x01010101u);
    return make_uint2(swar_pack4(sm4 & 0xFFFFu, emin4 + d_lo), swar_pack4(sm4 >> 16, emin4 + d_hi));
}

template <bool OUT_F32>
__device__ __forceinline__ void store_val(void* __restrict__ out, size_t idx, float v) {
    if constexpr (OUT_F32) {
        reinterpret_cast<float*>(out)[idx] = v;
    } else {
        reinterpret_cast<__nv_bfloat16*>(out)[idx] = __float2bfloat16(v);
    }
}

template <bool OUT_F32>
__device__ __forceinline__ void gemv_body(
    const uint8_t* __restrict__ exp_headers,
    const uint32_t* __restrict__ sm_u32,
    const uint32_t* __restrict__ exp_offsets,
    const uint8_t* __restrict__ exp_payload,
    const float* __restrict__ scales,
    const __nv_bfloat16* __restrict__ x,
    long long x_stride,
    void* __restrict__ out,
    int M,
    int N,
    int K) {
    int row = (int)blockIdx.x * 4 + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    if (row >= N) return;

    int k_tiles = K >> 8;
    int k_blocks = K >> 7;
    int s_row = (row >> 7) * k_blocks;
    size_t row_tile_base = (size_t)row * (size_t)k_tiles;

    // Fast path for single-token decode (M == 1)
    if (M == 1) {
        float acc = 0.0f;
        const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(x);
        for (int kt = 0; kt < k_tiles; ++kt) {
            uint2 w = unpack_tile_lane(exp_headers, sm_u32, exp_offsets, exp_payload, row_tile_base + (size_t)kt, lane);
            float sc = scales[s_row + (kt << 1) + (lane >> 4)];
            const __nv_bfloat162* xm = x2 + (kt << 7) + (lane << 2);
            float p = dot4_fp8_bf16(w.x, xm[0], xm[1]) + dot4_fp8_bf16(w.y, xm[2], xm[3]);
            acc = fmaf(p, sc, acc);
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
        if (lane == 0) store_val<OUT_F32>(out, (size_t)row, acc);
        return;
    }

    // General strip loop (up to 8 rows per pass so each weight tile is unpacked once per 8 rows)
    for (int m0 = 0; m0 < M; m0 += 8) {
        int m_cur = (M - m0 < 8) ? (M - m0) : 8;
        float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

        for (int kt = 0; kt < k_tiles; ++kt) {
            uint2 w = unpack_tile_lane(exp_headers, sm_u32, exp_offsets, exp_payload, row_tile_base + (size_t)kt, lane);
            float sc = scales[s_row + (kt << 1) + (lane >> 4)];
            int k_off = (kt << 8) + (lane << 3);
            for (int mi = 0; mi < m_cur; ++mi) {
                const __nv_bfloat162* xm = reinterpret_cast<const __nv_bfloat162*>(x + (long long)(m0 + mi) * x_stride + k_off);
                float p = dot4_fp8_bf16(w.x, xm[0], xm[1]) + dot4_fp8_bf16(w.y, xm[2], xm[3]);
                acc[mi] = fmaf(p, sc, acc[mi]);
            }
        }
        for (int mi = 0; mi < m_cur; ++mi) {
            float v = acc[mi];
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, off);
            if (lane == 0) store_val<OUT_F32>(out, (size_t)(m0 + mi) * (size_t)N + (size_t)row, v);
        }
    }
}

}  // namespace

extern "C" __global__ __launch_bounds__(128) void tf_glm_ecf8_gemv_bf16(
    const uint8_t* __restrict__ exp_headers,
    const uint32_t* __restrict__ sm_u32,
    const uint32_t* __restrict__ exp_offsets,
    const uint8_t* __restrict__ exp_payload,
    const float* __restrict__ scales,
    const __nv_bfloat16* __restrict__ x,
    long long x_stride,
    void* __restrict__ out,
    int M,
    int N,
    int K) {
    gemv_body<false>(exp_headers, sm_u32, exp_offsets, exp_payload, scales, x, x_stride, out, M, N, K);
}

extern "C" __global__ __launch_bounds__(128) void tf_glm_ecf8_gemv_f32(
    const uint8_t* __restrict__ exp_headers,
    const uint32_t* __restrict__ sm_u32,
    const uint32_t* __restrict__ exp_offsets,
    const uint8_t* __restrict__ exp_payload,
    const float* __restrict__ scales,
    const __nv_bfloat16* __restrict__ x,
    long long x_stride,
    void* __restrict__ out,
    int M,
    int N,
    int K) {
    gemv_body<true>(exp_headers, sm_u32, exp_offsets, exp_payload, scales, x, x_stride, out, M, N, K);
}
