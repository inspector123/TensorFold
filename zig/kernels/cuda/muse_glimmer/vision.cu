// Muse Glimmer 1.5 CUDA Vision Tower, Projector, and Multimodal Embedding Override Kernels.

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <math.h>
#include <stdint.h>

namespace mg_vis {

__device__ __forceinline__ float bf16_to_f32(uint16_t raw) {
    return __bfloat162float(__ushort_as_bfloat16(raw));
}

__device__ __forceinline__ uint16_t f32_to_bf16(float v) {
    return __bfloat16_as_ushort(__float2bfloat16_rn(v));
}

__device__ __forceinline__ float warp_sum(float v) {
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_down_sync(0xffffffffu, v, off);
    }
    return v;
}

__device__ __forceinline__ float warp_bcast_sum(float v) {
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
    }
    return v;
}

__device__ __forceinline__ float gelu_erf(float x) {
    return 0.5f * x * (1.0f + erff(x * 0.70710678118654752f));
}

__device__ __forceinline__ int clamp_i(int v, int lo, int hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

}  // namespace mg_vis

// Patch projection (f32[N, K] @ bf16[D, K]^T) + bilinearly interpolated 2D pos embedding -> bf16[N, D].
// Grid: (ceilDiv(D, 4), N, 1), Block: (128, 1, 1) (4 warps per block).
extern "C" __global__ void __launch_bounds__(128)
tf_mg_vis_patch_embed(const float* __restrict__ pixels,
                      const uint16_t* __restrict__ W,
                      const uint16_t* __restrict__ pos_emb,
                      uint16_t* __restrict__ out,
                      uint32_t N, uint32_t K, uint32_t D,
                      uint32_t gh, uint32_t gw,
                      uint32_t pos_h, uint32_t pos_w,
                      uint32_t use_ij) {
    const uint32_t r = blockIdx.y;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t d = blockIdx.x * 4u + warp;
    if (r >= N || d >= D) return;

    const float* xr = pixels + static_cast<uint64_t>(r) * K;
    const uint16_t* wr = W + static_cast<uint64_t>(d) * K;
    float acc = 0.0f;
    for (uint32_t i = lane; i < K; i += 32u) {
        acc += xr[i] * mg_vis::bf16_to_f32(wr[i]);
    }
    acc = mg_vis::warp_sum(acc);

    if (lane == 0u) {
        const uint32_t gh_eff = (use_ij != 0u) ? gh : gw;
        const uint32_t gw_eff = (use_ij != 0u) ? gw : gh;
        const uint32_t py = r / gw_eff;
        const uint32_t px = r % gw_eff;
        const float h_pos = (static_cast<float>(py) + 0.5f) * (static_cast<float>(pos_h) / static_cast<float>(gh_eff)) - 0.5f;
        const float w_pos = (static_cast<float>(px) + 0.5f) * (static_cast<float>(pos_w) / static_cast<float>(gw_eff)) - 0.5f;
        const int hf = static_cast<int>(floorf(h_pos));
        const int wf = static_cast<int>(floorf(w_pos));
        const int hc = hf + 1;
        const int wc = wf + 1;
        const float h_frac = h_pos - static_cast<float>(hf);
        const float w_frac = w_pos - static_cast<float>(wf);

        const int ph_i = static_cast<int>(pos_h);
        const int pw_i = static_cast<int>(pos_w);
        const bool hf_ok = (hf >= 0 && hf < ph_i);
        const bool hc_ok = (hc >= 0 && hc < ph_i);
        const bool wf_ok = (wf >= 0 && wf < pw_i);
        const bool wc_ok = (wc >= 0 && wc < pw_i);

        const uint32_t hf_c = static_cast<uint32_t>(mg_vis::clamp_i(hf, 0, ph_i - 1));
        const uint32_t hc_c = static_cast<uint32_t>(mg_vis::clamp_i(hc, 0, ph_i - 1));
        const uint32_t wf_c = static_cast<uint32_t>(mg_vis::clamp_i(wf, 0, pw_i - 1));
        const uint32_t wc_c = static_cast<uint32_t>(mg_vis::clamp_i(wc, 0, pw_i - 1));

        const float w00 = (hf_ok && wf_ok) ? ((1.0f - h_frac) * (1.0f - w_frac)) : 0.0f;
        const float w01 = (hf_ok && wc_ok) ? ((1.0f - h_frac) * w_frac) : 0.0f;
        const float w10 = (hc_ok && wf_ok) ? (h_frac * (1.0f - w_frac)) : 0.0f;
        const float w11 = (hc_ok && wc_ok) ? (h_frac * w_frac) : 0.0f;

        const uint64_t i00 = static_cast<uint64_t>(hf_c * pos_w + wf_c) * D + d;
        const uint64_t i01 = static_cast<uint64_t>(hf_c * pos_w + wc_c) * D + d;
        const uint64_t i10 = static_cast<uint64_t>(hc_c * pos_w + wf_c) * D + d;
        const uint64_t i11 = static_cast<uint64_t>(hc_c * pos_w + wc_c) * D + d;

        const float pval =
            w00 * mg_vis::bf16_to_f32(pos_emb[i00]) +
            w01 * mg_vis::bf16_to_f32(pos_emb[i01]) +
            w10 * mg_vis::bf16_to_f32(pos_emb[i10]) +
            w11 * mg_vis::bf16_to_f32(pos_emb[i11]);
        out[static_cast<uint64_t>(r) * D + d] = mg_vis::f32_to_bf16(acc + pval);
    }
}

// Standard FP32 LayerNorm: y = ((x - mean) * rsqrt(var + eps)) * w + b.
// Grid: (rows, 1, 1), Block: (256, 1, 1).
extern "C" __global__ void __launch_bounds__(256)
tf_mg_vis_layer_norm(const uint16_t* __restrict__ X,
                     const uint16_t* __restrict__ W,
                     const uint16_t* __restrict__ B,
                     uint16_t* __restrict__ Y,
                     uint32_t rows, uint32_t D, float eps) {
    const uint32_t row = blockIdx.x;
    if (row >= rows) return;
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint16_t* xr = X + static_cast<uint64_t>(row) * D;
    uint16_t* yr = Y + static_cast<uint64_t>(row) * D;

    __shared__ float sm[10];

    float sum = 0.0f;
    for (uint32_t d = tid; d < D; d += 256u) sum += mg_vis::bf16_to_f32(xr[d]);
    sum = mg_vis::warp_sum(sum);
    if (lane == 0u) sm[warp] = sum;
    __syncthreads();
    if (warp == 0u) {
        float v = (lane < 8u) ? sm[lane] : 0.0f;
        v = mg_vis::warp_sum(v);
        if (lane == 0u) sm[8] = v / static_cast<float>(D);
    }
    __syncthreads();
    const float mean = sm[8];

    float vsum = 0.0f;
    for (uint32_t d = tid; d < D; d += 256u) {
        const float diff = mg_vis::bf16_to_f32(xr[d]) - mean;
        vsum += diff * diff;
    }
    vsum = mg_vis::warp_sum(vsum);
    if (lane == 0u) sm[warp] = vsum;
    __syncthreads();
    if (warp == 0u) {
        float v = (lane < 8u) ? sm[lane] : 0.0f;
        v = mg_vis::warp_sum(v);
        if (lane == 0u) sm[9] = rsqrtf(v / static_cast<float>(D) + eps);
    }
    __syncthreads();
    const float inv = sm[9];

    for (uint32_t d = tid; d < D; d += 256u) {
        const float n = (mg_vis::bf16_to_f32(xr[d]) - mean) * inv;
        yr[d] = mg_vis::f32_to_bf16(n * mg_vis::bf16_to_f32(W[d]) + mg_vis::bf16_to_f32(B[d]));
    }
}

// Weightless FP32 RMSNorm (perception_emb_norm): y = x * rsqrt(mean(x^2) + eps).
// Grid: (rows, 1, 1), Block: (256, 1, 1).
extern "C" __global__ void __launch_bounds__(256)
tf_mg_vis_rms_norm_weightless(const uint16_t* __restrict__ X,
                              uint16_t* __restrict__ Y,
                              uint32_t rows, uint32_t D, float eps) {
    const uint32_t row = blockIdx.x;
    if (row >= rows) return;
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint16_t* xr = X + static_cast<uint64_t>(row) * D;
    uint16_t* yr = Y + static_cast<uint64_t>(row) * D;

    __shared__ float sm[8];
    float ssq = 0.0f;
    for (uint32_t d = tid; d < D; d += 256u) {
        const float v = mg_vis::bf16_to_f32(xr[d]);
        ssq += v * v;
    }
    ssq = mg_vis::warp_sum(ssq);
    if (lane == 0u) sm[warp] = ssq;
    __syncthreads();
    if (warp == 0u) {
        float v = (lane < 8u) ? sm[lane] : 0.0f;
        v = mg_vis::warp_sum(v);
        if (lane == 0u) sm[0] = rsqrtf(v / static_cast<float>(D) + eps);
    }
    __syncthreads();
    const float inv = sm[0];

    for (uint32_t d = tid; d < D; d += 256u) {
        yr[d] = mg_vis::f32_to_bf16(mg_vis::bf16_to_f32(xr[d]) * inv);
    }
}

// In-place y[r, d] += b[d]. Grid: (ceilDiv(D, 32), ceilDiv(rows, 8), 1), Block: (32, 8, 1).
extern "C" __global__ void __launch_bounds__(256)
tf_mg_vis_add_bias(uint16_t* __restrict__ Y, const uint16_t* __restrict__ B,
                   uint32_t rows, uint32_t D) {
    const uint32_t d = blockIdx.x * 32u + threadIdx.x;
    const uint32_t r = blockIdx.y * 8u + threadIdx.y;
    if (d >= D || r >= rows) return;
    const uint64_t i = static_cast<uint64_t>(r) * D + d;
    Y[i] = mg_vis::f32_to_bf16(mg_vis::bf16_to_f32(Y[i]) + mg_vis::bf16_to_f32(B[d]));
}

// In-place y[r, d] = gelu_erf(y[r, d] + b[d]).
extern "C" __global__ void __launch_bounds__(256)
tf_mg_vis_bias_gelu(uint16_t* __restrict__ Y, const uint16_t* __restrict__ B,
                    uint32_t rows, uint32_t D) {
    const uint32_t d = blockIdx.x * 32u + threadIdx.x;
    const uint32_t r = blockIdx.y * 8u + threadIdx.y;
    if (d >= D || r >= rows) return;
    const uint64_t i = static_cast<uint64_t>(r) * D + d;
    Y[i] = mg_vis::f32_to_bf16(mg_vis::gelu_erf(mg_vis::bf16_to_f32(Y[i]) + mg_vis::bf16_to_f32(B[d])));
}

// In-place y[r, d] = gelu_erf(y[r, d]) (no bias, for vision_adapter).
extern "C" __global__ void __launch_bounds__(256)
tf_mg_vis_gelu(uint16_t* __restrict__ Y, uint32_t rows, uint32_t D) {
    const uint32_t d = blockIdx.x * 32u + threadIdx.x;
    const uint32_t r = blockIdx.y * 8u + threadIdx.y;
    if (d >= D || r >= rows) return;
    const uint64_t i = static_cast<uint64_t>(r) * D + d;
    Y[i] = mg_vis::f32_to_bf16(mg_vis::gelu_erf(mg_vis::bf16_to_f32(Y[i])));
}

// Residual update: res[r, d] = res[r, d] + upd[r, d] + b[d].
extern "C" __global__ void __launch_bounds__(256)
tf_mg_vis_bias_res_add(uint16_t* __restrict__ res,
                       const uint16_t* __restrict__ upd,
                       const uint16_t* __restrict__ B,
                       uint32_t rows, uint32_t D) {
    const uint32_t d = blockIdx.x * 32u + threadIdx.x;
    const uint32_t r = blockIdx.y * 8u + threadIdx.y;
    if (d >= D || r >= rows) return;
    const uint64_t i = static_cast<uint64_t>(r) * D + d;
    res[i] = mg_vis::f32_to_bf16(mg_vis::bf16_to_f32(res[i]) + mg_vis::bf16_to_f32(upd[i]) + mg_vis::bf16_to_f32(B[d]));
}

// Row permutation: out[r, d] = in[perm[r], d] (D multiple of 4).
// Grid: (ceilDiv(D/4, 32), ceilDiv(rows, 8), 1), Block: (32, 8, 1).
extern "C" __global__ void __launch_bounds__(256)
tf_mg_vis_permute(const uint16_t* __restrict__ src,
                  uint16_t* __restrict__ dst,
                  const uint32_t* __restrict__ perm,
                  uint32_t rows, uint32_t D) {
    const uint32_t d4 = D >> 2;
    const uint32_t gx = blockIdx.x * 32u + threadIdx.x;
    const uint32_t gy = blockIdx.y * 8u + threadIdx.y;
    if (gx >= d4 || gy >= rows) return;
    const uint32_t sr = perm[gy];
    const uint2* s2 = reinterpret_cast<const uint2*>(src + static_cast<uint64_t>(sr) * D);
    uint2* o2 = reinterpret_cast<uint2*>(dst + static_cast<uint64_t>(gy) * D);
    o2[gx] = s2[gx];
}

// In-place NeoX half-split 2D RoPE on Q and K ([rows, n_heads, head_dim]).
// Grid: (ceilDiv(n_heads * half_dim, 32), ceilDiv(rows, 8), 1), Block: (32, 8, 1).
extern "C" __global__ void __launch_bounds__(256)
tf_mg_vis_rope2d(uint16_t* __restrict__ Q,
                 uint16_t* __restrict__ K,
                 const float* __restrict__ cos_tbl,
                 const float* __restrict__ sin_tbl,
                 uint32_t rows, uint32_t n_heads, uint32_t head_dim, uint32_t half_dim) {
    const uint32_t total = n_heads * half_dim;
    const uint32_t gx = blockIdx.x * 32u + threadIdx.x;
    const uint32_t gy = blockIdx.y * 8u + threadIdx.y;
    if (gx >= total || gy >= rows) return;
    const uint32_t h = gx / half_dim;
    const uint32_t d = gx % half_dim;
    const uint64_t row_base = static_cast<uint64_t>(gy) * (n_heads * head_dim) + static_cast<uint64_t>(h) * head_dim;
    const uint64_t cs_idx = static_cast<uint64_t>(gy) * half_dim + d;
    const float c = cos_tbl[cs_idx];
    const float s = sin_tbl[cs_idx];

    const float q0 = mg_vis::bf16_to_f32(Q[row_base + d]);
    const float q1 = mg_vis::bf16_to_f32(Q[row_base + d + half_dim]);
    Q[row_base + d] = mg_vis::f32_to_bf16(q0 * c - q1 * s);
    Q[row_base + d + half_dim] = mg_vis::f32_to_bf16(q1 * c + q0 * s);

    const float k0 = mg_vis::bf16_to_f32(K[row_base + d]);
    const float k1 = mg_vis::bf16_to_f32(K[row_base + d + half_dim]);
    K[row_base + d] = mg_vis::f32_to_bf16(k0 * c - k1 * s);
    K[row_base + d + half_dim] = mg_vis::f32_to_bf16(k1 * c + k0 * s);
}

// Bidirectional tiled FlashAttention for ViT (head_dim = 96, 16 heads).
// Grid: (n_heads, ceilDiv(rows, 4), 1), Block: (128, 1, 1) (4 warps per block).
extern "C" __global__ void __launch_bounds__(128)
tf_mg_vis_attn(const uint16_t* __restrict__ Q,
               const uint16_t* __restrict__ K,
               const uint16_t* __restrict__ V,
               uint16_t* __restrict__ O,
               const uint32_t* __restrict__ seg_bounds,
               uint32_t rows, uint32_t n_heads, uint32_t head_dim,
               uint32_t full_attn, float sm_scale) {
    (void)head_dim;  // fixed 96 (3 * 32)
    const uint32_t h = blockIdx.x;
    const uint32_t row0 = blockIdx.y * 4u;
    if (h >= n_heads || row0 >= rows) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t r = row0 + warp;
    const bool valid = (r < rows);
    const uint32_t H = n_heads * 96u;
    const uint32_t h_off = h * 96u;

    uint32_t my_start = 0u;
    uint32_t my_end = rows;
    if (full_attn == 0u && valid) {
        my_start = seg_bounds[static_cast<uint64_t>(r) * 2u];
        my_end = seg_bounds[static_cast<uint64_t>(r) * 2u + 1u];
    }

    uint32_t k_start = 0u;
    uint32_t k_end = rows;
    if (full_attn == 0u) {
        k_start = rows;
        k_end = 0u;
        for (uint32_t q = 0u; q < 4u; ++q) {
            if (row0 + q < rows) {
                const uint32_t s0 = seg_bounds[static_cast<uint64_t>(row0 + q) * 2u];
                const uint32_t s1 = seg_bounds[static_cast<uint64_t>(row0 + q) * 2u + 1u];
                if (s0 < k_start) k_start = s0;
                if (s1 > k_end) k_end = s1;
            }
        }
    }

    float q0 = 0.0f, q1 = 0.0f, q2 = 0.0f;
    if (valid) {
        const uint16_t* qp = Q + static_cast<uint64_t>(r) * H + h_off;
        q0 = mg_vis::bf16_to_f32(qp[lane]) * sm_scale;
        q1 = mg_vis::bf16_to_f32(qp[lane + 32u]) * sm_scale;
        q2 = mg_vis::bf16_to_f32(qp[lane + 64u]) * sm_scale;
    }

    float m = -INFINITY;
    float l = 0.0f;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f;

    __shared__ uint16_t tk[16][96];
    __shared__ uint16_t tv[16][96];

    for (uint32_t kb = k_start; kb < k_end; kb += 16u) {
        const uint32_t tile_len = (k_end - kb < 16u) ? (k_end - kb) : 16u;
        const uint32_t total_elems = tile_len * 96u;
        for (uint32_t idx = tid; idx < total_elems; idx += 128u) {
            const uint32_t kk = idx / 96u;
            const uint32_t dd = idx % 96u;
            const uint64_t off = static_cast<uint64_t>(kb + kk) * H + h_off + dd;
            tk[kk][dd] = K[off];
            tv[kk][dd] = V[off];
        }
        __syncthreads();

        if (valid) {
            for (uint32_t kk = 0u; kk < tile_len; ++kk) {
                const uint32_t k_idx = kb + kk;
                if (k_idx < my_start || k_idx >= my_end) continue;
                const float partial =
                    q0 * mg_vis::bf16_to_f32(tk[kk][lane]) +
                    q1 * mg_vis::bf16_to_f32(tk[kk][lane + 32u]) +
                    q2 * mg_vis::bf16_to_f32(tk[kk][lane + 64u]);
                const float score = mg_vis::warp_bcast_sum(partial);
                const float m_new = fmaxf(m, score);
                const float alpha = (m == -INFINITY) ? 0.0f : expf(m - m_new);
                const float p = expf(score - m_new);
                l = l * alpha + p;
                a0 = a0 * alpha + p * mg_vis::bf16_to_f32(tv[kk][lane]);
                a1 = a1 * alpha + p * mg_vis::bf16_to_f32(tv[kk][lane + 32u]);
                a2 = a2 * alpha + p * mg_vis::bf16_to_f32(tv[kk][lane + 64u]);
                m = m_new;
            }
        }
        __syncthreads();
    }

    if (valid) {
        const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
        uint16_t* op = O + static_cast<uint64_t>(r) * H + h_off;
        op[lane] = mg_vis::f32_to_bf16(a0 * inv_l);
        op[lane + 32u] = mg_vis::f32_to_bf16(a1 * inv_l);
        op[lane + 64u] = mg_vis::f32_to_bf16(a2 * inv_l);
    }
}

// Video spatial 2x2 average pooling in FP32: [gh * gw, D] -> [(gh/2) * (gw/2), D].
// Grid: (ceilDiv(D, 32), ceilDiv((gh/2) * (gw/2), 8), 1), Block: (32, 8, 1).
extern "C" __global__ void __launch_bounds__(256)
tf_mg_vis_video_pool(const uint16_t* __restrict__ src,
                     uint16_t* __restrict__ dst,
                     uint32_t gh, uint32_t gw, uint32_t D) {
    const uint32_t oh = gh >> 1;
    const uint32_t ow = gw >> 1;
    const uint32_t n_out = oh * ow;
    const uint32_t gx = blockIdx.x * 32u + threadIdx.x;
    const uint32_t gy = blockIdx.y * 8u + threadIdx.y;
    if (gx >= D || gy >= n_out) return;
    const uint32_t ry = gy / ow;
    const uint32_t rx = gy % ow;
    const uint64_t r00 = static_cast<uint64_t>((ry * 2u) * gw + (rx * 2u)) * D + gx;
    const uint64_t r01 = static_cast<uint64_t>((ry * 2u) * gw + (rx * 2u + 1u)) * D + gx;
    const uint64_t r10 = static_cast<uint64_t>((ry * 2u + 1u) * gw + (rx * 2u)) * D + gx;
    const uint64_t r11 = static_cast<uint64_t>((ry * 2u + 1u) * gw + (rx * 2u + 1u)) * D + gx;
    const float avg = 0.25f * (
        mg_vis::bf16_to_f32(src[r00]) +
        mg_vis::bf16_to_f32(src[r01]) +
        mg_vis::bf16_to_f32(src[r10]) +
        mg_vis::bf16_to_f32(src[r11]));
    dst[static_cast<uint64_t>(gy) * D + gx] = mg_vis::f32_to_bf16(avg);
}

// 2x2 channel-major pixel shuffle: [gh * gw, D] -> [(gh/2) * (gw/2), D * 4].
// Grid: (ceilDiv(D, 32), ceilDiv((gh/2) * (gw/2), 8), 1), Block: (32, 8, 1).
extern "C" __global__ void __launch_bounds__(256)
tf_mg_vis_pixel_shuffle(const uint16_t* __restrict__ src,
                        uint16_t* __restrict__ dst,
                        uint32_t gh, uint32_t gw, uint32_t D) {
    const uint32_t oh = gh >> 1;
    const uint32_t ow = gw >> 1;
    const uint32_t n_out = oh * ow;
    const uint32_t gx = blockIdx.x * 32u + threadIdx.x;
    const uint32_t gy = blockIdx.y * 8u + threadIdx.y;
    if (gx >= D || gy >= n_out) return;
    const uint32_t ty = gy / ow;
    const uint32_t tx = gy % ow;
    const uint32_t c = gx;
    const uint16_t v0 = src[static_cast<uint64_t>((ty * 2u) * gw + (tx * 2u)) * D + c];
    const uint16_t v1 = src[static_cast<uint64_t>((ty * 2u) * gw + (tx * 2u + 1u)) * D + c];
    const uint16_t v2 = src[static_cast<uint64_t>((ty * 2u + 1u) * gw + (tx * 2u)) * D + c];
    const uint16_t v3 = src[static_cast<uint64_t>((ty * 2u + 1u) * gw + (tx * 2u + 1u)) * D + c];
    uint16_t* op = dst + static_cast<uint64_t>(gy) * (D * 4u) + static_cast<uint64_t>(c) * 4u;
    op[0] = v0;
    op[1] = v1;
    op[2] = v2;
    op[3] = v3;
}

// Copies `count` rows of D bf16 vision embeddings into FP32 residual rows `dst[dst_row + r]`.
// Grid: (ceilDiv(D, 32), ceilDiv(count, 8), 1), Block: (32, 8, 1).
extern "C" __global__ void __launch_bounds__(256)
tf_mg_vis_embed_override(const uint16_t* __restrict__ src,
                         float* __restrict__ dst,
                         uint32_t count, uint32_t D,
                         uint32_t src_row, uint32_t dst_row,
                         int is_fp16) {
    const uint32_t d = blockIdx.x * 32u + threadIdx.x;
    const uint32_t r = blockIdx.y * 8u + threadIdx.y;
    if (d >= D || r >= count) return;
    const float v = mg_vis::bf16_to_f32(src[static_cast<uint64_t>(src_row + r) * D + d]);
    dst[static_cast<uint64_t>(dst_row + r) * D + d] =
        is_fp16 ? __half2float(__float2half_rn(v)) : v;
}
