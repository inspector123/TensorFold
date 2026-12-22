// Clean-room Tensor-Core (mma.m16n8k16) GQA FlashAttention-2 + striped Split-KV (sm_80..sm_121, 0-spill, 0-ULP exact).
#pragma once

#include <cuda_bf16.h>
#include <math.h>
#include <stdint.h>

#include "common/qmm_frag.cuh"

namespace mg_attn {

constexpr int kMmaDimPad = 136;

__device__ __forceinline__ uint32_t pack_bf16x2(float a, float b) {
    uint32_t out;
    asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(out) : "f"(a), "f"(b));
    return out;
}

__device__ __forceinline__ void mma_m16n8k16_bf16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
    float d[4] = { d0, d1, d2, d3 };
    qmm_frag::mma(d, a0, a1, a2, a3, b0, b1);
    d0 = d[0];
    d1 = d[1];
    d2 = d[2];
    d3 = d[3];
}

}  // namespace mg_attn

// Unified BF16 Tensor-Core GQA FlashAttention-2 (splits=1 prefill; striped t%splits==sp Split-KV for 0-ULP M=1==M=16).
extern "C" __global__ void __launch_bounds__(128)
tf_mg_gqa_flash_mma(const uint16_t* __restrict__ q, const uint16_t* __restrict__ k_cache,
                    const uint16_t* __restrict__ v_cache, const uint16_t* __restrict__ gate,
                    uint16_t* __restrict__ out, float* __restrict__ part_o,
                    float* __restrict__ part_m, float* __restrict__ part_l,
                    const int64_t* __restrict__ positions, const uint16_t* __restrict__ tree_masks,
                    const int64_t* __restrict__ tree_base_dev, int rows, int q_heads, int kv_heads,
                    int64_t kv_slots, int ring_window, int splits, float sm_scale) {
    __shared__ uint16_t s_q[4][16][mg_attn::kMmaDimPad];
    __shared__ uint16_t s_kv[32][mg_attn::kMmaDimPad];
    __shared__ int64_t s_pos[16];
    __shared__ uint16_t s_mask[16];
    __shared__ uint8_t s_anc[16];

    const int group = q_heads / kv_heads;
    const int sub_groups = (group + 3) >> 2;
    const int bx = static_cast<int>(blockIdx.x);
    const int kvh = bx / sub_groups;
    const int sg = bx - kvh * sub_groups;
    const int m0 = static_cast<int>(blockIdx.y) * 16;
    const int sp = static_cast<int>(blockIdx.z);
    if (kvh >= kv_heads || m0 >= rows) return;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int local_qh = sg * 4 + warp;
    const bool valid_head = (local_qh < group);
    const int q_head = kvh * group + local_qh;

    if (tid < 16) {
        const int r = m0 + tid;
        s_pos[tid] = (r < rows) ? positions[r] : positions[rows - 1];
        s_mask[tid] = (tree_masks != nullptr && r < rows) ? tree_masks[r] : 0u;
    }
    for (int idx = lane; idx < 256; idx += 32) {
        const int r = idx >> 4;
        const int c8 = idx & 15;
        const int gr = m0 + r;
        uint4* dst = reinterpret_cast<uint4*>(&s_q[warp][r][c8 * 8]);
        if (valid_head && gr < rows) {
            const int64_t q_off = (static_cast<int64_t>(gr) * q_heads + q_head) * mg_attn::kHeadDim + c8 * 8;
            *dst = __ldg(reinterpret_cast<const uint4*>(q + q_off));
        } else {
            *dst = make_uint4(0u, 0u, 0u, 0u);
        }
    }
    __syncthreads();

    const int valid_rows = min(16, rows - m0);
    int64_t p_min = s_pos[0];
    int64_t p_max = s_pos[0];
    for (int r = 1; r < valid_rows; ++r) {
        if (s_pos[r] < p_min) p_min = s_pos[r];
        if (s_pos[r] > p_max) p_max = s_pos[r];
    }
    const int64_t lo_min = (ring_window > 0 && p_min + 1 > ring_window) ? (p_min + 1 - ring_window) : 0;
    const int64_t t_base = (tree_masks != nullptr) ? tree_base_dev[0] : 0;
    const int64_t hi_max = p_max + 1;
    const int64_t t_first = lo_min >> 5;
    const int64_t t_serial_last = (hi_max + 31) >> 5;
    const int64_t t_last = (tree_masks != nullptr) ? (t_base >> 5) : t_serial_last;

    const int r0 = m0 + g;
    const int r1 = m0 + g + 8;
    const int64_t pos0 = (r0 < rows) ? s_pos[g] : -1;
    const int64_t pos1 = (r1 < rows) ? s_pos[g + 8] : -1;
    const int64_t lo0 = (ring_window > 0 && pos0 + 1 > ring_window) ? (pos0 + 1 - ring_window) : 0;
    const int64_t lo1 = (ring_window > 0 && pos1 + 1 > ring_window) ? (pos1 + 1 - ring_window) : 0;


    float O[16][4];
#pragma unroll
    for (int di = 0; di < 16; ++di) {
        O[di][0] = 0.0f; O[di][1] = 0.0f; O[di][2] = 0.0f; O[di][3] = 0.0f;
    }
    float m0_row = -INFINITY, m1_row = -INFINITY;
    float l0_row = 0.0f, l1_row = 0.0f;

    int64_t tile = t_first;
    const int64_t rem = tile % splits;
    tile += (rem <= sp) ? (sp - rem) : (splits - rem + sp);

    for (; tile < t_last; tile += splits) {
        const int64_t kv_base = tile << 5;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int idx = i * 128 + tid;
            const int kr = idx >> 4;
            const int c8 = idx & 15;
            const int64_t kv_pos = kv_base + kr;
            uint4* dst = reinterpret_cast<uint4*>(&s_kv[kr][c8 * 8]);
            if (kv_pos >= lo_min && kv_pos < hi_max) {
                const int64_t slot = (ring_window > 0) ? (kv_pos % kv_slots) : kv_pos;
                const int64_t off = (slot * kv_heads + kvh) * mg_attn::kHeadDim + c8 * 8;
                *dst = __ldg(reinterpret_cast<const uint4*>(k_cache + off));
            } else {
                *dst = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();

        float S[4][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f},
                         {0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
        if (valid_head) {
#pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                const int k_off = ks * 16;
                const uint32_t* qr0 = reinterpret_cast<const uint32_t*>(&s_q[warp][g][k_off]);
                const uint32_t* qr8 = reinterpret_cast<const uint32_t*>(&s_q[warp][g + 8][k_off]);
                const uint32_t a0 = qr0[t], a1 = qr8[t], a2 = qr0[t + 4], a3 = qr8[t + 4];
#pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    const uint32_t* kr = reinterpret_cast<const uint32_t*>(&s_kv[ni * 8 + g][k_off]);
                    mg_attn::mma_m16n8k16_bf16(S[ni][0], S[ni][1], S[ni][2], S[ni][3], a0, a1, a2, a3, kr[t], kr[t + 4]);
                }
            }
        }

        uint32_t pa[2][4] = {{0u, 0u, 0u, 0u}, {0u, 0u, 0u, 0u}};
        if (valid_head) {
            float m_tile0 = -INFINITY;
            float m_tile1 = -INFINITY;
#pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const int64_t c0 = kv_base + ni * 8 + t * 2;
                const int64_t c1 = c0 + 1;
                const bool ok00 = (r0 < rows && c0 >= lo0 && c0 <= pos0);
                const bool ok01 = (r0 < rows && c1 >= lo0 && c1 <= pos0);
                const bool ok10 = (r1 < rows && c0 >= lo1 && c0 <= pos1);
                const bool ok11 = (r1 < rows && c1 >= lo1 && c1 <= pos1);
                S[ni][0] = ok00 ? __fmul_rn(S[ni][0], sm_scale) : -INFINITY;
                S[ni][1] = ok01 ? __fmul_rn(S[ni][1], sm_scale) : -INFINITY;
                S[ni][2] = ok10 ? __fmul_rn(S[ni][2], sm_scale) : -INFINITY;
                S[ni][3] = ok11 ? __fmul_rn(S[ni][3], sm_scale) : -INFINITY;
                m_tile0 = fmaxf(m_tile0, fmaxf(S[ni][0], S[ni][1]));
                m_tile1 = fmaxf(m_tile1, fmaxf(S[ni][2], S[ni][3]));
            }
            m_tile0 = fmaxf(m_tile0, __shfl_xor_sync(0xffffffffu, m_tile0, 1));
            m_tile0 = fmaxf(m_tile0, __shfl_xor_sync(0xffffffffu, m_tile0, 2));
            m_tile1 = fmaxf(m_tile1, __shfl_xor_sync(0xffffffffu, m_tile1, 1));
            m_tile1 = fmaxf(m_tile1, __shfl_xor_sync(0xffffffffu, m_tile1, 2));

            const float m_new0 = fmaxf(m0_row, m_tile0);
            const float m_new1 = fmaxf(m1_row, m_tile1);
            const float rs0 = (m0_row == -INFINITY) ? 0.0f : ((m_new0 == m0_row) ? 1.0f : mg_attn::tf_exp(__fsub_rn(m0_row, m_new0)));
            const float rs1 = (m1_row == -INFINITY) ? 0.0f : ((m_new1 == m1_row) ? 1.0f : mg_attn::tf_exp(__fsub_rn(m1_row, m_new1)));
            if (rs0 != 1.0f) {
#pragma unroll
                for (int di = 0; di < 16; ++di) {
                    O[di][0] = __fmul_rn(O[di][0], rs0);
                    O[di][1] = __fmul_rn(O[di][1], rs0);
                }
            }
            if (rs1 != 1.0f) {
#pragma unroll
                for (int di = 0; di < 16; ++di) {
                    O[di][2] = __fmul_rn(O[di][2], rs1);
                    O[di][3] = __fmul_rn(O[di][3], rs1);
                }
            }
            float l_tile0 = 0.0f;
            float l_tile1 = 0.0f;
#pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                const int n0 = ks * 2;
                const int n1 = n0 + 1;
                const float p00 = isfinite(S[n0][0]) ? mg_attn::tf_exp(__fsub_rn(S[n0][0], m_new0)) : 0.0f;
                const float p01 = isfinite(S[n0][1]) ? mg_attn::tf_exp(__fsub_rn(S[n0][1], m_new0)) : 0.0f;
                const float p02 = isfinite(S[n0][2]) ? mg_attn::tf_exp(__fsub_rn(S[n0][2], m_new1)) : 0.0f;
                const float p03 = isfinite(S[n0][3]) ? mg_attn::tf_exp(__fsub_rn(S[n0][3], m_new1)) : 0.0f;
                const float p10 = isfinite(S[n1][0]) ? mg_attn::tf_exp(__fsub_rn(S[n1][0], m_new0)) : 0.0f;
                const float p11 = isfinite(S[n1][1]) ? mg_attn::tf_exp(__fsub_rn(S[n1][1], m_new0)) : 0.0f;
                const float p12 = isfinite(S[n1][2]) ? mg_attn::tf_exp(__fsub_rn(S[n1][2], m_new1)) : 0.0f;
                const float p13 = isfinite(S[n1][3]) ? mg_attn::tf_exp(__fsub_rn(S[n1][3], m_new1)) : 0.0f;
                l_tile0 = __fadd_rn(l_tile0, __fadd_rn(__fadd_rn(p00, p01), __fadd_rn(p10, p11)));
                l_tile1 = __fadd_rn(l_tile1, __fadd_rn(__fadd_rn(p02, p03), __fadd_rn(p12, p13)));
                pa[ks][0] = mg_attn::pack_bf16x2(p00, p01);
                pa[ks][1] = mg_attn::pack_bf16x2(p02, p03);
                pa[ks][2] = mg_attn::pack_bf16x2(p10, p11);
                pa[ks][3] = mg_attn::pack_bf16x2(p12, p13);
            }
            l_tile0 = __fadd_rn(l_tile0, __shfl_xor_sync(0xffffffffu, l_tile0, 1));
            l_tile0 = __fadd_rn(l_tile0, __shfl_xor_sync(0xffffffffu, l_tile0, 2));
            l_tile1 = __fadd_rn(l_tile1, __shfl_xor_sync(0xffffffffu, l_tile1, 1));
            l_tile1 = __fadd_rn(l_tile1, __shfl_xor_sync(0xffffffffu, l_tile1, 2));
            l0_row = __fmaf_rn(l0_row, rs0, l_tile0);
            l1_row = __fmaf_rn(l1_row, rs1, l_tile1);
            m0_row = m_new0;
            m1_row = m_new1;
        }
        __syncthreads();

#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int idx = i * 128 + tid;
            const int kr = idx >> 4;
            const int c8 = idx & 15;
            const int64_t kv_pos = kv_base + kr;
            uint4* dst = reinterpret_cast<uint4*>(&s_kv[kr][c8 * 8]);
            if (kv_pos >= lo_min && kv_pos < hi_max) {
                const int64_t slot = (ring_window > 0) ? (kv_pos % kv_slots) : kv_pos;
                const int64_t off = (slot * kv_heads + kvh) * mg_attn::kHeadDim + c8 * 8;
                *dst = __ldg(reinterpret_cast<const uint4*>(v_cache + off));
            } else {
                *dst = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();

        if (valid_head) {
#pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                const int k0 = ks * 16 + t * 2;
                const int k8 = k0 + 8;
#pragma unroll
                for (int di = 0; di < 16; ++di) {
                    const int col = di * 8 + g;
                    const uint32_t b0 = static_cast<uint32_t>(s_kv[k0][col]) | (static_cast<uint32_t>(s_kv[k0 + 1][col]) << 16);
                    const uint32_t b1 = static_cast<uint32_t>(s_kv[k8][col]) | (static_cast<uint32_t>(s_kv[k8 + 1][col]) << 16);
                    mg_attn::mma_m16n8k16_bf16(O[di][0], O[di][1], O[di][2], O[di][3],
                                               pa[ks][0], pa[ks][1], pa[ks][2], pa[ks][3], b0, b1);
                }
            }
        }
        __syncthreads();
    }

    // 0-ULP exact tree tail: cover all tree nodes via leaf ancestor paths mapped to exact serial M=1 KV columns.
    if (tree_masks != nullptr) {
        const int64_t t_tail_start = (t_first > t_last) ? t_first : t_last;
        for (int64_t t_tail = t_tail_start; t_tail < t_serial_last; ++t_tail) {
            if ((t_tail % splits) != sp) continue;
            const int64_t kv_base = t_tail << 5;
            uint16_t done_rows = 0u;
            for (int leaf = rows - 1; leaf >= 0; --leaf) {
                if ((done_rows >> leaf) & 1u) continue;
                const uint16_t lm = s_mask[leaf];
                const uint16_t cover = static_cast<uint16_t>(lm & ~done_rows);
                done_rows |= cover;
                const int64_t leaf_pos = s_pos[leaf];
                if (leaf_pos < kv_base) continue;
                if (tid == 0) {
                    int na = 0;
                    for (int j = 0; j < rows; ++j) {
                        if ((lm >> j) & 1u) s_anc[na++] = static_cast<uint8_t>(j);
                    }
                }
                __syncthreads();
                const bool act0 = (r0 < rows) && (((cover >> r0) & 1u) != 0u);
                const bool act1 = (r1 < rows) && (((cover >> r1) & 1u) != 0u);
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int idx = i * 128 + tid;
                    const int kr = idx >> 4;
                    const int c8 = idx & 15;
                    const int64_t spos = kv_base + kr;
                    uint4* dst = reinterpret_cast<uint4*>(&s_kv[kr][c8 * 8]);
                    if (spos >= lo_min && spos <= leaf_pos) {
                        const int64_t phys = (spos < t_base) ? spos : (t_base + s_anc[spos - t_base]);
                        const int64_t slot = (ring_window > 0) ? (phys % kv_slots) : phys;
                        const int64_t off = (slot * kv_heads + kvh) * mg_attn::kHeadDim + c8 * 8;
                        *dst = __ldg(reinterpret_cast<const uint4*>(k_cache + off));
                    } else {
                        *dst = make_uint4(0u, 0u, 0u, 0u);
                    }
                }
                __syncthreads();

                float S[4][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f},
                                 {0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
                if (valid_head) {
#pragma unroll
                    for (int ks = 0; ks < 8; ++ks) {
                        const int k_off = ks * 16;
                        const uint32_t* qr0 = reinterpret_cast<const uint32_t*>(&s_q[warp][g][k_off]);
                        const uint32_t* qr8 = reinterpret_cast<const uint32_t*>(&s_q[warp][g + 8][k_off]);
                        const uint32_t a0 = qr0[t], a1 = qr8[t], a2 = qr0[t + 4], a3 = qr8[t + 4];
#pragma unroll
                        for (int ni = 0; ni < 4; ++ni) {
                            const uint32_t* kr = reinterpret_cast<const uint32_t*>(&s_kv[ni * 8 + g][k_off]);
                            mg_attn::mma_m16n8k16_bf16(S[ni][0], S[ni][1], S[ni][2], S[ni][3], a0, a1, a2, a3, kr[t], kr[t + 4]);
                        }
                    }
                }

                uint32_t pa[2][4] = {{0u, 0u, 0u, 0u}, {0u, 0u, 0u, 0u}};
                if (valid_head) {
                    float m_tile0 = -INFINITY, m_tile1 = -INFINITY;
#pragma unroll
                    for (int ni = 0; ni < 4; ++ni) {
                        const int64_t c0 = kv_base + ni * 8 + t * 2;
                        const int64_t c1 = c0 + 1;
                        S[ni][0] = (act0 && c0 >= lo0 && c0 <= pos0) ? __fmul_rn(S[ni][0], sm_scale) : -INFINITY;
                        S[ni][1] = (act0 && c1 >= lo0 && c1 <= pos0) ? __fmul_rn(S[ni][1], sm_scale) : -INFINITY;
                        S[ni][2] = (act1 && c0 >= lo1 && c0 <= pos1) ? __fmul_rn(S[ni][2], sm_scale) : -INFINITY;
                        S[ni][3] = (act1 && c1 >= lo1 && c1 <= pos1) ? __fmul_rn(S[ni][3], sm_scale) : -INFINITY;
                        m_tile0 = fmaxf(m_tile0, fmaxf(S[ni][0], S[ni][1]));
                        m_tile1 = fmaxf(m_tile1, fmaxf(S[ni][2], S[ni][3]));
                    }
                    m_tile0 = fmaxf(m_tile0, __shfl_xor_sync(0xffffffffu, m_tile0, 1));
                    m_tile0 = fmaxf(m_tile0, __shfl_xor_sync(0xffffffffu, m_tile0, 2));
                    m_tile1 = fmaxf(m_tile1, __shfl_xor_sync(0xffffffffu, m_tile1, 1));
                    m_tile1 = fmaxf(m_tile1, __shfl_xor_sync(0xffffffffu, m_tile1, 2));
                    const float m_new0 = act0 ? fmaxf(m0_row, m_tile0) : m0_row;
                    const float m_new1 = act1 ? fmaxf(m1_row, m_tile1) : m1_row;
                    const float rs0 = (!act0 || m0_row == -INFINITY) ? (act0 ? 0.0f : 1.0f) : ((m_new0 == m0_row) ? 1.0f : mg_attn::tf_exp(__fsub_rn(m0_row, m_new0)));
                    const float rs1 = (!act1 || m1_row == -INFINITY) ? (act1 ? 0.0f : 1.0f) : ((m_new1 == m1_row) ? 1.0f : mg_attn::tf_exp(__fsub_rn(m1_row, m_new1)));
                    if (act0 && rs0 != 1.0f) {
#pragma unroll
                        for (int di = 0; di < 16; ++di) { O[di][0] = __fmul_rn(O[di][0], rs0); O[di][1] = __fmul_rn(O[di][1], rs0); }
                    }
                    if (act1 && rs1 != 1.0f) {
#pragma unroll
                        for (int di = 0; di < 16; ++di) { O[di][2] = __fmul_rn(O[di][2], rs1); O[di][3] = __fmul_rn(O[di][3], rs1); }
                    }
                    float l_add0 = 0.0f, l_add1 = 0.0f;
#pragma unroll
                    for (int ni = 0; ni < 4; ++ni) {
                        const float p00 = (act0 && S[ni][0] != -INFINITY) ? mg_attn::tf_exp(__fsub_rn(S[ni][0], m_new0)) : 0.0f;
                        const float p01 = (act0 && S[ni][1] != -INFINITY) ? mg_attn::tf_exp(__fsub_rn(S[ni][1], m_new0)) : 0.0f;
                        const float p10 = (act1 && S[ni][2] != -INFINITY) ? mg_attn::tf_exp(__fsub_rn(S[ni][2], m_new1)) : 0.0f;
                        const float p11 = (act1 && S[ni][3] != -INFINITY) ? mg_attn::tf_exp(__fsub_rn(S[ni][3], m_new1)) : 0.0f;
                        l_add0 = __fadd_rn(l_add0, __fadd_rn(p00, p01));
                        l_add1 = __fadd_rn(l_add1, __fadd_rn(p10, p11));
                        const int ks = ni >> 1;
                        const int off = (ni & 1) * 2;
                        pa[ks][off] = mg_attn::pack_bf16x2(p00, p01);
                        pa[ks][off + 1] = mg_attn::pack_bf16x2(p10, p11);
                    }
                    l_add0 = __fadd_rn(l_add0, __shfl_xor_sync(0xffffffffu, l_add0, 1));
                    l_add0 = __fadd_rn(l_add0, __shfl_xor_sync(0xffffffffu, l_add0, 2));
                    l_add1 = __fadd_rn(l_add1, __shfl_xor_sync(0xffffffffu, l_add1, 1));
                    l_add1 = __fadd_rn(l_add1, __shfl_xor_sync(0xffffffffu, l_add1, 2));
                    if (act0) { l0_row = __fadd_rn(__fmul_rn(l0_row, rs0), l_add0); m0_row = m_new0; }
                    if (act1) { l1_row = __fadd_rn(__fmul_rn(l1_row, rs1), l_add1); m1_row = m_new1; }
                }
                __syncthreads();

#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int idx = i * 128 + tid;
                    const int kr = idx >> 4;
                    const int c8 = idx & 15;
                    const int64_t spos = kv_base + kr;
                    uint4* dst = reinterpret_cast<uint4*>(&s_kv[kr][c8 * 8]);
                    if (spos >= lo_min && spos <= leaf_pos) {
                        const int64_t phys = (spos < t_base) ? spos : (t_base + s_anc[spos - t_base]);
                        const int64_t slot = (ring_window > 0) ? (phys % kv_slots) : phys;
                        const int64_t off = (slot * kv_heads + kvh) * mg_attn::kHeadDim + c8 * 8;
                        *dst = __ldg(reinterpret_cast<const uint4*>(v_cache + off));
                    } else {
                        *dst = make_uint4(0u, 0u, 0u, 0u);
                    }
                }
                __syncthreads();

                if (valid_head) {
#pragma unroll
                    for (int ks = 0; ks < 2; ++ks) {
                        const int k0 = ks * 16 + t * 2;
                        const int k8 = k0 + 8;
#pragma unroll
                        for (int di = 0; di < 16; ++di) {
                            const int col = di * 8 + g;
                            const uint32_t b0 = static_cast<uint32_t>(s_kv[k0][col]) | (static_cast<uint32_t>(s_kv[k0 + 1][col]) << 16);
                            const uint32_t b1 = static_cast<uint32_t>(s_kv[k8][col]) | (static_cast<uint32_t>(s_kv[k8 + 1][col]) << 16);
                            float d0 = act0 ? O[di][0] : 0.0f, d1 = act0 ? O[di][1] : 0.0f;
                            float d2 = act1 ? O[di][2] : 0.0f, d3 = act1 ? O[di][3] : 0.0f;
                            mg_attn::mma_m16n8k16_bf16(d0, d1, d2, d3, pa[ks][0], pa[ks][1], pa[ks][2], pa[ks][3], b0, b1);
                            if (act0) { O[di][0] = d0; O[di][1] = d1; }
                            if (act1) { O[di][2] = d2; O[di][3] = d3; }
                        }
                    }
                }
                __syncthreads();
            }
        }
    }

    if (!valid_head) return;
    if (splits == 1) {
        if (r0 < rows) {
            const float inv0 = (l0_row > 0.0f) ? __fdiv_rn(1.0f, l0_row) : 0.0f;
            const int64_t ob = (static_cast<int64_t>(r0) * q_heads + q_head) * mg_attn::kHeadDim;
#pragma unroll
            for (int di = 0; di < 16; ++di) {
                const int c0 = di * 8 + t * 2;
                const float g0 = gate ? mg_attn::tf_sigmoid(__bfloat162float(__ushort_as_bfloat16(gate[ob + c0]))) : 1.0f;
                const float g1 = gate ? mg_attn::tf_sigmoid(__bfloat162float(__ushort_as_bfloat16(gate[ob + c0 + 1]))) : 1.0f;
                out[ob + c0] = __bfloat16_as_ushort(__float2bfloat16_rn(__fmul_rn(__fmul_rn(O[di][0], inv0), g0)));
                out[ob + c0 + 1] = __bfloat16_as_ushort(__float2bfloat16_rn(__fmul_rn(__fmul_rn(O[di][1], inv0), g1)));
            }
        }
        if (r1 < rows) {
            const float inv1 = (l1_row > 0.0f) ? __fdiv_rn(1.0f, l1_row) : 0.0f;
            const int64_t ob = (static_cast<int64_t>(r1) * q_heads + q_head) * mg_attn::kHeadDim;
#pragma unroll
            for (int di = 0; di < 16; ++di) {
                const int c0 = di * 8 + t * 2;
                const float g0 = gate ? mg_attn::tf_sigmoid(__bfloat162float(__ushort_as_bfloat16(gate[ob + c0]))) : 1.0f;
                const float g1 = gate ? mg_attn::tf_sigmoid(__bfloat162float(__ushort_as_bfloat16(gate[ob + c0 + 1]))) : 1.0f;
                out[ob + c0] = __bfloat16_as_ushort(__float2bfloat16_rn(__fmul_rn(__fmul_rn(O[di][2], inv1), g0)));
                out[ob + c0 + 1] = __bfloat16_as_ushort(__float2bfloat16_rn(__fmul_rn(__fmul_rn(O[di][3], inv1), g1)));
            }
        }
        return;
    }

    if (r0 < rows) {
        const int64_t s0 = (static_cast<int64_t>(r0) * q_heads + q_head) * splits + sp;
        if (t == 0) {
            part_m[s0] = m0_row;
            part_l[s0] = l0_row;
        }
        float* po = part_o + s0 * mg_attn::kHeadDim;
#pragma unroll
        for (int di = 0; di < 16; ++di) {
            const int c0 = di * 8 + t * 2;
            po[c0] = O[di][0];
            po[c0 + 1] = O[di][1];
        }
    }
    if (r1 < rows) {
        const int64_t s1 = (static_cast<int64_t>(r1) * q_heads + q_head) * splits + sp;
        if (t == 0) {
            part_m[s1] = m1_row;
            part_l[s1] = l1_row;
        }
        float* po = part_o + s1 * mg_attn::kHeadDim;
#pragma unroll
        for (int di = 0; di < 16; ++di) {
            const int c0 = di * 8 + t * 2;
            po[c0] = O[di][2];
            po[c0 + 1] = O[di][3];
        }
    }
}

// 256-thread (8 warps = 8 Q heads x 16 Q rows) TK=64 pipelined sm_80 BF16 FlashAttention-2.
// Uses cp.async K/V ping-pong overlap (32 KB static SMEM), Q in regs, ldmatrix4 K, ldmatrix4t V, ex2.approx.
namespace mg_attn_fast {
constexpr int TK = 64;
constexpr int CH = 16;
constexpr int TILE = TK * CH;
constexpr float LOG2E = 1.4426950408889634f;
constexpr float LN2   = 0.6931471805599453f;

__device__ __forceinline__ int swz(int r, int c) { return r * CH + (c ^ (r & 7)); }
__device__ __forceinline__ float ex2_fast(float x) {
    float y; asm("ex2.approx.f32 %0, %1;\n" : "=f"(y) : "f"(x)); return y;
}
__device__ __forceinline__ float sigmoid_fast(float x) { return __frcp_rn(1.0f + ex2_fast(-x * LOG2E)); }
}  // namespace mg_attn_fast

extern "C" __global__ void __launch_bounds__(256)
tf_mg_gqa_flash_mma_fast(const uint16_t* __restrict__ q, const uint16_t* __restrict__ k_cache,
                         const uint16_t* __restrict__ v_cache, const uint16_t* __restrict__ gate,
                         uint16_t* __restrict__ out, float* __restrict__ part_o,
                         float* __restrict__ part_m, float* __restrict__ part_l,
                         const int64_t* __restrict__ positions, const uint16_t* __restrict__ tree_masks,
                         const int64_t* __restrict__ tree_base_dev, int rows, int q_heads, int kv_heads,
                         int64_t kv_slots, int ring_window, int splits, float sm_scale) {
    using namespace mg_attn_fast;
    __shared__ __align__(16) uint4 s_k[TILE];
    __shared__ __align__(16) uint4 s_v[TILE];
    __shared__ int64_t s_pos[16];
    __shared__ uint16_t s_mask[16];
    __shared__ uint8_t s_anc[16];

    const int group = q_heads / kv_heads;
    const int sub_groups = (group + 7) >> 3;
    const int bx = static_cast<int>(blockIdx.x);
    const int kvh = bx / sub_groups;
    const int sg = bx - kvh * sub_groups;
    const int m0 = static_cast<int>(blockIdx.y) * 16;
    const int sp = static_cast<int>(blockIdx.z);
    if (kvh >= kv_heads || m0 >= rows) return;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int local_qh = sg * 8 + warp;
    const bool valid_head = (local_qh < group);
    const int q_head = kvh * group + local_qh;

    if (tid < 16) {
        const int r = m0 + tid;
        s_pos[tid] = (r < rows) ? positions[r] : positions[rows - 1];
        s_mask[tid] = (tree_masks != nullptr && r < rows) ? tree_masks[r] : 0u;
    }

    uint4* s_qw = (warp < 4 ? s_k : s_v) + (warp & 3) * (16 * CH);
#pragma unroll
    for (int idx = lane; idx < 16 * CH; idx += 32) {
        const int r = idx >> 4;
        const int c8 = idx & 15;
        const int gr = m0 + r;
        uint4 v = make_uint4(0u, 0u, 0u, 0u);
        if (valid_head && gr < rows) {
            const int64_t q_off = (static_cast<int64_t>(gr) * q_heads + q_head) * mg_attn::kHeadDim + c8 * 8;
            v = __ldg(reinterpret_cast<const uint4*>(q + q_off));
        }
        s_qw[swz(r, c8)] = v;
    }
    __syncthreads();

    uint32_t qa[8][4];
#pragma unroll
    for (int ks = 0; ks < 8; ++ks) {
        qmm_frag::ldmatrix4(qa[ks], s_qw + swz(lane & 15, 2 * ks + (lane >> 4)));
    }
    __syncthreads();

    const int valid_rows = min(16, rows - m0);
    int64_t p_min = s_pos[0], p_max = s_pos[0];
    for (int r = 1; r < valid_rows; ++r) {
        if (s_pos[r] < p_min) p_min = s_pos[r];
        if (s_pos[r] > p_max) p_max = s_pos[r];
    }
    const int64_t lo_min = (ring_window > 0 && p_min + 1 > ring_window) ? (p_min + 1 - ring_window) : 0;
    const int64_t lo_max = (ring_window > 0 && p_max + 1 > ring_window) ? (p_max + 1 - ring_window) : 0;
    const int64_t t_base = (tree_masks != nullptr) ? tree_base_dev[0] : 0;
    const int64_t hi_max = p_max + 1;
    const int64_t t_first = lo_min >> 6;
    const int64_t t_serial_last = (hi_max + 63) >> 6;
    const int64_t t_last = (tree_masks != nullptr) ? (t_base >> 6) : t_serial_last;

    const int r0 = m0 + g, r1 = m0 + g + 8;
    const int64_t pos0 = (r0 < rows) ? s_pos[g] : -1;
    const int64_t pos1 = (r1 < rows) ? s_pos[g + 8] : -1;
    const int64_t lo0 = (ring_window > 0 && pos0 + 1 > ring_window) ? (pos0 + 1 - ring_window) : 0;
    const int64_t lo1 = (ring_window > 0 && pos1 + 1 > ring_window) ? (pos1 + 1 - ring_window) : 0;
    const float sm_scale_log2 = sm_scale * LOG2E;

    float O[16][4];
#pragma unroll
    for (int di = 0; di < 16; ++di) { O[di][0] = O[di][1] = O[di][2] = O[di][3] = 0.0f; }
    float m0_row = -INFINITY, m1_row = -INFINITY;
    float l0_row = 0.0f, l1_row = 0.0f;

    int64_t tile = t_first;
    const int64_t rem = tile % splits;
    tile += (rem <= sp) ? (sp - rem) : (splits - rem + sp);

    auto issue_buf = [&](uint4* dst, const uint16_t* src, int64_t t_idx) {
        const int64_t kv_base = t_idx << 6;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int idx = i * 256 + tid;
            const int kr = idx >> 4;
            const int c8 = idx & 15;
            const int64_t kv_pos = kv_base + kr;
            const bool ok = (kv_pos >= lo_min && kv_pos < hi_max);
            const int64_t slot = ok ? ((ring_window > 0) ? (kv_pos % kv_slots) : kv_pos) : 0;
            const int64_t off = (slot * kv_heads + kvh) * mg_attn::kHeadDim + c8 * 8;
            qmm_frag::cp16z(dst + swz(kr, c8), src + off, ok);
        }
        qmm_frag::commit();
    };

    const int mt = lane >> 3;
    const int k4_r = ((lane >> 4) * 8) + (lane & 7);
    const int k4_c = (lane >> 3) & 1;
    const int v_lane_r = (mt & 1) * 8 + (lane & 7);
    const int v_lane_c = mt >> 1;

    if (tile < t_last) issue_buf(s_k, k_cache, tile);

    for (; tile < t_last; tile += splits) {
        issue_buf(s_v, v_cache, tile);
        qmm_frag::wait<1>();
        __syncthreads();

        const int64_t kv_base = tile << 6;
        float S[8][4];
        if (valid_head) {
#pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
#pragma unroll
                for (int ni = 0; ni < 8; ni += 2) {
                    uint32_t kb[4];
                    qmm_frag::ldmatrix4(kb, s_k + swz(ni * 8 + k4_r, 2 * ks + k4_c));
                    if (ks == 0) {
                        qmm_frag::mma0(S[ni],     qa[ks], kb[0], kb[1]);
                        qmm_frag::mma0(S[ni + 1], qa[ks], kb[2], kb[3]);
                    } else {
                        qmm_frag::mma(S[ni],     qa[ks], kb[0], kb[1]);
                        qmm_frag::mma(S[ni + 1], qa[ks], kb[2], kb[3]);
                    }
                }
            }
        }
        __syncthreads();

        const int64_t next_tile = tile + splits;
        if (next_tile < t_last) {
            issue_buf(s_k, k_cache, next_tile);
            qmm_frag::wait<1>();
        } else {
            qmm_frag::wait<0>();
        }
        __syncthreads();

        if (valid_head) {
            float m_tile0 = -INFINITY, m_tile1 = -INFINITY;
            const bool full_inside = (kv_base >= lo_max && kv_base + 63 <= p_min && r1 < rows);
            if (full_inside) {
#pragma unroll
                for (int ni = 0; ni < 8; ++ni) {
                    S[ni][0] *= sm_scale_log2; S[ni][1] *= sm_scale_log2;
                    S[ni][2] *= sm_scale_log2; S[ni][3] *= sm_scale_log2;
                    m_tile0 = fmaxf(m_tile0, fmaxf(S[ni][0], S[ni][1]));
                    m_tile1 = fmaxf(m_tile1, fmaxf(S[ni][2], S[ni][3]));
                }
            } else {
#pragma unroll
                for (int ni = 0; ni < 8; ++ni) {
                    const int64_t c0 = kv_base + ni * 8 + t * 2, c1 = c0 + 1;
                    S[ni][0] = (r0 < rows && c0 >= lo0 && c0 <= pos0) ? (S[ni][0] * sm_scale_log2) : -INFINITY;
                    S[ni][1] = (r0 < rows && c1 >= lo0 && c1 <= pos0) ? (S[ni][1] * sm_scale_log2) : -INFINITY;
                    S[ni][2] = (r1 < rows && c0 >= lo1 && c0 <= pos1) ? (S[ni][2] * sm_scale_log2) : -INFINITY;
                    S[ni][3] = (r1 < rows && c1 >= lo1 && c1 <= pos1) ? (S[ni][3] * sm_scale_log2) : -INFINITY;
                    m_tile0 = fmaxf(m_tile0, fmaxf(S[ni][0], S[ni][1]));
                    m_tile1 = fmaxf(m_tile1, fmaxf(S[ni][2], S[ni][3]));
                }
            }
            m_tile0 = fmaxf(m_tile0, __shfl_xor_sync(0xffffffffu, m_tile0, 1));
            m_tile0 = fmaxf(m_tile0, __shfl_xor_sync(0xffffffffu, m_tile0, 2));
            m_tile1 = fmaxf(m_tile1, __shfl_xor_sync(0xffffffffu, m_tile1, 1));
            m_tile1 = fmaxf(m_tile1, __shfl_xor_sync(0xffffffffu, m_tile1, 2));

            const float m_new0 = fmaxf(m0_row, m_tile0);
            const float m_new1 = fmaxf(m1_row, m_tile1);
            const float rs0 = (m0_row == -INFINITY) ? 0.0f : ((m_new0 == m0_row) ? 1.0f : ex2_fast(m0_row - m_new0));
            const float rs1 = (m1_row == -INFINITY) ? 0.0f : ((m_new1 == m1_row) ? 1.0f : ex2_fast(m1_row - m_new1));
            if (rs0 != 1.0f) {
#pragma unroll
                for (int di = 0; di < 16; ++di) { O[di][0] *= rs0; O[di][1] *= rs0; }
            }
            if (rs1 != 1.0f) {
#pragma unroll
                for (int di = 0; di < 16; ++di) { O[di][2] *= rs1; O[di][3] *= rs1; }
            }

            float l_tile0 = 0.0f, l_tile1 = 0.0f;
#pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                const int n0 = ks * 2, n1 = n0 + 1;
                float p00, p01, p02, p03, p10, p11, p12, p13;
                if (full_inside) {
                    p00 = ex2_fast(S[n0][0] - m_new0); p01 = ex2_fast(S[n0][1] - m_new0);
                    p02 = ex2_fast(S[n0][2] - m_new1); p03 = ex2_fast(S[n0][3] - m_new1);
                    p10 = ex2_fast(S[n1][0] - m_new0); p11 = ex2_fast(S[n1][1] - m_new0);
                    p12 = ex2_fast(S[n1][2] - m_new1); p13 = ex2_fast(S[n1][3] - m_new1);
                } else {
                    p00 = isfinite(S[n0][0]) ? ex2_fast(S[n0][0] - m_new0) : 0.0f;
                    p01 = isfinite(S[n0][1]) ? ex2_fast(S[n0][1] - m_new0) : 0.0f;
                    p02 = isfinite(S[n0][2]) ? ex2_fast(S[n0][2] - m_new1) : 0.0f;
                    p03 = isfinite(S[n0][3]) ? ex2_fast(S[n0][3] - m_new1) : 0.0f;
                    p10 = isfinite(S[n1][0]) ? ex2_fast(S[n1][0] - m_new0) : 0.0f;
                    p11 = isfinite(S[n1][1]) ? ex2_fast(S[n1][1] - m_new0) : 0.0f;
                    p12 = isfinite(S[n1][2]) ? ex2_fast(S[n1][2] - m_new1) : 0.0f;
                    p13 = isfinite(S[n1][3]) ? ex2_fast(S[n1][3] - m_new1) : 0.0f;
                }
                l_tile0 += (p00 + p01) + (p10 + p11);
                l_tile1 += (p02 + p03) + (p12 + p13);
                uint32_t pa[4] = {
                    mg_attn::pack_bf16x2(p00, p01), mg_attn::pack_bf16x2(p02, p03),
                    mg_attn::pack_bf16x2(p10, p11), mg_attn::pack_bf16x2(p12, p13),
                };
                const int vr = ks * 16 + v_lane_r;
#pragma unroll
                for (int di = 0; di < 16; di += 2) {
                    uint32_t vb[4];
                    qmm_frag::ldmatrix4t(vb, s_v + swz(vr, di + v_lane_c));
                    qmm_frag::mma(O[di],     pa, vb[0], vb[1]);
                    qmm_frag::mma(O[di + 1], pa, vb[2], vb[3]);
                }
            }
            l_tile0 += __shfl_xor_sync(0xffffffffu, l_tile0, 1);
            l_tile0 += __shfl_xor_sync(0xffffffffu, l_tile0, 2);
            l_tile1 += __shfl_xor_sync(0xffffffffu, l_tile1, 1);
            l_tile1 += __shfl_xor_sync(0xffffffffu, l_tile1, 2);
            l0_row = fmaf(l0_row, rs0, l_tile0);
            l1_row = fmaf(l1_row, rs1, l_tile1);
            m0_row = m_new0; m1_row = m_new1;
        }
        __syncthreads();
    }

    if (tree_masks != nullptr) {
        const int64_t t_tail_start = (t_first > t_last) ? t_first : t_last;
        for (int64_t t_tail = t_tail_start; t_tail < t_serial_last; ++t_tail) {
            if ((t_tail % splits) != sp) continue;
            const int64_t kv_base = t_tail << 6;
            uint16_t done_rows = 0u;
            for (int leaf = rows - 1; leaf >= 0; --leaf) {
                if ((done_rows >> leaf) & 1u) continue;
                const uint16_t lm = s_mask[leaf];
                const uint16_t cover = static_cast<uint16_t>(lm & ~done_rows);
                done_rows |= cover;
                const int64_t leaf_pos = s_pos[leaf];
                if (leaf_pos < kv_base) continue;
                if (tid == 0) {
                    int na = 0;
                    for (int j = 0; j < rows; ++j) {
                        if ((lm >> j) & 1u) s_anc[na++] = static_cast<uint8_t>(j);
                    }
                }
                __syncthreads();
                const bool act0 = (r0 < rows) && (((cover >> r0) & 1u) != 0u);
                const bool act1 = (r1 < rows) && (((cover >> r1) & 1u) != 0u);
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int idx = i * 256 + tid;
                    const int kr = idx >> 4;
                    const int c8 = idx & 15;
                    const int64_t spos = kv_base + kr;
                    const bool ok = (spos >= lo_min && spos <= leaf_pos);
                    const int64_t phys = ok ? ((spos < t_base) ? spos : (t_base + s_anc[spos - t_base])) : 0;
                    const int64_t slot = ok ? ((ring_window > 0) ? (phys % kv_slots) : phys) : 0;
                    const int64_t off = (slot * kv_heads + kvh) * mg_attn::kHeadDim + c8 * 8;
                    const int sw = swz(kr, c8);
                    qmm_frag::cp16z(s_k + sw, k_cache + off, ok);
                    qmm_frag::cp16z(s_v + sw, v_cache + off, ok);
                }
                qmm_frag::commit();
                qmm_frag::wait<0>();
                __syncthreads();

                if (valid_head) {
                    float S[8][4];
#pragma unroll
                    for (int ks = 0; ks < 8; ++ks) {
#pragma unroll
                        for (int ni = 0; ni < 8; ni += 2) {
                            uint32_t kb[4];
                            qmm_frag::ldmatrix4(kb, s_k + swz(ni * 8 + k4_r, 2 * ks + k4_c));
                            if (ks == 0) {
                                qmm_frag::mma0(S[ni],     qa[ks], kb[0], kb[1]);
                                qmm_frag::mma0(S[ni + 1], qa[ks], kb[2], kb[3]);
                            } else {
                                qmm_frag::mma(S[ni],     qa[ks], kb[0], kb[1]);
                                qmm_frag::mma(S[ni + 1], qa[ks], kb[2], kb[3]);
                            }
                        }
                    }
                    float m_tile0 = -INFINITY, m_tile1 = -INFINITY;
#pragma unroll
                    for (int ni = 0; ni < 8; ++ni) {
                        const int64_t c0 = kv_base + ni * 8 + t * 2, c1 = c0 + 1;
                        S[ni][0] = (act0 && c0 >= lo0 && c0 <= pos0) ? (S[ni][0] * sm_scale_log2) : -INFINITY;
                        S[ni][1] = (act0 && c1 >= lo0 && c1 <= pos0) ? (S[ni][1] * sm_scale_log2) : -INFINITY;
                        S[ni][2] = (act1 && c0 >= lo1 && c0 <= pos1) ? (S[ni][2] * sm_scale_log2) : -INFINITY;
                        S[ni][3] = (act1 && c1 >= lo1 && c1 <= pos1) ? (S[ni][3] * sm_scale_log2) : -INFINITY;
                        m_tile0 = fmaxf(m_tile0, fmaxf(S[ni][0], S[ni][1]));
                        m_tile1 = fmaxf(m_tile1, fmaxf(S[ni][2], S[ni][3]));
                    }
                    m_tile0 = fmaxf(m_tile0, __shfl_xor_sync(0xffffffffu, m_tile0, 1));
                    m_tile0 = fmaxf(m_tile0, __shfl_xor_sync(0xffffffffu, m_tile0, 2));
                    m_tile1 = fmaxf(m_tile1, __shfl_xor_sync(0xffffffffu, m_tile1, 1));
                    m_tile1 = fmaxf(m_tile1, __shfl_xor_sync(0xffffffffu, m_tile1, 2));
                    const float m_new0 = act0 ? fmaxf(m0_row, m_tile0) : m0_row;
                    const float m_new1 = act1 ? fmaxf(m1_row, m_tile1) : m1_row;
                    const float rs0 = (!act0 || m0_row == -INFINITY) ? (act0 ? 0.0f : 1.0f) : ((m_new0 == m0_row) ? 1.0f : ex2_fast(m0_row - m_new0));
                    const float rs1 = (!act1 || m1_row == -INFINITY) ? (act1 ? 0.0f : 1.0f) : ((m_new1 == m1_row) ? 1.0f : ex2_fast(m1_row - m_new1));
                    if (act0 && rs0 != 1.0f) {
#pragma unroll
                        for (int di = 0; di < 16; ++di) { O[di][0] *= rs0; O[di][1] *= rs0; }
                    }
                    if (act1 && rs1 != 1.0f) {
#pragma unroll
                        for (int di = 0; di < 16; ++di) { O[di][2] *= rs1; O[di][3] *= rs1; }
                    }
                    float l_add0 = 0.0f, l_add1 = 0.0f;
#pragma unroll
                    for (int ks = 0; ks < 4; ++ks) {
                        const int n0 = ks * 2, n1 = n0 + 1;
                        const float p00 = (act0 && isfinite(S[n0][0])) ? ex2_fast(S[n0][0] - m_new0) : 0.0f;
                        const float p01 = (act0 && isfinite(S[n0][1])) ? ex2_fast(S[n0][1] - m_new0) : 0.0f;
                        const float p02 = (act1 && isfinite(S[n0][2])) ? ex2_fast(S[n0][2] - m_new1) : 0.0f;
                        const float p03 = (act1 && isfinite(S[n0][3])) ? ex2_fast(S[n0][3] - m_new1) : 0.0f;
                        const float p10 = (act0 && isfinite(S[n1][0])) ? ex2_fast(S[n1][0] - m_new0) : 0.0f;
                        const float p11 = (act0 && isfinite(S[n1][1])) ? ex2_fast(S[n1][1] - m_new0) : 0.0f;
                        const float p12 = (act1 && isfinite(S[n1][2])) ? ex2_fast(S[n1][2] - m_new1) : 0.0f;
                        const float p13 = (act1 && isfinite(S[n1][3])) ? ex2_fast(S[n1][3] - m_new1) : 0.0f;
                        l_add0 += (p00 + p01) + (p10 + p11);
                        l_add1 += (p02 + p03) + (p12 + p13);
                        uint32_t pa[4] = {
                            mg_attn::pack_bf16x2(p00, p01), mg_attn::pack_bf16x2(p02, p03),
                            mg_attn::pack_bf16x2(p10, p11), mg_attn::pack_bf16x2(p12, p13),
                        };
                        const int vr = ks * 16 + v_lane_r;
#pragma unroll
                        for (int di = 0; di < 16; di += 2) {
                            uint32_t vb[4];
                            qmm_frag::ldmatrix4t(vb, s_v + swz(vr, di + v_lane_c));
                            qmm_frag::mma(O[di],     pa, vb[0], vb[1]);
                            qmm_frag::mma(O[di + 1], pa, vb[2], vb[3]);
                        }
                    }
                    l_add0 += __shfl_xor_sync(0xffffffffu, l_add0, 1);
                    l_add0 += __shfl_xor_sync(0xffffffffu, l_add0, 2);
                    l_add1 += __shfl_xor_sync(0xffffffffu, l_add1, 1);
                    l_add1 += __shfl_xor_sync(0xffffffffu, l_add1, 2);
                    if (act0) { l0_row = fmaf(l0_row, rs0, l_add0); m0_row = m_new0; }
                    if (act1) { l1_row = fmaf(l1_row, rs1, l_add1); m1_row = m_new1; }
                }
                __syncthreads();
            }
        }
    }

    if (!valid_head) return;
    if (splits == 1) {
        const float inv0 = l0_row > 0.0f ? __frcp_rn(l0_row) : 0.0f;
        const float inv1 = l1_row > 0.0f ? __frcp_rn(l1_row) : 0.0f;
        if (r0 < rows) {
            const int64_t qb0 = (static_cast<int64_t>(r0) * q_heads + q_head) * mg_attn::kHeadDim;
#pragma unroll
            for (int di = 0; di < 16; ++di) {
                const int c0 = di * 8 + t * 2;
                const float g0 = gate ? sigmoid_fast(__bfloat162float(__ushort_as_bfloat16(gate[qb0 + c0]))) : 1.0f;
                const float g1 = gate ? sigmoid_fast(__bfloat162float(__ushort_as_bfloat16(gate[qb0 + c0 + 1]))) : 1.0f;
                out[qb0 + c0]     = __bfloat16_as_ushort(__float2bfloat16_rn(O[di][0] * inv0 * g0));
                out[qb0 + c0 + 1] = __bfloat16_as_ushort(__float2bfloat16_rn(O[di][1] * inv0 * g1));
            }
        }
        if (r1 < rows) {
            const int64_t qb1 = (static_cast<int64_t>(r1) * q_heads + q_head) * mg_attn::kHeadDim;
#pragma unroll
            for (int di = 0; di < 16; ++di) {
                const int c0 = di * 8 + t * 2;
                const float g0 = gate ? sigmoid_fast(__bfloat162float(__ushort_as_bfloat16(gate[qb1 + c0]))) : 1.0f;
                const float g1 = gate ? sigmoid_fast(__bfloat162float(__ushort_as_bfloat16(gate[qb1 + c0 + 1]))) : 1.0f;
                out[qb1 + c0]     = __bfloat16_as_ushort(__float2bfloat16_rn(O[di][2] * inv1 * g0));
                out[qb1 + c0 + 1] = __bfloat16_as_ushort(__float2bfloat16_rn(O[di][3] * inv1 * g1));
            }
        }
    } else {
        if (r0 < rows) {
            const int64_t slot0 = (static_cast<int64_t>(r0) * q_heads + q_head) * splits + sp;
            if (t == 0) { part_m[slot0] = isfinite(m0_row) ? (m0_row * LN2) : -INFINITY; part_l[slot0] = l0_row; }
            float* po = part_o + slot0 * mg_attn::kHeadDim;
#pragma unroll
            for (int di = 0; di < 16; ++di) { const int c0 = di * 8 + t * 2; po[c0] = O[di][0]; po[c0 + 1] = O[di][1]; }
        }
        if (r1 < rows) {
            const int64_t slot1 = (static_cast<int64_t>(r1) * q_heads + q_head) * splits + sp;
            if (t == 0) { part_m[slot1] = isfinite(m1_row) ? (m1_row * LN2) : -INFINITY; part_l[slot1] = l1_row; }
            float* po = part_o + slot1 * mg_attn::kHeadDim;
#pragma unroll
            for (int di = 0; di < 16; ++di) { const int c0 = di * 8 + t * 2; po[c0] = O[di][2]; po[c0 + 1] = O[di][3]; }
        }
    }
}
