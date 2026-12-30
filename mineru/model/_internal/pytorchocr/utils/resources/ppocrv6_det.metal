// Copyright (c) Opendatalab. All rights reserved.
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

// 张量按 NCHW 连续存储。每次派发只传入尺寸和卷积参数，不按图片尺寸生成代码。
struct ConvParams {
    uint height, width, channels, outputs, kernelSize, stride, padding, upsample;
};

struct NormDims {
    uint batch, height, width;
};

// 普通卷积一次累加四个输出通道。DBHead 的转置卷积复用同一乘加，四个分量对应相邻的 2×2 像素。
kernel void convolution(device const float *input, device const float4 *weight, device const float4 *bias,
                        device float *output, constant ConvParams &p,
                        uint3 pos [[thread_position_in_grid]], uint3 grid [[threads_per_grid]]) {
    uint groups = p.upsample ? p.outputs : (p.outputs + 3) / 4;
    uint batch = pos.z / groups, group = pos.z % groups;
    float4 sum = 0;
    for (uint i = 0; i < p.kernelSize; ++i) {
        uint row = pos.y * p.stride + i - p.padding;
        if (row >= p.height) continue;
        for (uint j = 0; j < p.kernelSize; ++j) {
            uint col = pos.x * p.stride + j - p.padding;
            if (col >= p.width) continue;
            uint first = (batch * p.channels * p.height + row) * p.width + col;
            uint base = ((group * p.kernelSize + i) * p.kernelSize + j) * p.channels;
            for (uint c = 0; c < p.channels; ++c)
                sum += input[first + c * p.height * p.width] * weight[base + c];
        }
    }
    sum += bias[group];
    if (p.upsample) {
        uint offset = (pos.z * p.height + pos.y) * 4 * p.width + 2 * pos.x;
        output[offset] = sum.x;
        output[offset + 1] = sum.y;
        output[offset + 2 * p.width] = sum.z;
        output[offset + 2 * p.width + 1] = sum.w;
    } else {
        uint plane = grid.x * grid.y;
        uint offset = (batch * p.outputs + group * 4) * plane + pos.y * grid.x + pos.x;
        for (uint i = 0; i < min(4u, p.outputs - group * 4); ++i) output[offset + i * plane] = sum[i];
    }
}

// 逐通道卷积不混合通道，每个线程仅计算一个输出像素。
kernel void depthwise(device const float *input, device const float *weight, device const float *bias,
                      device float *output, constant ConvParams &p,
                      uint3 pos [[thread_position_in_grid]], uint3 grid [[threads_per_grid]]) {
    uint channel = pos.z % p.channels;
    float sum = 0;
    for (uint i = 0; i < p.kernelSize; ++i) {
        uint row = pos.y * p.stride + i - p.padding;
        if (row >= p.height) continue;
        for (uint j = 0; j < p.kernelSize; ++j) {
            uint col = pos.x * p.stride + j - p.padding;
            if (col >= p.width) continue;
            sum += input[(pos.z * p.height + row) * p.width + col] * weight[(channel * p.kernelSize + i) * p.kernelSize + j];
        }
    }
    output[(pos.z * grid.y + pos.y) * grid.x + pos.x] = sum + bias[channel];
}

// 1×1 卷积一次读取四个相邻像素，四个输出通道复用输入，仍按原通道顺序累加。
kernel void pointwise(device const float4 *input, device const float4 *weight, device const float4 *bias,
                      device float4 *output, constant ConvParams &p, uint2 pos [[thread_position_in_grid]]) {
    uint plane = p.height * p.width / 4;
    uint groups = p.outputs / 4;
    uint batch = pos.y / groups, group = pos.y % groups;
    uint offset = batch * p.channels * plane + pos.x;
    float4 a = 0, b = 0, c = 0, d = 0;
    for (uint i = 0; i < p.channels; ++i) {
        float4 x = input[offset + i * plane];
        float4 w = weight[group * p.channels + i];
        a += x * w.x;
        b += x * w.y;
        c += x * w.z;
        d += x * w.w;
    }
    float4 shift = bias[group];
    uint first = pos.y * 4 * plane + pos.x;
    output[first] = a + shift.x;
    output[first + plane] = b + shift.y;
    output[first + 2 * plane] = c + shift.z;
    output[first + 3 * plane] = d + shift.w;
}

// =========================================================================
// FP16 存储 + FP32 累加内核（消除动态形状 MPSGraph 编译，并利用 simdgroup 矩阵单元）
// =========================================================================

// 将 HWC uint8 批量输入直接在 GPU 上转为 CHW FP16 并执行归一化，减少主机转换与 4 倍传输量。
kernel void normalize_hwc_u8_to_chw_f16(
    device const uchar *input,
    device const float *params,
    device half *output,
    constant NormDims &d,
    uint2 pos [[thread_position_in_grid]]
) {
    uint plane = d.height * d.width;
    uint pix = pos.x;
    uint b = pos.y;
    if (pix >= plane || b >= d.batch) return;
    uint in_off = (b * plane + pix) * 3;
    uint out_base = b * 3 * plane + pix;
    output[out_base]             = half(float(input[in_off])     * params[0] - params[3]);
    output[out_base + plane]     = half(float(input[in_off + 1]) * params[1] - params[4]);
    output[out_base + 2 * plane] = half(float(input[in_off + 2]) * params[2] - params[5]);
}

// 1×1 卷积（plane % 4 == 0 且对齐）：按 batch*plane4 打包，32×32 分块使用 simdgroup FP32 累加。
// ConvParams.upsample 字段在此内核中复用为 batch 大小。
kernel void pointwise_f16_simd32x32_vec4(
    device const half4 *input,
    device const half4 *weight,
    device const half4 *bias,
    device half4 *output,
    constant ConvParams &p,
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]]
) {
    uint plane4 = (p.height * p.width) / 4;
    uint total_n4 = p.upsample * plane4;
    uint groups = (p.outputs + 3) / 4;
    uint m_tile = tgid.y;
    uint g_tile = m_tile * 8;
    uint n4_tile = tgid.x * 8;

    // 行末补齐 16 字节以规避 32-bank 冲突。
    threadgroup half sW[32][24];
    threadgroup half sX[16][40];
    threadgroup float sOut[32][36];

    simdgroup_float8x8 acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint sg_row = (sg_id >> 1) * 16;
    uint sg_col = (sg_id & 1) * 16;

    uint w_g = tid >> 4;
    uint w_k = tid & 15;
    uint x_r = tid >> 3;
    uint x_n4 = tid & 7;
    uint n4_global = n4_tile + x_n4;
    bool n4_valid = (n4_global < total_n4);
    uint x_batch = n4_valid ? (n4_global / plane4) : 0;
    uint x_pos4  = n4_valid ? (n4_global - x_batch * plane4) : 0;
    uint x_in_base = x_batch * p.channels * plane4 + x_pos4;

    for (uint k_base = 0; k_base < p.channels; k_base += 16) {
        uint g = g_tile + w_g;
        uint k = k_base + w_k;
        half4 w = (g < groups && k < p.channels) ? weight[g * p.channels + k] : half4(0.0h);
        uint r = w_g * 4;
        sW[r + 0][w_k] = w.x;
        sW[r + 1][w_k] = w.y;
        sW[r + 2][w_k] = w.z;
        sW[r + 3][w_k] = w.w;

        uint kx = k_base + x_r;
        half4 xv = (n4_valid && kx < p.channels) ? input[x_in_base + kx * plane4] : half4(0.0h);
        ((threadgroup half4 *)&sX[x_r][0])[x_n4] = xv;

        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint kk = 0; kk < 16; kk += 8) {
            simdgroup_half8x8 a0, a1, b0, b1;
            simdgroup_load(a0, &sW[sg_row][kk], 24);
            simdgroup_load(a1, &sW[sg_row + 8][kk], 24);
            simdgroup_load(b0, &sX[kk][sg_col], 40);
            simdgroup_load(b1, &sX[kk][sg_col + 8], 40);
            simdgroup_multiply_accumulate(acc00, a0, b0, acc00);
            simdgroup_multiply_accumulate(acc01, a0, b1, acc01);
            simdgroup_multiply_accumulate(acc10, a1, b0, acc10);
            simdgroup_multiply_accumulate(acc11, a1, b1, acc11);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_store(acc00, &sOut[sg_row][sg_col], 36);
    simdgroup_store(acc01, &sOut[sg_row][sg_col + 8], 36);
    simdgroup_store(acc10, &sOut[sg_row + 8][sg_col], 36);
    simdgroup_store(acc11, &sOut[sg_row + 8][sg_col + 8], 36);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (n4_valid) {
        uint out_batch_base = x_batch * p.outputs * plane4 + x_pos4;
        uint oc0 = m_tile * 32 + x_r;
        if (oc0 < p.outputs) {
            float bv = float(bias[oc0 >> 2][oc0 & 3]);
            float4 v = ((threadgroup float4 *)&sOut[x_r][0])[x_n4] + bv;
            output[out_batch_base + oc0 * plane4] = half4(v);
        }
        uint oc1 = oc0 + 16;
        if (oc1 < p.outputs) {
            float bv = float(bias[oc1 >> 2][oc1 & 3]);
            float4 v = ((threadgroup float4 *)&sOut[x_r + 16][0])[x_n4] + bv;
            output[out_batch_base + oc1 * plane4] = half4(v);
        }
    }
}

// 1×1 卷积通用版：支持任意 HW（含 SE 1×1、奇数平面、非 4 倍数输出通道和未对齐偏移）。
kernel void pointwise_f16_simd32x32_any(
    device const half *input,
    device const half4 *weight,
    device const half4 *bias,
    device half *output,
    constant ConvParams &p,
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]]
) {
    uint plane = p.height * p.width;
    uint total_n = p.upsample * plane;
    uint groups = (p.outputs + 3) / 4;
    uint m_tile = tgid.y;
    uint g_tile = m_tile * 8;
    uint n_tile = tgid.x * 32;

    threadgroup half sW[32][24];
    threadgroup half sX[16][40];
    threadgroup float sOut[32][36];

    simdgroup_float8x8 acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint sg_row = (sg_id >> 1) * 16;
    uint sg_col = (sg_id & 1) * 16;

    uint w_g = tid >> 4;
    uint w_k = tid & 15;
    uint x_r0 = tid >> 5;
    uint x_col = tid & 31;
    uint n_global = n_tile + x_col;
    bool n_valid = (n_global < total_n);
    uint x_batch = n_valid ? (n_global / plane) : 0;
    uint x_pos   = n_valid ? (n_global - x_batch * plane) : 0;
    uint x_in_base = x_batch * p.channels * plane + x_pos;

    for (uint k_base = 0; k_base < p.channels; k_base += 16) {
        uint g = g_tile + w_g;
        uint k = k_base + w_k;
        half4 w = (g < groups && k < p.channels) ? weight[g * p.channels + k] : half4(0.0h);
        uint r = w_g * 4;
        sW[r + 0][w_k] = w.x;
        sW[r + 1][w_k] = w.y;
        sW[r + 2][w_k] = w.z;
        sW[r + 3][w_k] = w.w;

        #pragma unroll
        for (uint dr = 0; dr < 16; dr += 4) {
            uint row = x_r0 + dr;
            uint kx = k_base + row;
            sX[row][x_col] = (n_valid && kx < p.channels) ? input[x_in_base + kx * plane] : half(0.0h);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint kk = 0; kk < 16; kk += 8) {
            simdgroup_half8x8 a0, a1, b0, b1;
            simdgroup_load(a0, &sW[sg_row][kk], 24);
            simdgroup_load(a1, &sW[sg_row + 8][kk], 24);
            simdgroup_load(b0, &sX[kk][sg_col], 40);
            simdgroup_load(b1, &sX[kk][sg_col + 8], 40);
            simdgroup_multiply_accumulate(acc00, a0, b0, acc00);
            simdgroup_multiply_accumulate(acc01, a0, b1, acc01);
            simdgroup_multiply_accumulate(acc10, a1, b0, acc10);
            simdgroup_multiply_accumulate(acc11, a1, b1, acc11);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_store(acc00, &sOut[sg_row][sg_col], 36);
    simdgroup_store(acc01, &sOut[sg_row][sg_col + 8], 36);
    simdgroup_store(acc10, &sOut[sg_row + 8][sg_col], 36);
    simdgroup_store(acc11, &sOut[sg_row + 8][sg_col + 8], 36);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (n_valid) {
        uint out_batch_base = x_batch * p.outputs * plane + x_pos;
        #pragma unroll
        for (uint dr = 0; dr < 32; dr += 4) {
            uint r = x_r0 + dr;
            uint oc = m_tile * 32 + r;
            if (oc < p.outputs) {
                float bv = float(bias[oc >> 2][oc & 3]);
                output[out_batch_base + oc * plane] = half(sOut[r][x_col] + bv);
            }
        }
    }
}

// 隐式 GEMM 通用 FP16 卷积（k>=2 且通道数较多时启用）：复用现有 (Cout/4, k, k, Cin, 4) 权重布局。
kernel void conv_f16_simd32x32(
    device const half *input,
    device const half4 *weight,
    device const half4 *bias,
    device half *output,
    constant ConvParams &p,
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]]
) {
    uint out_w = (p.width + 2 * p.padding - p.kernelSize) / p.stride + 1;
    uint out_h = (p.height + 2 * p.padding - p.kernelSize) / p.stride + 1;
    uint out_plane = out_h * out_w;
    uint in_plane = p.height * p.width;
    uint total_n = p.upsample * out_plane;
    uint groups = (p.outputs + 3) / 4;
    uint m_tile = tgid.y;
    uint g_tile = m_tile * 8;
    uint n_tile = tgid.x * 32;
    uint kk_stride = p.kernelSize * p.kernelSize * p.channels;

    threadgroup half sW[32][24];
    threadgroup half sX[16][40];
    threadgroup float sOut[32][36];

    simdgroup_float8x8 acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint sg_row = (sg_id >> 1) * 16;
    uint sg_col = (sg_id & 1) * 16;

    uint w_g = tid >> 4;
    uint w_k = tid & 15;
    uint x_r0 = tid >> 5;
    uint x_col = tid & 31;
    uint n_global = n_tile + x_col;
    bool n_valid = (n_global < total_n);
    uint x_batch = n_valid ? (n_global / out_plane) : 0;
    uint rem_n   = n_valid ? (n_global - x_batch * out_plane) : 0;
    uint oy      = rem_n / out_w;
    uint ox      = rem_n - oy * out_w;
    uint batch_in = x_batch * p.channels * in_plane;

    for (uint ki = 0; ki < p.kernelSize; ++ki) {
        uint in_r = oy * p.stride + ki - p.padding;
        bool r_ok = n_valid && (in_r < p.height);
        for (uint kj = 0; kj < p.kernelSize; ++kj) {
            uint in_c = ox * p.stride + kj - p.padding;
            bool rc_ok = r_ok && (in_c < p.width);
            uint x_spatial = batch_in + in_r * p.width + in_c;
            uint w_tap_off = (ki * p.kernelSize + kj) * p.channels;

            for (uint k_base = 0; k_base < p.channels; k_base += 16) {
                uint g = g_tile + w_g;
                uint k = k_base + w_k;
                half4 w = (g < groups && k < p.channels) ? weight[g * kk_stride + w_tap_off + k] : half4(0.0h);
                uint r = w_g * 4;
                sW[r + 0][w_k] = w.x;
                sW[r + 1][w_k] = w.y;
                sW[r + 2][w_k] = w.z;
                sW[r + 3][w_k] = w.w;

                #pragma unroll
                for (uint dr = 0; dr < 16; dr += 4) {
                    uint row = x_r0 + dr;
                    uint kx = k_base + row;
                    sX[row][x_col] = (rc_ok && kx < p.channels) ? input[x_spatial + kx * in_plane] : half(0.0h);
                }

                threadgroup_barrier(mem_flags::mem_threadgroup);

                #pragma unroll
                for (uint kk = 0; kk < 16; kk += 8) {
                    simdgroup_half8x8 a0, a1, b0, b1;
                    simdgroup_load(a0, &sW[sg_row][kk], 24);
                    simdgroup_load(a1, &sW[sg_row + 8][kk], 24);
                    simdgroup_load(b0, &sX[kk][sg_col], 40);
                    simdgroup_load(b1, &sX[kk][sg_col + 8], 40);
                    simdgroup_multiply_accumulate(acc00, a0, b0, acc00);
                    simdgroup_multiply_accumulate(acc01, a0, b1, acc01);
                    simdgroup_multiply_accumulate(acc10, a1, b0, acc10);
                    simdgroup_multiply_accumulate(acc11, a1, b1, acc11);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }

    simdgroup_store(acc00, &sOut[sg_row][sg_col], 36);
    simdgroup_store(acc01, &sOut[sg_row][sg_col + 8], 36);
    simdgroup_store(acc10, &sOut[sg_row + 8][sg_col], 36);
    simdgroup_store(acc11, &sOut[sg_row + 8][sg_col + 8], 36);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (n_valid) {
        uint out_batch_base = x_batch * p.outputs * out_plane + rem_n;
        #pragma unroll
        for (uint dr = 0; dr < 32; dr += 4) {
            uint r = x_r0 + dr;
            uint oc = m_tile * 32 + r;
            if (oc < p.outputs) {
                float bv = float(bias[oc >> 2][oc & 3]);
                output[out_batch_base + oc * out_plane] = half(sOut[r][x_col] + bv);
            }
        }
    }
}

// 4 像素复用权重的通用 FP16 卷积（适用于输入通道较少如 stem Cin=3 的层）。
kernel void conv_f16_x4(
    device const half *input,
    device const half4 *weight,
    device const half4 *bias,
    device half *output,
    constant ConvParams &p,
    uint3 pos [[thread_position_in_grid]]
) {
    uint groups = (p.outputs + 3) / 4;
    uint batch = pos.z / groups, group = pos.z % groups;
    uint out_w = (p.width + 2 * p.padding - p.kernelSize) / p.stride + 1;
    uint out_h = (p.height + 2 * p.padding - p.kernelSize) / p.stride + 1;
    uint x0 = pos.x * 4;
    uint y = pos.y;
    if (x0 >= out_w || y >= out_h) return;

    uint plane_in = p.height * p.width;
    uint base_batch = batch * p.channels * plane_in;
    float4 b4 = float4(bias[group]);
    float4 s0 = b4, s1 = b4, s2 = b4, s3 = b4;

    int c_start = int(x0 * p.stride) - int(p.padding);
    bool interior_x = (x0 + 3 < out_w) && (c_start >= 0) && (uint(c_start) + 3 * p.stride + p.kernelSize <= p.width);

    for (uint i = 0; i < p.kernelSize; ++i) {
        uint row = y * p.stride + i - p.padding;
        if (row >= p.height) continue;
        uint row_base = base_batch + row * p.width;
        if (interior_x) {
            for (uint j = 0; j < p.kernelSize; ++j) {
                uint base_w = ((group * p.kernelSize + i) * p.kernelSize + j) * p.channels;
                uint c0 = uint(c_start) + j;
                uint c1 = c0 + p.stride;
                uint c2 = c1 + p.stride;
                uint c3 = c2 + p.stride;
                for (uint ch = 0; ch < p.channels; ++ch) {
                    float4 w = float4(weight[base_w + ch]);
                    uint ch_off = row_base + ch * plane_in;
                    s0 += float(input[ch_off + c0]) * w;
                    s1 += float(input[ch_off + c1]) * w;
                    s2 += float(input[ch_off + c2]) * w;
                    s3 += float(input[ch_off + c3]) * w;
                }
            }
        } else {
            for (uint j = 0; j < p.kernelSize; ++j) {
                uint base_w = ((group * p.kernelSize + i) * p.kernelSize + j) * p.channels;
                int c0 = c_start + int(j);
                int c1 = c0 + int(p.stride);
                int c2 = c1 + int(p.stride);
                int c3 = c2 + int(p.stride);
                bool v0 = (c0 >= 0 && uint(c0) < p.width);
                bool v1 = (x0 + 1 < out_w && c1 >= 0 && uint(c1) < p.width);
                bool v2 = (x0 + 2 < out_w && c2 >= 0 && uint(c2) < p.width);
                bool v3 = (x0 + 3 < out_w && c3 >= 0 && uint(c3) < p.width);
                for (uint ch = 0; ch < p.channels; ++ch) {
                    float4 w = float4(weight[base_w + ch]);
                    uint ch_off = row_base + ch * plane_in;
                    if (v0) s0 += float(input[ch_off + c0]) * w;
                    if (v1) s1 += float(input[ch_off + c1]) * w;
                    if (v2) s2 += float(input[ch_off + c2]) * w;
                    if (v3) s3 += float(input[ch_off + c3]) * w;
                }
            }
        }
    }

    uint plane = out_w * out_h;
    uint out_base = (batch * p.outputs + group * 4) * plane + y * out_w + x0;
    uint rem = min(4u, p.outputs - group * 4);
    for (uint k = 0; k < rem; ++k) {
        uint o = out_base + k * plane;
        output[o] = half(s0[k]);
        if (x0 + 1 < out_w) output[o + 1] = half(s1[k]);
        if (x0 + 2 < out_w) output[o + 2] = half(s2[k]);
        if (x0 + 3 < out_w) output[o + 3] = half(s3[k]);
    }
}

// 线程组共享内存分块逐通道 3×3 stride=1 FP16 卷积（无栈溢出，复用邻域像素与权重）。
kernel void depthwise_f16_k3s1_tg(
    device const half *input,
    device const half *weight,
    device const half *bias,
    device half *output,
    constant ConvParams &p,
    uint3 tgid [[threadgroup_position_in_grid]],
    uint3 lpos [[thread_position_in_threadgroup]]
) {
    uint ch_plane = tgid.z;
    uint channel = ch_plane % p.channels;
    uint x0 = tgid.x * 16;
    uint y0 = tgid.y * 8;
    uint tid = lpos.y * 16 + lpos.x;

    threadgroup half tile[10][20];
    threadgroup float tw[9];

    if (tid < 9) {
        tw[tid] = float(weight[channel * 9 + tid]);
    }
    uint in_base = ch_plane * p.height * p.width;
    for (uint idx = tid; idx < 180; idx += 128) {
        uint ty = idx / 18;
        uint tx = idx - ty * 18;
        int ir = int(y0 + ty) - int(p.padding);
        int ic = int(x0 + tx) - int(p.padding);
        tile[ty][tx] = (ir >= 0 && uint(ir) < p.height && ic >= 0 && uint(ic) < p.width)
                       ? input[in_base + uint(ir) * p.width + uint(ic)] : half(0.0h);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint ox = x0 + lpos.x;
    uint oy = y0 + lpos.y;
    if (ox >= p.width || oy >= p.height) return;

    float sum = float(bias[channel]);
    #pragma unroll
    for (uint i = 0; i < 3; ++i) {
        uint wy = i * 3;
        sum += float(tile[lpos.y + i][lpos.x + 0]) * tw[wy + 0];
        sum += float(tile[lpos.y + i][lpos.x + 1]) * tw[wy + 1];
        sum += float(tile[lpos.y + i][lpos.x + 2]) * tw[wy + 2];
    }
    output[(ch_plane * p.height + oy) * p.width + ox] = half(sum);
}

// 线程组共享内存分块逐通道 7×7 stride=1 FP16 卷积（49 个权重仅加载一次）。
kernel void depthwise_f16_k7s1_tg(
    device const half *input,
    device const half *weight,
    device const half *bias,
    device half *output,
    constant ConvParams &p,
    uint3 tgid [[threadgroup_position_in_grid]],
    uint3 lpos [[thread_position_in_threadgroup]]
) {
    uint ch_plane = tgid.z;
    uint channel = ch_plane % p.channels;
    uint x0 = tgid.x * 16;
    uint y0 = tgid.y * 8;
    uint tid = lpos.y * 16 + lpos.x;

    threadgroup half tile[14][24];
    threadgroup float tw[49];

    if (tid < 49) {
        tw[tid] = float(weight[channel * 49 + tid]);
    }
    uint in_base = ch_plane * p.height * p.width;
    for (uint idx = tid; idx < 308; idx += 128) {
        uint ty = idx / 22;
        uint tx = idx - ty * 22;
        int ir = int(y0 + ty) - int(p.padding);
        int ic = int(x0 + tx) - int(p.padding);
        tile[ty][tx] = (ir >= 0 && uint(ir) < p.height && ic >= 0 && uint(ic) < p.width)
                       ? input[in_base + uint(ir) * p.width + uint(ic)] : half(0.0h);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint ox = x0 + lpos.x;
    uint oy = y0 + lpos.y;
    if (ox >= p.width || oy >= p.height) return;

    float sum = float(bias[channel]);
    #pragma unroll
    for (uint i = 0; i < 7; ++i) {
        uint wy = i * 7;
        #pragma unroll
        for (uint j = 0; j < 7; ++j) {
            sum += float(tile[lpos.y + i][lpos.x + j]) * tw[wy + j];
        }
    }
    output[(ch_plane * p.height + oy) * p.width + ox] = half(sum);
}

// 通用逐通道 FP16 卷积（4 像素复用权重，支持 stride=2 与 5×5 等其余配置）。
kernel void depthwise_f16_x4(
    device const half *input,
    device const half *weight,
    device const half *bias,
    device half *output,
    constant ConvParams &p,
    uint3 pos [[thread_position_in_grid]]
) {
    uint out_w = (p.width + 2 * p.padding - p.kernelSize) / p.stride + 1;
    uint out_h = (p.height + 2 * p.padding - p.kernelSize) / p.stride + 1;
    uint x0 = pos.x * 4;
    uint y = pos.y;
    if (x0 >= out_w || y >= out_h) return;

    uint channel = pos.z % p.channels;
    uint in_base = pos.z * p.height * p.width;
    uint w_base = channel * p.kernelSize * p.kernelSize;
    float4 sum = float4(float(bias[channel]));
    int c_start = int(x0 * p.stride) - int(p.padding);
    bool interior = (x0 + 3 < out_w) && (c_start >= 0) && (uint(c_start) + 3 * p.stride + p.kernelSize <= p.width);

    for (uint i = 0; i < p.kernelSize; ++i) {
        uint row = y * p.stride + i - p.padding;
        if (row >= p.height) continue;
        uint row_off = in_base + row * p.width;
        uint w_row = w_base + i * p.kernelSize;
        if (interior) {
            for (uint j = 0; j < p.kernelSize; ++j) {
                float w = float(weight[w_row + j]);
                uint c0 = uint(c_start) + j;
                sum.x += float(input[row_off + c0]) * w;
                sum.y += float(input[row_off + c0 + p.stride]) * w;
                sum.z += float(input[row_off + c0 + 2 * p.stride]) * w;
                sum.w += float(input[row_off + c0 + 3 * p.stride]) * w;
            }
        } else {
            for (uint j = 0; j < p.kernelSize; ++j) {
                float w = float(weight[w_row + j]);
                int c0 = c_start + int(j);
                int c1 = c0 + int(p.stride);
                int c2 = c1 + int(p.stride);
                int c3 = c2 + int(p.stride);
                if (c0 >= 0 && uint(c0) < p.width) sum.x += float(input[row_off + c0]) * w;
                if (x0 + 1 < out_w && c1 >= 0 && uint(c1) < p.width) sum.y += float(input[row_off + c1]) * w;
                if (x0 + 2 < out_w && c2 >= 0 && uint(c2) < p.width) sum.z += float(input[row_off + c2]) * w;
                if (x0 + 3 < out_w && c3 >= 0 && uint(c3) < p.width) sum.w += float(input[row_off + c3]) * w;
            }
        }
    }
    uint out_off = (pos.z * out_h + y) * out_w + x0;
    if (x0 + 3 < out_w) {
        output[out_off] = half(sum.x);
        output[out_off + 1] = half(sum.y);
        output[out_off + 2] = half(sum.z);
        output[out_off + 3] = half(sum.w);
    } else {
        for (uint m = 0; m < out_w - x0; ++m) output[out_off + m] = half(sum[m]);
    }
}

// 2×2 无重叠转置卷积 FP16（4 个输入像素复用权重，输出 8×2 像素块）。
kernel void upsample_f16_x4(
    device const half *input,
    device const half4 *weight,
    device const half4 *bias,
    device half *output,
    constant ConvParams &p,
    uint3 pos [[thread_position_in_grid]]
) {
    uint x0 = pos.x * 4;
    uint y = pos.y;
    if (x0 >= p.width || y >= p.height) return;

    uint batch = pos.z / p.outputs;
    uint group = pos.z % p.outputs;
    uint plane_in = p.height * p.width;
    uint row_base = (batch * p.channels * p.height + y) * p.width;
    uint w_base = group * p.channels;

    float4 b4 = float4(bias[group]);
    float4 s0 = b4, s1 = b4, s2 = b4, s3 = b4;

    if (x0 + 3 < p.width) {
        for (uint ch = 0; ch < p.channels; ++ch) {
            float4 w = float4(weight[w_base + ch]);
            uint off = row_base + ch * plane_in + x0;
            s0 += float(input[off]) * w;
            s1 += float(input[off + 1]) * w;
            s2 += float(input[off + 2]) * w;
            s3 += float(input[off + 3]) * w;
        }
        uint out_w = 2 * p.width;
        uint out_row0 = (pos.z * p.height + y) * 2 * out_w + 2 * x0;
        uint out_row1 = out_row0 + out_w;
        output[out_row0 + 0] = half(s0.x); output[out_row0 + 1] = half(s0.y);
        output[out_row0 + 2] = half(s1.x); output[out_row0 + 3] = half(s1.y);
        output[out_row0 + 4] = half(s2.x); output[out_row0 + 5] = half(s2.y);
        output[out_row0 + 6] = half(s3.x); output[out_row0 + 7] = half(s3.y);
        output[out_row1 + 0] = half(s0.z); output[out_row1 + 1] = half(s0.w);
        output[out_row1 + 2] = half(s1.z); output[out_row1 + 3] = half(s1.w);
        output[out_row1 + 4] = half(s2.z); output[out_row1 + 5] = half(s2.w);
        output[out_row1 + 6] = half(s3.z); output[out_row1 + 7] = half(s3.w);
    } else {
        uint rem_x = p.width - x0;
        for (uint ch = 0; ch < p.channels; ++ch) {
            float4 w = float4(weight[w_base + ch]);
            uint off = row_base + ch * plane_in + x0;
            s0 += float(input[off]) * w;
            if (rem_x > 1) s1 += float(input[off + 1]) * w;
            if (rem_x > 2) s2 += float(input[off + 2]) * w;
        }
        uint out_w = 2 * p.width;
        uint out_row0 = (pos.z * p.height + y) * 2 * out_w + 2 * x0;
        uint out_row1 = out_row0 + out_w;
        output[out_row0 + 0] = half(s0.x); output[out_row0 + 1] = half(s0.y);
        output[out_row1 + 0] = half(s0.z); output[out_row1 + 1] = half(s0.w);
        if (rem_x > 1) {
            output[out_row0 + 2] = half(s1.x); output[out_row0 + 3] = half(s1.y);
            output[out_row1 + 2] = half(s1.z); output[out_row1 + 3] = half(s1.w);
        }
        if (rem_x > 2) {
            output[out_row0 + 4] = half(s2.x); output[out_row0 + 5] = half(s2.y);
            output[out_row1 + 4] = half(s2.z); output[out_row1 + 5] = half(s2.w);
        }
    }
}
