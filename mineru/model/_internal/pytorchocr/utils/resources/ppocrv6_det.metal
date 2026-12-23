// Copyright (c) Opendatalab. All rights reserved.
#include <metal_stdlib>
using namespace metal;

// 张量按 NCHW 连续存储。每次派发只传入尺寸和卷积参数，不按图片尺寸生成代码。
struct ConvParams {
    uint height, width, channels, outputs, kernelSize, stride, padding, upsample;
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
