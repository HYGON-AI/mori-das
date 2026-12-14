// Copyright © Advanced Micro Devices, Inc. All rights reserved.
//
// MIT License
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.

// Quantization helpers rewritten for HCU with reference to DeepEP's
// csrc/kernels/utils.cuh and csrc/kernels/internode_ll.cu.
// DeepEP copyright (c) 2025 DeepSeek. MIT license.
// See THIRD_PARTY_NOTICES.md for source and license details.

#pragma once

#include <hip/hip_bfloat16.h>
#include <hip/hip_fp8.h>
#include <hip/hip_runtime.h>

#include <cstdint>

#include "mori/ops/dispatch_combine/dispatch_combine.hpp"

namespace mori::moe::chunked_sync_quant {

// Keep these values aligned with DispatchQuantType so callers can use either the
// public enum value or the constants below as template arguments.
constexpr int kQuantInt8 = 1;
constexpr int kQuantFp8E4M3 = 2;
constexpr int kQuantFp8Ue8M0 = 3;
constexpr int kQuantFp8E5M2 = 4;
constexpr int kQuantGroupSize = 128;

constexpr float kFinfoAmaxInt8 = 127.0f;
constexpr float kFinfoAmaxInvInt8 = 1.0f / kFinfoAmaxInt8;
constexpr float kFinfoAmaxE4M3 = 448.0f;
constexpr float kFinfoAmaxInvE4M3 = 1.0f / kFinfoAmaxE4M3;
constexpr float kFinfoAmaxE5M2 = 57344.0f;
constexpr float kFinfoAmaxInvE5M2 = 1.0f / kFinfoAmaxE5M2;

__forceinline__ __device__ float FastPow2(int exponent) {
  const uint32_t bits = static_cast<uint32_t>(exponent + 127) << 23;
  return *reinterpret_cast<const float*>(&bits);
}

__forceinline__ __device__ int FastLog2Ceil(float value) {
  const uint32_t bits = *reinterpret_cast<const uint32_t*>(&value);
  const int exponent = static_cast<int>((bits >> 23) & 0xff) - 127;
  const bool hasMantissa = (bits & ((1u << 23) - 1)) != 0;
  return exponent + static_cast<int>(hasMantissa);
}

// Calculate the quantization multiplier (scale) and the FP32 dequantization
// scale (scaleInv). This implementation is shared verbatim with SingleChunk.
template <int kQuantType>
__forceinline__ __device__ void CalculateScale(float amax, float& scale, float& scaleInv) {
  amax = fmaxf(amax, 1.0e-6f);
  if constexpr (kQuantType == kQuantInt8) {
    scaleInv = amax * kFinfoAmaxInvInt8;
    scale = kFinfoAmaxInt8 / amax;
  } else if constexpr (kQuantType == kQuantFp8E4M3) {
    scaleInv = amax * kFinfoAmaxInvE4M3;
    scale = kFinfoAmaxE4M3 / amax;
  } else if constexpr (kQuantType == kQuantFp8Ue8M0) {
    const int exponent = FastLog2Ceil(amax * kFinfoAmaxInvE4M3);
    scale = FastPow2(-exponent);
    scaleInv = FastPow2(exponent);
  } else {
    scaleInv = amax * kFinfoAmaxInvE5M2;
    scale = kFinfoAmaxE5M2 / amax;
  }
}

// Quantize eight BF16 values into the eight bytes carried by one int2.
template <int kQuantType>
__forceinline__ __device__ void PackQuantizedValues(const hip_bfloat16* source, float scale,
                                                    int2& destination) {
  auto* output = reinterpret_cast<uint8_t*>(&destination);
  if constexpr (kQuantType == kQuantInt8) {
    auto* int8Output = reinterpret_cast<int8_t*>(output);
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      int8Output[j] = static_cast<int8_t>(nearbyintf(static_cast<float>(source[j]) * scale));
    }
  } else {
    auto* fp8Output = reinterpret_cast<__hip_fp8x2_storage_t*>(output);
#pragma unroll
    for (int j = 0; j < 8; j += 2) {
      const float2 value = {static_cast<float>(source[j]) * scale,
                            static_cast<float>(source[j + 1]) * scale};
      if constexpr (kQuantType == kQuantFp8E5M2) {
        fp8Output[j / 2] = __hip_cvt_float2_to_fp8x2(value, __HIP_SATFINITE, __HIP_E5M2);
      } else {
        // E4M3 and UE8M0 use the E4M3 FN payload. UE8M0 only changes
        // the scale encoding to a power of two.
        fp8Output[j / 2] = __hip_cvt_float2_to_fp8x2(value, __HIP_SATFINITE, __HIP_E4M3);
      }
    }
  }
}

static_assert(static_cast<int>(DispatchQuantType::Int8) == kQuantInt8);
static_assert(static_cast<int>(DispatchQuantType::Fp8E4M3) == kQuantFp8E4M3);
static_assert(static_cast<int>(DispatchQuantType::Fp8Ue8M0) == kQuantFp8Ue8M0);
static_assert(static_cast<int>(DispatchQuantType::Fp8E5M2) == kQuantFp8E5M2);

constexpr int kWarpSize = 64;

template <typename T>
__forceinline__ __device__ T ShflXor(T value, int laneMask) {
  return __shfl_xor(value, laneMask, kWarpSize);
}

template <int kNumLanes, typename T>
__forceinline__ __device__ T WarpReduceMax(T value) {
  static_assert(kNumLanes == 64 || kNumLanes == 32 || kNumLanes == 16 || kNumLanes == 8 ||
                    kNumLanes == 4 || kNumLanes == 2 || kNumLanes == 1,
                "unsupported reduction width");
  if constexpr (kNumLanes >= 64) value = max(value, ShflXor(value, 32));
  if constexpr (kNumLanes >= 32) value = max(value, ShflXor(value, 16));
  if constexpr (kNumLanes >= 16) value = max(value, ShflXor(value, 8));
  if constexpr (kNumLanes >= 8) value = max(value, ShflXor(value, 4));
  if constexpr (kNumLanes >= 4) value = max(value, ShflXor(value, 2));
  if constexpr (kNumLanes >= 2) value = max(value, ShflXor(value, 1));
  return value;
}

// Adapt the public DispatchQuantType to the common integer-based quantization helpers.
template <DispatchQuantType Quant>
__device__ __forceinline__ void IntraNodeQuantScale(float amax, float& multiplier, float& scale) {
  CalculateScale<static_cast<int>(Quant)>(amax, multiplier, scale);
}

// Quantize and pack one vector: eight BF16 inputs (16 bytes) become eight one-byte values held in
// an int2 (8 bytes).
template <DispatchQuantType Quant>
__device__ __forceinline__ int2 PackIntraNodeQuantized(const hip_bfloat16* values,
                                                       float multiplier) {
  int2 packed;
  PackQuantizedValues<static_cast<int>(Quant)>(values, multiplier, packed);
  return packed;
}

// Quantize one token row into a staging buffer. One block owns one token, reduces the absolute
// maximum across the BF16 row, writes one FP32 dequantization scale, then packs the row to the
// requested 8-bit format. The first vectors remain in registers across both phases.
template <int Threads, DispatchQuantType Quant>
__device__ __forceinline__ void QuantizeIntraNodeRow(const int4* input, int2* output, float* scales,
                                                     int vectorsPerToken) {
  constexpr int waveSize = 64;
  constexpr int cachedVectors = 4;
  __shared__ float waveMax[Threads / waveSize];
  __shared__ float multiplier;

  const int lane = threadIdx.x % waveSize;
  const int wave = threadIdx.x / waveSize;
  const size_t rowOffset = static_cast<size_t>(blockIdx.x) * vectorsPerToken;
  input += rowOffset;
  output += rowOffset;

  int4 cached[cachedVectors];
  float amax = 0.0f;
#pragma unroll
  for (int slot = 0; slot < cachedVectors; ++slot) {
    const int column = threadIdx.x + slot * Threads;
    if (column < vectorsPerToken) {
      cached[slot] = input[column];
      const auto* values = reinterpret_cast<const hip_bfloat16*>(&cached[slot]);
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        amax = fmaxf(amax, fabsf(static_cast<float>(values[i])));
      }
    }
  }
  for (int column = threadIdx.x + cachedVectors * Threads; column < vectorsPerToken;
       column += Threads) {
    const int4 value = input[column];
    const auto* values = reinterpret_cast<const hip_bfloat16*>(&value);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      amax = fmaxf(amax, fabsf(static_cast<float>(values[i])));
    }
  }
  amax = WarpReduceMax<64>(amax);
  if (lane == 0) waveMax[wave] = amax;
  __syncthreads();

  if (threadIdx.x == 0) {
    float rowMax = 0.0f;
#pragma unroll
    for (int w = 0; w < Threads / waveSize; ++w) {
      rowMax = fmaxf(rowMax, waveMax[w]);
    }
    float dequantScale;
    float rowMultiplier;
    IntraNodeQuantScale<Quant>(rowMax, rowMultiplier, dequantScale);
    scales[blockIdx.x] = dequantScale;
    multiplier = rowMultiplier;
  }
  __syncthreads();

#pragma unroll
  for (int slot = 0; slot < cachedVectors; ++slot) {
    const int column = threadIdx.x + slot * Threads;
    if (column < vectorsPerToken) {
      output[column] = PackIntraNodeQuantized<Quant>(
          reinterpret_cast<const hip_bfloat16*>(&cached[slot]), multiplier);
    }
  }
  for (int column = threadIdx.x + cachedVectors * Threads; column < vectorsPerToken;
       column += Threads) {
    const int4 value = input[column];
    output[column] =
        PackIntraNodeQuantized<Quant>(reinterpret_cast<const hip_bfloat16*>(&value), multiplier);
  }
}

// Generic 8-bit staging entry point. scaleDim == 1 uses one scale per token; grouped scaling uses
// one FP32 scale per 128 BF16 elements, processed by a 16-lane subgroup. Quant selects INT8 or an
// FP8 encoding.
template <int Threads, DispatchQuantType Quant>
__global__ __launch_bounds__(Threads) void EpDispatchQuantizeToStaging(const int4* input,
                                                                       int2* output, float* scales,
                                                                       int vectorsPerToken,
                                                                       int scaleDim) {
  if (scaleDim == 1) {
    QuantizeIntraNodeRow<Threads, Quant>(input, output, scales, vectorsPerToken);
    return;
  }

  constexpr int lanesPerGroup = 16;
  const size_t rowOffset = static_cast<size_t>(blockIdx.x) * vectorsPerToken;
  scales += static_cast<size_t>(blockIdx.x) * scaleDim;
  const int lane = threadIdx.x % lanesPerGroup;
  for (int group = threadIdx.x / lanesPerGroup; group < scaleDim;
       group += Threads / lanesPerGroup) {
    const size_t column = rowOffset + group * lanesPerGroup + lane;
    const int4 vector = input[column];
    const auto* values = reinterpret_cast<const hip_bfloat16*>(&vector);
    float amax = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) amax = fmaxf(amax, fabsf(static_cast<float>(values[i])));
#pragma unroll
    for (int delta = lanesPerGroup / 2; delta > 0; delta /= 2) {
      amax = fmaxf(amax, __shfl_xor(amax, delta, lanesPerGroup));
    }
    float multiplier;
    float scale;
    IntraNodeQuantScale<Quant>(amax, multiplier, scale);
    if (lane == 0) scales[group] = scale;
    output[column] = PackIntraNodeQuantized<Quant>(values, multiplier);
  }
}

}  // namespace mori::moe::chunked_sync_quant
