// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: MIT

#include "src/pybind/chunked_sync_bindings.hpp"

#include <ATen/hip/HIPContext.h>
#include <torch/extension.h>

#include <stdexcept>

#include "src/ops/dispatch_combine/chunked_sync_internal.hpp"

namespace mori::pybind {
namespace {

at::ScalarType DispatchOutputType(mori::moe::DispatchQuantType type) {
  switch (type) {
    case mori::moe::DispatchQuantType::None:
      return at::kBFloat16;
    case mori::moe::DispatchQuantType::Int8:
      return at::kChar;
    case mori::moe::DispatchQuantType::Fp8E4M3:
      return at::kFloat8_e4m3fn;
    case mori::moe::DispatchQuantType::Fp8Ue8M0:
      return at::kFloat8_e4m3fn;
    case mori::moe::DispatchQuantType::Fp8E5M2:
      return at::kFloat8_e5m2;
  }
  throw std::invalid_argument("invalid ChunkedSync dispatch quantization type");
}

void CheckRouting(const mori::moe::EpDispatchCombineHandle& handle, const torch::Tensor& ids,
                  const std::optional<torch::Tensor>& weights, int64_t tokens,
                  const torch::Device& device) {
  TORCH_CHECK(ids.is_cuda() && ids.device() == device && ids.is_contiguous() &&
                  ids.scalar_type() == at::kInt && ids.dim() == 2 && ids.size(0) == tokens &&
                  ids.size(1) == handle.config.numExpertPerToken,
              "ChunkedSync IDs must be contiguous int32 [T,K] on the input device");
  TORCH_CHECK(weights.has_value(), "ChunkedSync weights must be provided");
  const auto& value = *weights;
  TORCH_CHECK(value.is_cuda() && value.device() == device && value.is_contiguous() &&
                  value.scalar_type() == at::kFloat && value.dim() == 2 &&
                  value.size(0) == tokens && value.size(1) == handle.config.numExpertPerToken,
              "ChunkedSync weights must be contiguous float32 [T,K] on the input device");
}

}  // namespace

pybind11::tuple LaunchChunkedSyncDispatch(mori::moe::EpDispatchCombineHandle& handle,
                                          const torch::Tensor& input,
                                          const std::optional<torch::Tensor>& weights,
                                          const std::optional<torch::Tensor>& scales,
                                          const torch::Tensor& topkIds, int blockNum,
                                          int rdmaBlockNum, int warpPerBlock) {
  TORCH_CHECK(handle.standardPackedRecvXMemObj.IsValid() &&
                  handle.standardPackedRecvCountMemObj.IsValid() &&
                  handle.standardPackedRecvSrcInfoMemObj.IsValid(),
              "ChunkedSync buffers are not initialized");
  TORCH_CHECK(input.is_cuda() && input.is_contiguous() && input.scalar_type() == at::kBFloat16 &&
                  input.dim() == 2,
              "ChunkedSync input must be contiguous BF16 [T,H] on GPU");
  const int64_t tokens = input.size(0);
  const int64_t hidden = input.size(1);
  TORCH_CHECK(tokens > 0 && tokens <= handle.config.maxNumInpTokenPerRank &&
                  hidden == handle.config.hiddenDim,
              "invalid ChunkedSync input shape");
  TORCH_CHECK(!scales.has_value(), "ChunkedSync computes dispatch scales internally");
  CheckRouting(handle, topkIds, weights, tokens, input.device());

  const int blocks = blockNum > 0 ? blockNum : handle.config.blockNum;
  const int rdma = rdmaBlockNum > 0 ? rdmaBlockNum : handle.config.rdmaBlockNum;
  const int warps = warpPerBlock > 0 ? warpPerBlock : handle.config.warpNumPerBlock;
  TORCH_CHECK(warps == 8 || warps == 16, "ChunkedSync Dispatch requires 8 or 16 warps");
  handle.PrepareInference(HIP_R_16BF, input.data_ptr(), nullptr, weights->data_ptr<float>(),
                          topkIds.data_ptr<mori::moe::index_t>(), tokens);
  handle.curHiddenDim = hidden;

  const int64_t experts = handle.config.numExpertPerRank;
  const int64_t capacity =
      static_cast<int64_t>(handle.config.worldSize) * handle.config.maxNumInpTokenPerRank;
  auto x =
      torch::from_blob(handle.standardPackedRecvXMemObj->localPtr, {experts, capacity, hidden},
                       input.options().dtype(DispatchOutputType(handle.config.dispatchQuantType)));
  auto counts = torch::from_blob(handle.standardPackedRecvCountMemObj->localPtr, {experts},
                                 input.options().dtype(at::kInt));
  auto sources = torch::from_blob(handle.standardPackedRecvSrcInfoMemObj->localPtr,
                                  {experts, capacity}, input.options().dtype(at::kInt));
  auto layout = torch::empty({0}, input.options().dtype(at::kLong));

  pybind11::object xResult = pybind11::cast(x);
  if (handle.config.dispatchQuantType != mori::moe::DispatchQuantType::None) {
    auto scalesOut = torch::from_blob(handle.standardPackedRecvScalesMemObj->localPtr,
                                      {experts, capacity, handle.config.scaleDim},
                                      input.options().dtype(at::kFloat));
    xResult = pybind11::make_tuple(x, scalesOut);
  }
  handle.SetStandardMoeOutputBuffers(x.data_ptr(), counts.data_ptr<int>(), sources.data_ptr<int>(),
                                     nullptr);
  handle.LaunchDispatchForStandardMoE(mori::moe::KernelType::InterNodeV1LLChunkedSync, blocks, rdma,
                                      warps, at::cuda::getCurrentHIPStream(), hidden);
  return pybind11::make_tuple(xResult, counts, sources, layout);
}

std::tuple<torch::Tensor, std::optional<torch::Tensor>> LaunchChunkedSyncCombine(
    mori::moe::EpDispatchCombineHandle& handle, const torch::Tensor& expertOutput,
    const std::optional<torch::Tensor>& weights, const torch::Tensor& topkIds, int blockNum,
    int rdmaBlockNum, int warpPerBlock) {
  TORCH_CHECK(
      handle.standardCombineInputXMemObj.IsValid() && handle.shmemCombineOutTokMemObj.IsValid(),
      "ChunkedSync buffers are not initialized");
  const int64_t capacity =
      static_cast<int64_t>(handle.config.worldSize) * handle.config.maxNumInpTokenPerRank;
  TORCH_CHECK(expertOutput.is_cuda() && expertOutput.is_contiguous() &&
                  expertOutput.scalar_type() == at::kBFloat16 && expertOutput.dim() == 3 &&
                  expertOutput.size(0) == handle.config.numExpertPerRank &&
                  expertOutput.size(1) == capacity &&
                  expertOutput.size(2) == handle.config.hiddenDim,
              "ChunkedSync expert output must be contiguous BF16 [E,W*M,H]");
  TORCH_CHECK(expertOutput.data_ptr() == handle.standardCombineInputXMemObj->localPtr,
              "ChunkedSync requires its registered Standard MoE combine input buffer");
  TORCH_CHECK(handle.curRankNumToken > 0, "ChunkedSync Combine requires a paired Dispatch");
  CheckRouting(handle, topkIds, weights, handle.curRankNumToken, expertOutput.device());

  const int blocks = blockNum > 0 ? blockNum : handle.config.blockNum;
  const int rdma = rdmaBlockNum > 0 ? rdmaBlockNum : handle.config.rdmaBlockNum;
  const int warps = warpPerBlock > 0 ? warpPerBlock : handle.config.warpNumPerBlock;
  TORCH_CHECK(warps == 4 || warps == 8, "ChunkedSync Combine requires 4 or 8 warps");
  handle.PrepareInference(HIP_R_16BF, nullptr, nullptr, weights->data_ptr<float>(),
                          topkIds.data_ptr<mori::moe::index_t>(), handle.curRankNumToken);
  handle.LaunchCombineForStandardMoE(mori::moe::KernelType::InterNodeV1LLChunkedSync, blocks, rdma,
                                     warps, at::cuda::getCurrentHIPStream(),
                                     handle.config.hiddenDim);
  auto output = torch::from_blob(handle.shmemCombineOutTokMemObj->localPtr,
                                 {handle.config.maxNumInpTokenPerRank, handle.config.hiddenDim},
                                 expertOutput.options());
  return {output, std::nullopt};
}

torch::Tensor GetChunkedSyncCombineInput(mori::moe::EpDispatchCombineHandle& handle,
                                         at::ScalarType scalarType, int hiddenDim) {
  TORCH_CHECK(handle.standardCombineInputXMemObj.IsValid(),
              "ChunkedSync combine input buffer is not initialized");
  TORCH_CHECK(scalarType == at::kBFloat16, "ChunkedSync combine input buffer requires BF16");
  const int actualHidden = hiddenDim > 0 ? hiddenDim : handle.config.hiddenDim;
  TORCH_CHECK(actualHidden == handle.config.hiddenDim,
              "ChunkedSync combine input hidden dim must equal config.hidden_dim");
  const int64_t capacity =
      static_cast<int64_t>(handle.config.worldSize) * handle.config.maxNumInpTokenPerRank;
  return torch::from_blob(handle.standardCombineInputXMemObj->localPtr,
                          {handle.config.numExpertPerRank, capacity, actualHidden},
                          torch::TensorOptions().dtype(scalarType).device(torch::kCUDA));
}

}  // namespace mori::pybind
