// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: MIT

#pragma once

#include <pybind11/pybind11.h>
#include <torch/extension.h>

#include <optional>
#include <tuple>

#include "mori/ops/dispatch_combine/dispatch_combine.hpp"

namespace mori::pybind {

pybind11::tuple LaunchChunkedSyncDispatch(mori::moe::EpDispatchCombineHandle& handle,
                                          const torch::Tensor& input,
                                          const std::optional<torch::Tensor>& weights,
                                          const std::optional<torch::Tensor>& scales,
                                          const torch::Tensor& topkIds, int blockNum,
                                          int rdmaBlockNum, int warpPerBlock);

std::tuple<torch::Tensor, std::optional<torch::Tensor>> LaunchChunkedSyncCombine(
    mori::moe::EpDispatchCombineHandle& handle, const torch::Tensor& expertOutput,
    const std::optional<torch::Tensor>& weights, const torch::Tensor& topkIds, int blockNum,
    int rdmaBlockNum, int warpPerBlock);

torch::Tensor GetChunkedSyncCombineInput(mori::moe::EpDispatchCombineHandle& handle,
                                         at::ScalarType scalarType, int hiddenDim);

}  // namespace mori::pybind
