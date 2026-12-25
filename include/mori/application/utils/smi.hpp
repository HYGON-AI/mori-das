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
#pragma once

#include "mori/build_config.hpp"

// ROCm version detection: TheRock#6852 removed rocm_smi_lib from ROCm 10.1+.
// Use amd_smi API on 10.1+, fall back to rocm_smi on 10.0 and earlier.
#if __has_include(<rocm-core/rocm_version.h>)
#include <rocm-core/rocm_version.h>
#elif __has_include(<rocm_version.h>)
#include <rocm_version.h>
#endif

#if defined(ROCM_VERSION_MAJOR) && \
    ((ROCM_VERSION_MAJOR > 10) || (ROCM_VERSION_MAJOR == 10 && ROCM_VERSION_MINOR >= 1))
#define MORI_SMI_DEFAULT 1
#else
#define MORI_SMI_DEFAULT 0
#endif

#if MORI_USE_DTK
#ifndef MORI_USE_HCUSMI
#define MORI_USE_HCUSMI MORI_SMI_DEFAULT
#endif
#define MORI_USE_MODERN_SMI MORI_USE_HCUSMI
#else
#ifndef MORI_USE_AMDSMI
#define MORI_USE_AMDSMI MORI_SMI_DEFAULT
#endif
#define MORI_USE_MODERN_SMI MORI_USE_AMDSMI
#endif

#if MORI_USE_MODERN_SMI
#include "amd_smi/amdsmi.h"
#else
#include "rocm_smi/rocm_smi.h"
#endif
