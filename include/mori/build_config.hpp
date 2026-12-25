// Copyright © Advanced Micro Devices, Inc. All rights reserved.
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: MIT
//
// MIT License

#pragma once

// Build entry points set this to 1 only after the selected HIP SDK has been
// identified as DTK.  Keeping the default at 0 preserves the upstream path for
// consumers that include MORI headers without using MORI's build helpers.
#ifndef MORI_USE_DTK
#define MORI_USE_DTK 0
#endif
