// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: MIT
#pragma once

// Display names and environment keys. Backend enums, wire identifiers and sysfs names stay stable.
#if MORI_USE_DTK
#define MORI_LINK_NAME "HSL"
#define MORI_LINK_KEY "hsl"
#else
#define MORI_LINK_NAME "XGMI"
#define MORI_LINK_KEY "xgmi"
#endif
