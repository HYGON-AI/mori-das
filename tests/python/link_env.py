# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: MIT

import os
from pathlib import Path

_sdk = Path(os.environ.get("ROCM_PATH") or os.environ.get("HIP_PATH") or "/opt/dtk")
if _sdk.name == "hip" and not (_sdk / ".dtk_version").is_file():
    _sdk = _sdk.parent

LINK_NAME = "HSL" if (_sdk / ".dtk_version").is_file() else "XGMI"
DISABLE_AUTO_LINK = f"MORI_DISABLE_AUTO_{LINK_NAME}"
