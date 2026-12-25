# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: MIT
"""DTK display labels for compiler diagnostics, never for command arguments."""

import re


def display_diagnostic(text: str) -> str:
    text = re.sub(r"(?:-D)?__HIP_PLATFORM_AMD__(?:=1)?", "[HIP platform macro]", text)
    text = re.sub(r"(?:lib|-l)amdhip64(?:\.so(?:\.\d+)*)?", "[HIP runtime]", text)
    text = re.sub("xgmi", "HSL", text, flags=re.IGNORECASE)
    return re.sub("amd", "HCU", text, flags=re.IGNORECASE)
