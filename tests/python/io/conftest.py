# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: MIT

from pathlib import Path

import pytest

from tests.python.link_env import LINK_NAME


@pytest.hookimpl(trylast=True)
def pytest_collection_modifyitems(items):
    """Keep Python names and -k selection intact, then label HCU test output."""
    if LINK_NAME != "HSL":
        return
    directory = Path(__file__).parent
    for item in items:
        if item.path.parent == directory and "xgmi" in item.name:
            # Preserve the real filename for tracebacks and exact path selectors.
            path, sep, name = item.nodeid.partition("::")
            label = path + sep + name.replace("xgmi", "hsl")
            # Newer pytest stores a structured NodeId, older versions a string.
            if hasattr(item, "_id") and hasattr(type(item._id), "parse"):
                item._id = type(item._id).parse(label)
            else:
                item._nodeid = label
