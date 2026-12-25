# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: MIT
"""JIT diagnostic tests without a GPU or compiler dependency."""

import subprocess
import sys
import traceback

import pytest

from mori.jit.config import BuildConfig
from mori.jit.core import _run_build_tool


@pytest.mark.parametrize("status", [0, 17])
def test_dtk_build_diagnostics(status, capsys):
    cfg = BuildConfig("gfx938", "/opt/dtk", sys.executable, "", "", True)
    cmd = [
        sys.executable,
        "-c",
        "import sys; print('kernel.hip:42:', sys.argv[1], file=sys.stderr); "
        "print('libamdhip64.so / XGMI'); sys.exit(int(sys.argv[2]))",
        "-D__HIP_PLATFORM_AMD__",
        str(status),
    ]
    if status:
        with pytest.raises(subprocess.CalledProcessError) as caught:
            _run_build_tool(cfg, cmd)
        assert caught.value.returncode == status
        assert cfg.arch in str(caught.value)
        assert cmd[3] not in str(caught.value)
    else:
        _run_build_tool(cfg, cmd)
    output = capsys.readouterr().err
    assert "kernel.hip:42: [HIP platform macro]" in output
    assert "[HIP runtime] / HSL" in output
    assert "amd" not in output.lower() and "xgmi" not in output.lower()


def test_non_dtk_build_retains_command():
    cfg = BuildConfig("gfx942", "/opt/rocm", sys.executable, "", "", False)
    cmd = [sys.executable, "-c", "raise SystemExit(9)", "-D__HIP_PLATFORM_AMD__"]
    with pytest.raises(subprocess.CalledProcessError) as caught:
        _run_build_tool(cfg, cmd)
    assert caught.value.cmd == cmd
    assert caught.value.returncode == 9


def test_allocator_jit_failure(monkeypatch, tmp_path):
    from mori import allocator

    (tmp_path / ".dtk_version").touch()
    monkeypatch.setenv("ROCM_PATH", str(tmp_path))
    monkeypatch.setenv("MORI_SYMM_FORCE_JIT", "1")
    monkeypatch.setattr(allocator, "_ext_cache", None)

    def fail():
        raise RuntimeError("kernel.cpp:11: missing -lamdhip64")

    monkeypatch.setattr(allocator, "_jit_ext", fail)
    with pytest.raises(ImportError) as caught:
        allocator._ext()
    message = "".join(traceback.format_exception(caught.value))
    assert "kernel.cpp:11" in message
    assert "amdhip64" not in message
