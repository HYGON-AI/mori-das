# Copyright © Advanced Micro Devices, Inc. All rights reserved.
#
# MIT License
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
import logging
import os
import re
import subprocess
from pathlib import Path
import shutil
import sys

from setuptools import Extension, find_packages, setup
from setuptools.command.build import build as _build
from setuptools.command.build_ext import build_ext


_DTK_BUILD = (Path(os.environ.get("ROCM_PATH") or os.environ.get("DTKROOT") or "/opt/dtk") / ".dtk_version").is_file()


def _display_build_line(text: str) -> str:
    # Map diagnostics only. Never edit argv, linker inputs or packaged paths.
    text = re.sub("xgmi", "hsl", text, flags=re.IGNORECASE)
    return re.sub("amd", "hcu", text, flags=re.IGNORECASE)


def _display_build_record(record):
    record.msg = _display_build_line(record.getMessage())
    record.args = ()
    return True


def _build_command(cmd, **kwargs):
    if not _DTK_BUILD:
        return subprocess.check_call(cmd, **kwargs)
    with subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, **kwargs) as proc:
        for line in proc.stdout:
            print(_display_build_line(line.decode(errors="replace")), end="", flush=True)
        status = proc.wait()
    if status:
        raise subprocess.CalledProcessError(status, [_display_build_line(str(arg)) for arg in cmd])
    return status


def _get_torch_cmake_prefix_path() -> str:
    import torch

    return torch.utils.cmake_prefix_path


_supported_arch_list = ["gfx936", "gfx938", "gfx946"]


def _get_gpu_archs() -> str:
    archs = next(
        (os.environ[name] for name in ("MORI_GPU_ARCHS", "GPU_ARCHS", "PYTORCH_ROCM_ARCH")
         if os.environ.get(name, "").strip()),
        None,
    )
    explicit_archs = archs is not None
    if not archs:
        import torch

        archs = torch._C._cuda_getArchFlags()

    arch_list = list(dict.fromkeys((archs or "").replace(";", " ").split()))
    if not explicit_archs:
        # Torch reports its compiled-in targets, which may include GPUs MORI
        # does not support. Only explicit user requests must reject a subset.
        arch_list = [arch for arch in arch_list if arch in _supported_arch_list]
    unsupported = [arch for arch in arch_list if arch not in _supported_arch_list]
    if not arch_list or unsupported:
        raise ValueError(
            f"invalid GPU architectures {arch_list}; supported: {_supported_arch_list}. "
            "Set MORI_GPU_ARCHS explicitly to select the build target."
        )
    return ";".join(arch_list)


class CMakeBuild(build_ext):
    def run(self) -> None:
        # setuptools configures its log handlers after setup() is called.
        if _DTK_BUILD:
            for handler in logging.getLogger().handlers:
                handler.addFilter(_display_build_record)
        try:
            subprocess.check_output(["cmake", "--version"])
        except OSError as exn:
            raise RuntimeError(
                f"CMake must be installed to build the following extensions: {', '.join(e.name for e in self.extensions)}"
            ) from exn
        for ext in self.extensions:
            self.build_extension(ext)

    def build_extension(self, ext: Extension) -> None:
        build_lib = Path(self.build_lib)
        build_lib.mkdir(parents=True, exist_ok=True)

        root_dir = Path(__file__).parent
        build_dir = root_dir / os.environ.get("MORI_PYBUILD_DIR", "build")
        build_dir.mkdir(parents=True, exist_ok=True)

        build_type = os.environ.get("CMAKE_BUILD_TYPE", "Release")
        unroll_value = os.environ.get("WARP_ACCUM_UNROLL", "1")
        use_mlx5 = os.environ.get("USE_MLX5", "OFF")
        use_shca = os.environ.get("USE_SHCA", "ON")
        use_bnxt = os.environ.get("USE_BNXT", "OFF")
        build_shmem_device_wrapper = os.environ.get("BUILD_SHMEM_DEVICE_WRAPPER", "OFF")
        use_ionic = os.environ.get("USE_IONIC", "OFF")
        enable_profiler = os.environ.get("ENABLE_PROFILER", "OFF")
        enable_debug_printf = os.environ.get("ENABLE_DEBUG_PRINTF", "OFF")
        enable_standard_moe_adapt = os.environ.get("ENABLE_STANDARD_MOE_ADAPT", "OFF")
        gpu_archs = _get_gpu_archs()
        prefix_paths = [
            _get_torch_cmake_prefix_path(),
            *os.environ.get("CMAKE_PREFIX_PATH", "").replace(os.pathsep, ";").split(";"),
        ]
        _build_command(
            [
                "cmake",
                "-DUSE_ROCM=ON",
                f"-DCMAKE_BUILD_TYPE={build_type}",
                f"-DWARP_ACCUM_UNROLL={unroll_value}",
                f"-DUSE_MLX5={use_mlx5}",
                f"-DUSE_SHCA={use_shca}",
                f"-DUSE_BNXT={use_bnxt}",
                f"-DBUILD_SHMEM_DEVICE_WRAPPER={build_shmem_device_wrapper}",
                f"-DUSE_IONIC={use_ionic}",
                f"-DENABLE_DEBUG_PRINTF={enable_debug_printf}",
                f"-DENABLE_STANDARD_MOE_ADAPT={enable_standard_moe_adapt}",
                f"-DGPU_TARGETS={gpu_archs}",
                f"-DCMAKE_HIP_ARCHITECTURES={gpu_archs}",
                f"-DPYTHON_EXECUTABLE={sys.executable}",
                f"-DENABLE_PROFILER={enable_profiler}",
                "-B",
                str(build_dir),
                "-S",
                str(root_dir),
                f"-DCMAKE_PREFIX_PATH={';'.join(p for p in prefix_paths if p)}",
            ]
        )
        _build_command(
            ["cmake", "--build", ".", "-j",
             os.environ.get("CMAKE_BUILD_PARALLEL_LEVEL", str(os.cpu_count() or 1))],
            cwd=str(build_dir),
        )

        files_to_copy = [
            (
                build_dir / "src/pybind/libmori_pybinds.so",
                root_dir / "python/mori/libmori_pybinds.so",
            ),
            (
                build_dir / "src/application/libmori_application.so",
                root_dir / "python/mori/libmori_application.so",
            ),
            (
                build_dir / "src/io/libmori_io.so",
                root_dir / "python/mori/libmori_io.so",
            ),
            (
                build_dir / "src/shmem/libmori_shmem.a",
                root_dir / "python/mori/libmori_shmem.a",
            ),
            (
                build_dir / "src/ops/libmori_ops.a",
                root_dir / "python/mori/libmori_ops.a",
            ),
        ]
        for src_path, dst_path in files_to_copy:
            shutil.copyfile(src_path, dst_path)

        if build_shmem_device_wrapper.upper() == "ON":
            bc_script = root_dir / "tools" / "build_shmem_bitcode.sh"
            if bc_script.exists():
                bc_env = os.environ.copy()
                bc_env["MORI_GPU_ARCHS"] = gpu_archs
                _build_command(["bash", str(bc_script)], cwd=str(root_dir), env=bc_env)
            bc_path = root_dir / "lib" / "libmori_shmem_device.bc"
            if bc_path.exists():
                ir_dir = root_dir / "python" / "mori" / "ir"
                ir_dir.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(bc_path, ir_dir / "libmori_shmem_device.bc")


class CustomBuild(_build):
    def run(self) -> None:
        self.run_command("build_ext")
        super().run()


extensions = [
    Extension(
        "mori",
        sources=[],
        # extra_compile_args=['-ggdb', '-O0'],
        # extra_link_args=['-g'],
    ),
]

setup(
    name="mori",
    use_scm_version=True,
    description="Modular RDMA Interface",
    packages=find_packages(where="python"),
    package_dir={"": "python"},
    package_data={
        "mori": ["libmori_pybinds.so", "libmori_io.so", "libmori_application.so", "libmori_shmem.a", "libmori_ops.a"],
        "mori.ir": ["*.bc"],
    },
    cmdclass={
        "build_ext": CMakeBuild,
        "build": CustomBuild,
    },
    setup_requires=["setuptools_scm"],
    python_requires=">=3.10",
    ext_modules=extensions,
    include_package_data=True,
)
