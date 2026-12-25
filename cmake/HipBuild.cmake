# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: MIT

# Resolve explicit targets before enabling HIP; no device probe is needed when
# cross-compiling for a supported target.
if(GPU_TARGETS AND CMAKE_HIP_ARCHITECTURES AND
   NOT "${GPU_TARGETS}" STREQUAL "${CMAKE_HIP_ARCHITECTURES}")
  message(FATAL_ERROR "GPU_TARGETS and CMAKE_HIP_ARCHITECTURES must match")
endif()
if(GPU_TARGETS)
  set(CMAKE_HIP_ARCHITECTURES "${GPU_TARGETS}" CACHE STRING "HIP targets" FORCE)
elseif(CMAKE_HIP_ARCHITECTURES)
  set(GPU_TARGETS "${CMAKE_HIP_ARCHITECTURES}")
endif()
function(mori_validate_hip_targets)
  set(_mori_supported_archs gfx936 gfx938 gfx946)
  foreach(_arch IN LISTS ARGN)
    if(NOT _arch MATCHES "^gfx[0-9a-f]+(:[a-z0-9+-]+)*$")
      message(FATAL_ERROR "Invalid HIP target: ${_arch}")
    endif()
    string(REGEX REPLACE ":.*$" "" _base_arch "${_arch}")
    list(FIND _mori_supported_archs "${_base_arch}" _arch_index)
    if(_arch_index EQUAL -1)
      message(FATAL_ERROR "Unsupported MORI HIP target: ${_arch}; supported: ${_mori_supported_archs}")
    endif()
  endforeach()
endfunction()
mori_validate_hip_targets(${GPU_TARGETS})

# Respect caller-provided paths, then discover conventional ROCm/DTK installs.
foreach(_prefix "$ENV{ROCM_PATH}" "$ENV{DTKROOT}" /opt/rocm /opt/dtk /opt/hyhal)
  if(IS_DIRECTORY "${_prefix}")
    list(APPEND CMAKE_PREFIX_PATH "${_prefix}")
  endif()
endforeach()
list(REMOVE_DUPLICATES CMAKE_PREFIX_PATH)
if(NOT CMAKE_HIP_COMPILER)
  find_program(_mori_dcc NAMES dcc
    HINTS "$ENV{HIP_CLANG_PATH}" "$ENV{ROCM_PATH}/llvm/bin" "$ENV{DTKROOT}/llvm/bin")
  if(_mori_dcc)
    set(CMAKE_HIP_COMPILER "${_mori_dcc}" CACHE FILEPATH "HIP compiler")
  endif()
endif()
message(STATUS "MORI HIP compiler: ${CMAKE_HIP_COMPILER}")
message(STATUS "MORI HIP targets: ${CMAKE_HIP_ARCHITECTURES}")

# Some DTK MIOpen exports hard-code an unversioned librt.so that newer
# glibc installations no longer provide. Let the linker resolve -lrt there.
function(mori_fix_miopen_rt)
  if(TARGET MIOpen)
    get_target_property(_libs MIOpen INTERFACE_LINK_LIBRARIES)
    foreach(_lib IN LISTS _libs)
      if(_lib MATCHES "^/.*/librt[.]so$" AND NOT EXISTS "${_lib}")
        list(REMOVE_ITEM _libs "${_lib}")
        list(APPEND _libs rt)
        set_property(TARGET MIOpen PROPERTY INTERFACE_LINK_LIBRARIES "${_libs}")
      endif()
    endforeach()
  endif()
endfunction()
