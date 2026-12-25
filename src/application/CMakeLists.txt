find_package(MPI REQUIRED)
find_package(hsa-runtime64 REQUIRED)
find_package(hsakmt REQUIRED)
include(CheckCXXSourceCompiles)
set(CMAKE_REQUIRED_LIBRARIES hsakmt::hsakmt)
check_cxx_source_compiles("#include <hsakmt/hsakmt.h>
int main() { return static_cast<int>(HSA_QUEUE_SDMA_BY_ENG_ID); }"
  MORI_HAS_SDMA_ENGINE_QUEUE)
unset(CMAKE_REQUIRED_LIBRARIES)
#find_library(IONIC_LIBRARY 
#  NAMES ionic 
#  HINTS /lib/x86_64-linux-gnu
#  REQUIRED
#)
execute_process(
  COMMAND ${PYTHON_EXECUTABLE} -c "import torch; print(torch.utils.cmake_prefix_path)"
  WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
  OUTPUT_VARIABLE TORCH_DIR
  OUTPUT_STRIP_TRAILING_WHITESPACE)
cmake_path(SET TORCH_CMAKE_DIR NORMALIZE "${TORCH_DIR}/Torch")
list(APPEND CMAKE_PREFIX_PATH ${TORCH_CMAKE_DIR})
message(STATUS "Found LibTorch CMake Path: ${CMAKE_PREFIX_PATH}")

find_package(Torch REQUIRED)
if(USE_ROCM)
  mori_fix_miopen_rt()
endif()

add_library(
  mori_application SHARED
  bootstrap/mpi_bootstrap.cpp
  bootstrap/torch_bootstrap.cpp
  bootstrap/socket_bootstrap.cpp
  bootstrap/local_bootstrap.cpp
  transport/rdma/rdma.cpp
  transport/rdma/providers/bnxt/bnxt.cpp
  transport/rdma/providers/ionic/ionic.cpp
  transport/rdma/providers/ibverbs/ibverbs.cpp
  transport/tcp/tcp.cpp
  transport/sdma/anvil.cpp
  memory/symmetric_memory.cpp
  memory/va_manager.cpp
  memory/memory_region.cpp
  context/context.cpp
  topology/gpu.cpp
  topology/net.cpp
  topology/node.cpp
  topology/pci.cpp
  topology/system.cpp)

if(USE_MLX5)
  target_sources(mori_application PRIVATE transport/rdma/providers/mlx5/mlx5.cpp)
endif()

if(USE_SHCA)
  find_path(MORI_SHCA_INCLUDE_DIR NAMES infiniband/shca_dv.h REQUIRED)
  find_library(MORI_SHCA_LIBRARY NAMES shca REQUIRED)
  if(NOT EXISTS "${MORI_SHCA_INCLUDE_DIR}/infiniband/shca_ifc.h")
    message(FATAL_ERROR "USE_SHCA=ON requires infiniband/shca_ifc.h in ${MORI_SHCA_INCLUDE_DIR}")
  endif()
  target_sources(mori_application PRIVATE transport/rdma/providers/shca/shca.cpp)
  target_include_directories(mori_application PUBLIC "${MORI_SHCA_INCLUDE_DIR}")
  target_link_libraries(mori_application "${MORI_SHCA_LIBRARY}")
endif()

target_include_directories(mori_application PUBLIC ${CMAKE_SOURCE_DIR}/include)
target_include_directories(mori_application PUBLIC ${CMAKE_SOURCE_DIR})
if(MORI_HAS_SDMA_ENGINE_QUEUE)
  target_compile_definitions(mori_application PRIVATE MORI_HAS_SDMA_ENGINE_QUEUE=1)
endif()
target_link_libraries(
  mori_application
  MPI::MPI_CXX
  mori_rdma_dependencies
  hip::host
  hip::device
  rocm_smi64
  pci
  mori_logging
  hsa-runtime64::hsa-runtime64
  ${CMAKE_DL_LIBS}
  hsakmt::hsakmt)
#  ${IONIC_LIBRARY})

if(USE_BNXT)
  target_link_libraries(mori_application ${BNXT_RE_LIB})
endif()

if(USE_IONIC)
	target_link_libraries(mori_application ${IONIC_LIB})
endif()

target_include_directories(mori_application PUBLIC ${TORCH_INCLUDE_DIRS})
target_link_libraries(mori_application c10 torch torch_cpu c10_hip torch_hip)

# Compile the private v1 SHMEM calibration module during the normal library build.
get_filename_component(_topo_compiler_dir "${CMAKE_HIP_COMPILER}" DIRECTORY)
find_program(MORI_TOPO_HIPCC hipcc
  HINTS "${_topo_compiler_dir}/../../bin" "${ROCM_PATH}/bin" "$ENV{ROCM_PATH}/bin"
  REQUIRED)
separate_arguments(_topo_hip_flags NATIVE_COMMAND "${CMAKE_HIP_FLAGS}")
set(_topo_arch_flags "")
foreach(_arch IN LISTS CMAKE_HIP_ARCHITECTURES)
  list(APPEND _topo_arch_flags "--offload-arch=${_arch}")
endforeach()
file(GLOB_RECURSE _topo_headers CONFIGURE_DEPENDS
     "${CMAKE_SOURCE_DIR}/include/mori/*.hpp" "${CMAKE_SOURCE_DIR}/include/mori/*.h")
set(_topo_image "${CMAKE_CURRENT_BINARY_DIR}/nic_probe.hsaco")
set(_topo_embedded "${CMAKE_CURRENT_BINARY_DIR}/nic_probe_image.cpp")
add_custom_command(OUTPUT "${_topo_image}"
  COMMAND "${MORI_TOPO_HIPCC}" --genco ${_topo_arch_flags} ${_topo_hip_flags} -std=c++17 -O2
          -DHIP_ENABLE_WARP_SYNC_BUILTINS
          "$<$<BOOL:$<TARGET_PROPERTY:mori_application,COMPILE_DEFINITIONS>>:-D$<JOIN:$<TARGET_PROPERTY:mori_application,COMPILE_DEFINITIONS>,;-D>>"
          "-I$<JOIN:$<TARGET_PROPERTY:mori_application,INCLUDE_DIRECTORIES>,;-I>"
          "${CMAKE_CURRENT_SOURCE_DIR}/topology/nic_probe.hip" -o "${_topo_image}"
  DEPENDS topology/nic_probe.hip topology/detail/probe_types.hpp ${_topo_headers}
  COMMAND_EXPAND_LISTS VERBATIM)
add_custom_command(OUTPUT "${_topo_embedded}"
  COMMAND "${CMAKE_COMMAND}" "-DINPUT=${_topo_image}" "-DOUTPUT=${_topo_embedded}"
          -P "${CMAKE_SOURCE_DIR}/cmake/EmbedTopologyProbe.cmake"
  DEPENDS "${_topo_image}" "${CMAKE_SOURCE_DIR}/cmake/EmbedTopologyProbe.cmake"
  VERBATIM)
target_sources(mori_application PRIVATE topology/auto_select.cpp topology/nic_probe.cpp
                                        "${_topo_embedded}")
