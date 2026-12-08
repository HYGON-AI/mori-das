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

add_library(
  mori_application SHARED
  bootstrap/mpi_bootstrap.cpp
  bootstrap/torch_bootstrap.cpp
  bootstrap/socket_bootstrap.cpp
  bootstrap/local_bootstrap.cpp
  transport/rdma/rdma.cpp
  transport/rdma/providers/mlx5/mlx5.cpp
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
