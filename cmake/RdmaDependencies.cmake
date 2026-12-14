# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: MIT

find_path(MORI_IBVERBS_INCLUDE_DIR NAMES infiniband/verbs.h REQUIRED)
find_path(MORI_MLX5_INCLUDE_DIR NAMES infiniband/mlx5dv.h REQUIRED)
find_library(MORI_IBVERBS_LIBRARY NAMES ibverbs REQUIRED)

add_library(mori_rdma_dependencies INTERFACE)
target_include_directories(mori_rdma_dependencies SYSTEM INTERFACE
  "${MORI_IBVERBS_INCLUDE_DIR}" "${MORI_MLX5_INCLUDE_DIR}")
target_link_libraries(mori_rdma_dependencies INTERFACE "${MORI_IBVERBS_LIBRARY}")
message(STATUS "MORI ibverbs: ${MORI_IBVERBS_LIBRARY} (${MORI_IBVERBS_INCLUDE_DIR})")

if(USE_MLX5)
  find_library(MORI_MLX5_LIBRARY NAMES mlx5 REQUIRED)
  target_link_libraries(mori_rdma_dependencies INTERFACE "${MORI_MLX5_LIBRARY}")
  message(STATUS "MORI mlx5: ${MORI_MLX5_LIBRARY} (${MORI_MLX5_INCLUDE_DIR})")
endif()
