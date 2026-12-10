add_library(
  mori_ops
  dispatch_combine/dispatch_combine.cpp dispatch_combine/internode_v1.cpp
  dispatch_combine/low_latency_async.cpp cast.cpp)

if(USE_ROCM AND ENABLE_STANDARD_MOE_ADAPT AND (USE_MLX5 OR USE_SHCA))
  target_sources(
    mori_ops PRIVATE
    dispatch_combine/chunked_sync.cpp
    dispatch_combine/hcu_chunked_sync_bf16.cpp
    dispatch_combine/hcu_chunked_sync_quant_single.cpp
    dispatch_combine/hcu_chunked_sync_quant_multi.cpp)
endif()
target_include_directories(mori_ops PUBLIC ${CMAKE_SOURCE_DIR}/)
target_link_libraries(mori_ops mori_application mori_shmem mori_logging
                      hip::host hip::device)
target_include_directories(mori_ops PUBLIC ${CMAKE_SOURCE_DIR}/include)

if(ENABLE_PROFILER)
  target_link_libraries(mori_ops mori_profiler_interface)
endif()
