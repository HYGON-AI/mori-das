# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: MIT

if(NOT BUILD_CCO)
  return()
endif()

add_subdirectory(cco-lsa)

# The local transport harness uses fork and _exit. Flush each line so CTest
# sees a child's SKIP even when the parent reports a zero exit status.
find_program(HCU_STDBUF stdbuf REQUIRED)

function(hcu_cco_add_transport_target suite case_name language)
  set(target test_hcu_${case_name})
  set(source test_${case_name}.cpp)
  add_executable(${target} ${source})
  add_dependencies(hcu_cco_${suite} ${target})
  target_include_directories(${target} PRIVATE ${CMAKE_SOURCE_DIR}/include ${CMAKE_SOURCE_DIR}
                                      ${CMAKE_SOURCE_DIR}/tests/cpp/cco)
  target_link_libraries(${target} PRIVATE mori_cco pthread hip::host)
  if(language STREQUAL "HIP")
    set_source_files_properties(${source} PROPERTIES LANGUAGE HIP)
    target_link_libraries(${target} PRIVATE hip::device)
    if(GPU_TARGETS)
      set_target_properties(${target} PROPERTIES HIP_ARCHITECTURES "${GPU_TARGETS}")
    endif()
    if(MORI_DEVICE_NIC_DEFINE)
      target_compile_definitions(${target} PRIVATE ${MORI_DEVICE_NIC_DEFINE})
    endif()
  endif()
endfunction()

function(hcu_cco_add_transport_test suite case_name ranks)
  set(name hcu_cco_${case_name}_${ranks}rank)
  set(args ${ARGN})
  if(NOT args)
    set(args ${ranks})
  endif()
  add_test(NAME ${name}
           COMMAND ${HCU_STDBUF} -oL $<TARGET_FILE:test_hcu_${case_name}> ${args})
  set_tests_properties(${name} PROPERTIES
    ENVIRONMENT "${HCU_CCO_RUNTIME_ENV}"
    LABELS "cco;${suite}"
    RUN_SERIAL TRUE
    TIMEOUT 300
    FAIL_REGULAR_EXPRESSION "SKIP;=== [0-9]+/[^${ranks}] PASSED")
endfunction()

add_subdirectory(cco-rdma)
if(BUILD_CCO_SDMA)
  add_subdirectory(cco-sdma)
endif()
