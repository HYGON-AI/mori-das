# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: MIT

find_package(MPI REQUIRED)

set(HCU_CCO_TEST_TIMEOUT_SECONDS 300)
set(HCU_CCO_MEMCHECK_TIMEOUT_SECONDS 1800)
set(HCU_CCO_UPSTREAM_TEST_DIR "${CMAKE_SOURCE_DIR}/tests/cpp/cco")
set(HCU_CCO_RUNTIME_ENV
    "CCO_GDR_CAPABLE=0;MORI_ENABLE_SDMA=0")

# Memcheck knobs. The test binary reads env vars and flags itself; wiring the
# defaults here lets a configure-time override drive both the 2-rank and the
# 8-rank CTest entries without touching the source:
#   cmake -DHCU_CCO_MEMCHECK_WINDOW_BYTES=256M -DHCU_CCO_MEMCHECK_WINDOW_ITERS=10 .
# VMM_BYTES empty means "auto = max(4 GiB, 2 x window)".
set(HCU_CCO_MEMCHECK_WINDOW_BYTES
    "8G"
    CACHE STRING "memcheck window size (8G, 1G, 256M, ...)")
set(HCU_CCO_MEMCHECK_WINDOW_ITERS
    "100"
    CACHE STRING "memcheck register/deregister rounds")
set(HCU_CCO_MEMCHECK_DEVCOMM_ITERS
    "1"
    CACHE STRING "memcheck DevComm create/destroy rounds per window round")
set(HCU_CCO_MEMCHECK_VMM_BYTES
    ""
    CACHE STRING "memcheck per-rank VMM slot (empty = 2 x window, min 4G)")

function(hcu_cco_configure_target target source language)
  add_executable(${target} ${source})
  target_include_directories(
    ${target}
    PRIVATE ${CMAKE_SOURCE_DIR}/include ${CMAKE_SOURCE_DIR}
            ${HCU_CCO_UPSTREAM_TEST_DIR} ${MPI_CXX_INCLUDE_DIRS})
  target_link_libraries(${target} PRIVATE mori_cco pthread ${MPI_CXX_LIBRARIES})

  if(language STREQUAL "HIP")
    set_source_files_properties(${source} PROPERTIES LANGUAGE HIP)
    target_link_libraries(${target} PRIVATE hip::host hip::device)
    if(DEFINED GPU_TARGETS)
      set_target_properties(${target} PROPERTIES HIP_ARCHITECTURES
                                                 "${GPU_TARGETS}")
    endif()
    if(MORI_DEVICE_NIC_DEFINE)
      target_compile_definitions(${target} PRIVATE ${MORI_DEVICE_NIC_DEFINE})
    endif()
  else()
    set_source_files_properties(${source} PROPERTIES LANGUAGE CXX)
    target_link_libraries(${target} PRIVATE hip::host)
  endif()
endfunction()

function(hcu_cco_add_direct_test name target)
  add_test(NAME ${name} COMMAND $<TARGET_FILE:${target}>)
  set_tests_properties(
    ${name}
    PROPERTIES TIMEOUT ${HCU_CCO_TEST_TIMEOUT_SECONDS}
               LABELS "hcu;cco")
endfunction()

function(hcu_cco_add_mpi_test name target ranks timeout labels)
  # Extra arguments after the label list are forwarded to the test binary.
  add_test(
    NAME ${name}
    COMMAND ${MPIEXEC_EXECUTABLE} --allow-run-as-root ${MPIEXEC_NUMPROC_FLAG}
            ${ranks} $<TARGET_FILE:${target}> ${ARGN})
  set_tests_properties(
    ${name}
    PROPERTIES TIMEOUT ${timeout}
               ENVIRONMENT "${HCU_CCO_RUNTIME_ENV}"
               LABELS "${labels}")
endfunction()

# HCU-specific ABI and CCO core lifecycle coverage.
hcu_cco_configure_target(test_hcu_fabric_abi test_hcu_fabric_abi.cpp CXX)
hcu_cco_add_direct_test(hcu_cco_fabric_abi test_hcu_fabric_abi)

hcu_cco_configure_target(test_hcu_cco_core test_hcu_cco_core.cpp CXX)
target_compile_definitions(test_hcu_cco_core PRIVATE MORI_WITH_MPI)
hcu_cco_add_mpi_test(hcu_cco_core_2rank test_hcu_cco_core 2
                     ${HCU_CCO_TEST_TIMEOUT_SECONDS} "hcu;cco;lsa")
hcu_cco_add_mpi_test(hcu_cco_core_8rank test_hcu_cco_core 8
                     ${HCU_CCO_TEST_TIMEOUT_SECONDS} "hcu;cco;lsa")

hcu_cco_configure_target(test_hcu_lsa_fabric test_hcu_lsa_fabric.cpp HIP)
target_compile_definitions(test_hcu_lsa_fabric PRIVATE MORI_WITH_MPI)
hcu_cco_add_mpi_test(hcu_cco_lsa_fabric_2rank test_hcu_lsa_fabric 2
                     ${HCU_CCO_TEST_TIMEOUT_SECONDS} "hcu;cco;lsa;fabric")
hcu_cco_add_mpi_test(hcu_cco_lsa_fabric_8rank test_hcu_lsa_fabric 8
                     ${HCU_CCO_TEST_TIMEOUT_SECONDS} "hcu;cco;lsa;fabric")

# Re-register the upstream CCO-only and LSA cases as an isolated HCU suite.
# The original sources and their AMD CTest registrations remain unchanged.
hcu_cco_configure_target(
  test_hcu_cco_fabric_probe_last_error
  test_hcu_cco_fabric_probe_last_error.cpp CXX)
target_compile_definitions(test_hcu_cco_fabric_probe_last_error
                           PRIVATE MORI_WITH_MPI)
hcu_cco_add_mpi_test(hcu_cco_fabric_probe_last_error_2rank
                     test_hcu_cco_fabric_probe_last_error 2
                     ${HCU_CCO_TEST_TIMEOUT_SECONDS} "hcu;cco;fabric")

hcu_cco_configure_target(test_hcu_cco_team test_hcu_cco_team.cpp HIP)
hcu_cco_add_direct_test(hcu_cco_team test_hcu_cco_team)

foreach(lsa_case IN ITEMS barrier allreduce memcheck)
  set(target test_hcu_lsa_${lsa_case})
  hcu_cco_configure_target(${target} test_hcu_lsa_${lsa_case}.cpp HIP)
  target_compile_definitions(${target} PRIVATE MORI_WITH_MPI)

  if(lsa_case STREQUAL "memcheck")
    set(case_timeout ${HCU_CCO_MEMCHECK_TIMEOUT_SECONDS})
    set(case_args --window-bytes ${HCU_CCO_MEMCHECK_WINDOW_BYTES}
                  --window-iters ${HCU_CCO_MEMCHECK_WINDOW_ITERS}
                  --devcomm-iters ${HCU_CCO_MEMCHECK_DEVCOMM_ITERS})
    if(HCU_CCO_MEMCHECK_VMM_BYTES)
      list(APPEND case_args --vmm-bytes ${HCU_CCO_MEMCHECK_VMM_BYTES})
    endif()
  else()
    set(case_timeout ${HCU_CCO_TEST_TIMEOUT_SECONDS})
    set(case_args "")
  endif()

  hcu_cco_add_mpi_test(hcu_cco_lsa_${lsa_case}_2rank ${target} 2
                       ${case_timeout} "hcu;cco;lsa" ${case_args})
  hcu_cco_add_mpi_test(hcu_cco_lsa_${lsa_case}_8rank ${target} 8
                       ${case_timeout} "hcu;cco;lsa" ${case_args})
endforeach()
