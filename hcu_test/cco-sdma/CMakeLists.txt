# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: MIT

add_custom_target(hcu_cco_sdma)
set(HCU_CCO_RUNTIME_ENV "MORI_ENABLE_SDMA=1")

foreach(case_name IN ITEMS sdma_block sdma_edge sdma_get sdma_hip_dev_assign
                           sdma_put sdma_put2d sdma_put2d_shapes sdma_put_mt
                           sdma_signal sdma_wait_broadcast sdma_warp_issue)
  hcu_cco_add_transport_target(sdma ${case_name} HIP)
  foreach(ranks IN ITEMS 2 8)
    if(case_name STREQUAL "sdma_hip_dev_assign")
      hcu_cco_add_transport_test(sdma ${case_name} ${ranks}
                                 --n_processes ${ranks} --n_local_devices 1)
    else()
      hcu_cco_add_transport_test(sdma ${case_name} ${ranks})
    endif()
  endforeach()
endforeach()
