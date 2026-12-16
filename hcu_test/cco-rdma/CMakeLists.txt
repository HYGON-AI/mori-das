# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: MIT

add_custom_target(hcu_cco_rdma)
set(HCU_CCO_RUNTIME_ENV "CCO_GDR_CAPABLE=1;MORI_ENABLE_SDMA=0")

foreach(case_name IN ITEMS gda_barrier gda_counter gda_defer_doorbell
                           gda_flush_async gda_get gda_multi_context gda_put
                           gda_thread_aggregate gda_wraparound)
  hcu_cco_add_transport_target(rdma ${case_name} HIP)
  hcu_cco_add_transport_test(rdma ${case_name} 2)
endforeach()

# Partial signal consumption needs at least three ranks.
hcu_cco_add_transport_target(rdma gda_signal_ut HIP)
hcu_cco_add_transport_test(rdma gda_signal_ut 4)

foreach(case_name IN ITEMS gda_modes multiprocess)
  hcu_cco_add_transport_target(rdma ${case_name} CXX)
  hcu_cco_add_transport_test(rdma ${case_name} 2)
endforeach()
