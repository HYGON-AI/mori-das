# HCU CCO/RDMA test scope

This suite builds the 11 GDA cases and the multi-process lifecycle case from
`tests/cpp/cco` using the local sources and `cco_test_harness.hpp`. The
`test_hcu_` prefix keeps the binaries distinct from the upstream targets.
See the [RDMA test guide](HCU-CCO-RDMA-TEST-GUIDE.md) for the DTK build,
single-host checks and two-host UID launch.

## HCU validation cases

| CTest name | Purpose | Ranks |
| --- | --- | ---: |
| `hcu_cco_gda_barrier_2rank` | Repeated peer barriers using RDMA atomic signals | 2 |
| `hcu_cco_gda_counter_2rank` | Local completions after CQ polling | 2 |
| `hcu_cco_gda_defer_doorbell_2rank` | Deferred, immediate and caller-ordered posts, flush and SQ pressure | 2 |
| `hcu_cco_gda_flush_async_2rank` | Overlap flushAsync with incoming signals and wait for completion | 2 |
| `hcu_cco_gda_get_2rank` | One-sided RDMA reads into per-peer slots | 2 |
| `hcu_cco_gda_modes_2rank` | Threaded communicator lifecycle and NONE/FULL/RAIL QP counts | 2 |
| `hcu_cco_gda_multi_context_2rank` | Independent QP sets and repeated DevComm creation and teardown | 2 |
| `hcu_cco_gda_put_2rank` | All-to-all writes, remote signals and receive data | 2 |
| `hcu_cco_gda_signal_ut_4rank` | Contended atomic increments and partial signal consumption | 4 |
| `hcu_cco_gda_thread_aggregate_2rank` | Wavefront aggregation for put, putValue and get | 2 |
| `hcu_cco_gda_wraparound_2rank` | SQ index wraparound and end-to-end put | 2 |
| `hcu_cco_multiprocess_2rank` | Multiple DevComms, peer mappings and NONE/FULL/CROSSNODE/RAIL QP counts | 2 |

## Build and run

From a DTK build configured with `BUILD_TESTS=ON` and `BUILD_CCO=ON`,
select the socket interface, NIC and GID for this host as shown in the guide.

```bash
cmake --build "$build" --target hcu_cco_rdma -j 12
unset MORI_CCO_SKIP_GDA_FULL
ctest --test-dir "$build/hcu_test/cco-rdma" -N
ctest --test-dir "$build/hcu_test/cco-rdma" -j1 --output-on-failure --no-tests=error
```

CTest sets `CCO_GDR_CAPABLE=1` and `MORI_ENABLE_SDMA=0`. All 12 entries
run locally, with a 300-second timeout each. The signal test needs four free
GPUs. The other cases use two. An uppercase `SKIP` fails the entry, including
an omitted SQ subcase. A single-host run has no remote RAIL peers. Use the
two-host procedure to exercise scale-out traffic.
