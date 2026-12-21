# HCU CCO/LSA test scope

This directory owns the DTK/HCU validation suite. Every selected CCO/LSA case
has an HCU-local entry source in this directory. Entries that need no HCU code
change include the corresponding upstream implementation, so
`tests/cpp/cco` remains unchanged while all HCU targets and runtime policy stay
under `hcu_test/cco-lsa`.

## Upstream inventory

| Category | Count | Cases | HCU CCO/LSA suite |
| --- | ---: | --- | --- |
| CCO core | 4 | `fabric_probe_last_error`, `host`, `multiprocess`, `team` | Included; mixed GDA portions of `host`/`multiprocess` are replaced by `test_hcu_cco_core` |
| LSA | 3 | `lsa_barrier`, `lsa_allreduce`, `lsa_memcheck` | Included unchanged as HCU-prefixed targets |
| GDA | 11 | `gda_barrier`, `gda_counter`, `gda_defer_doorbell`, `gda_flush_async`, `gda_get`, `gda_modes`, `gda_multi_context`, `gda_put`, `gda_signal_ut`, `gda_thread_aggregate`, `gda_wraparound` | Excluded from pure CCO/LSA validation |
| SDMA | 11 | `sdma_block`, `sdma_edge`, `sdma_get`, `sdma_hip_dev_assign`, `sdma_put`, `sdma_put2d`, `sdma_put2d_shapes`, `sdma_put_mt`, `sdma_signal`, `sdma_wait_broadcast`, `sdma_warp_issue` | Excluded from pure CCO/LSA validation |

`test_host` requests default GDA plus hybrid/rail barriers. `test_multiprocess`
explicitly validates FULL/CROSSNODE/RAIL GDA QPs. Running either unchanged would
make a GDA result part of the LSA acceptance result. `test_hcu_cco_core` retains
their CCO lifecycle coverage while explicitly setting GDA NONE, all GDA
resource counts to zero, and SDMA queues to zero.

The HCU-local upstream entries are:

- `test_hcu_cco_fabric_probe_last_error.cpp`
- `test_hcu_cco_team.cpp`
- `test_hcu_lsa_barrier.cpp`
- `test_hcu_lsa_allreduce.cpp`
- `test_hcu_lsa_memcheck.cpp`

## HCU validation cases

| CTest name | Purpose | Ranks |
| --- | --- | ---: |
| `hcu_cco_fabric_abi` | DTK Fabric token and VMM ABI probe | 1 |
| `hcu_cco_fabric_probe_last_error_2rank` | CommCreate Fabric probe and HIP sticky-error hygiene | 2 |
| `hcu_cco_team` | CCO team descriptors and rank mappings | host-only |
| `hcu_cco_core_{2,8}rank` | Comm/Mem/Window/DevComm lifecycle, allocator reuse, Fabric selection, LSA peer reads, and resource teardown | 2/8 |
| `hcu_cco_lsa_fabric_{2,8}rank` | Persistent A plus repeated B/B2 windows, LSA barrier, load/store, sum, and token lifetime | 2/8 |
| `hcu_cco_lsa_barrier_{2,8}rank` | All upstream LSA barrier UT cases | 2/8 |
| `hcu_cco_lsa_allreduce_{2,8}rank` | Block/warp/thread multi-slot LSA allreduce | 2/8 |
| `hcu_cco_lsa_memcheck_{2,8}rank` | Repeated 8 GiB window and DevComm lifecycle | 2/8 |

Every device-runtime CTest uses:

```text
CCO_GDR_CAPABLE=0
MORI_ENABLE_SDMA=0
```

The HCU core test directly verifies that `ccoCommCreate()` selected the Fabric
handle type before exercising the CCO/LSA lifecycle. Production fallback
behavior is not changed for test enforcement.

Before running the suite, independently verify that the required gfx938 HCUs
are idle. gfx936 is compile-only and must not run these cases.
