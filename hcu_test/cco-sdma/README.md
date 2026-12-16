# HCU CCO/SDMA test scope

The suite builds 11 local copies of the SDMA cases from `tests/cpp/cco`.
Each `test_hcu_sdma_*` binary has a two-rank and an eight-rank CTest entry
on one host. See the [SDMA test guide](HCU-CCO-SDMA-TEST-GUIDE.md) for DTK
configuration, device assignment and the Put2D checks.

## HCU validation cases

| CTest name | Purpose | Ranks |
| --- | --- | ---: |
| `hcu_cco_sdma_block_{2,8}rank` | Block-cooperative put and get across queues | 2/8 |
| `hcu_cco_sdma_edge_{2,8}rank` | Ring wraparound and zero-byte copies | 2/8 |
| `hcu_cco_sdma_get_{2,8}rank` | Pull peer data into local receive slots | 2/8 |
| `hcu_cco_sdma_hip_dev_assign_{2,8}rank` | Per-process HIP device visibility and allgather | 2/8 |
| `hcu_cco_sdma_put_{2,8}rank` | All-to-all put and quiet | 2/8 |
| `hcu_cco_sdma_put2d_{2,8}rank` | Strided put/get, batching, mixed queues and ring wraparound | 2/8 |
| `hcu_cco_sdma_put2d_shapes_{2,8}rank` | Alignment, wide and tall rectangles, splitting and signals | 2/8 |
| `hcu_cco_sdma_put_mt_{2,8}rank` | One process with a host thread per GPU | 2/8 |
| `hcu_cco_sdma_signal_{2,8}rank` | Queue drain, local and remote signals, waits and data visibility | 2/8 |
| `hcu_cco_sdma_wait_broadcast_{2,8}rank` | Broadcast and engine-side waits with eight queues per peer | 2/8 |
| `hcu_cco_sdma_warp_issue_{2,8}rank` | Multiple lanes issuing to shared and separate queues | 2/8 |

## Build and run

Configure a DTK build with `BUILD_TESTS=ON`, `BUILD_CCO=ON` and
`BUILD_CCO_SDMA=ON`. Select a usable NIC if required by local context setup.

```bash
cmake --build "$build" --target hcu_cco_sdma -j 12
export MORI_SOCKET_IFNAME=lo
ctest --test-dir "$build/hcu_test/cco-sdma" -N
ctest --test-dir "$build/hcu_test/cco-sdma" -j1 --output-on-failure --no-tests=error
```

CTest sets `MORI_ENABLE_SDMA=1`, runs serially and limits each entry to
300 seconds. Use `-R '_2rank$'` for the 11 two-GPU cases. The full set of
22 entries requires eight available GPUs. A printed `SKIP` fails the entry
because some binaries return success when queue creation is skipped.
