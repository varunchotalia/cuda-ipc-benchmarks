# Device RMA across nodes (GDAKI)

`MPIX_Put` / `MPIX_Get` / `MPIX_Win_flush_all` on a window that spans nodes.
Peers on other nodes are reached through NVSHMEM IBGDA: the GPU thread writes
the NIC's work request and rings its doorbell itself. Every NVSHMEM log below
says "NIC handler will be GPU", so it is real IBGDA, not the CPU proxy.
nvwulf h200x4 nodes, CUDA 12.8, NVSHMEM from HPC SDK 25.3, Open MPI 4.1.8.

## Correctness

- Test: `winipc/tests/test_gdaki_rma.cu`, run by `scripts/jobs/gdaki/run_gdaki_rma.sbatch`.
- Each run: put + flush at thread, warp and block scope; get at each scope; a
  flag test (data, flush, flag; the target spins on the flag); put/get from a
  registered `cudaMalloc` buffer; an out-of-range target displacement.

| Run | Setup | Peers | Result |
|---|---|---|---|
| A | 2 nodes x 1 GPU | all NIC | PASS (job 19797943) |
| B | 2 nodes x 2 GPUs | NVLink + NIC mixed | PASS (job 19797943) |
| C | 1 node, NVSHMEM P2P off, `WINIPC_GDAKI=force` | NIC loopback | PASS (jobs 19797943, 19797944, 19800951) |
| D | 1 node, `WINIPC_GDAKI=force` | NVLink through NVSHMEM | PASS (job 19800951) |
| E | 1 node, no GDAKI | same-node regression test | PASS (jobs 19797943, 19800951) |

Run D failed in job 19797943 (6 fails). The test was at fault: nothing kept a
rank's `cudaMemset` of its window from racing with the peer's first puts.
After a barrier was added, it passed.

## Speed: GPU-initiated vs host MPI

- Benchmark: `winipc/bench/bench_gdaki.cu`, run by `scripts/jobs/gdaki/run_bench_gdaki.sbatch`.
- Setup: 2 nodes, 1 GPU each. A ping-pong; one-way = round trip / 2.
- Each case is the median of 5 timed runs, and the whole job runs twice in
  opposite orders.
- Job 19801874 ran on h200x4-03/04. Job 19806951 ran on h200x4-02/04; the
  numbers below are from that job.

| Mode | What one message is |
|---|---|
| `mpi_nokernel` | `MPI_Send`/`MPI_Recv` of device buffers, no kernels |
| `mpi` | Kernel ends, CPU waits for it, `MPI_Send`/`MPI_Recv`, next kernel launches |
| `gdaki` | One kernel for all messages: `MPIX_Put`, flush, flag put, flush |
| `nv_qall` | The same in raw NVSHMEM: put, every thread quiets, flag, quiet |
| `nv_q1` | As `nv_qall`, but one thread per block quiets |
| `nv_fence` | Put, fence, flag; no wait in the loop |
| `nv_signal` | `nvshmemx_putmem_signal_nbi_block`: data and flag in one call, no wait |

One-way time in µs. Small = 8 B to 4 KiB with 1 block; the times are flat
across that range.

| Mode | Small | 2 MiB, 1 block | 2 MiB, 32 blocks |
|---|---|---|---|
| `mpi_nokernel` | 6.8–8.1 | 92 | 92 |
| `mpi` | 12.4–13.7 | 97 | 97 (21.5 GB/s) |
| `gdaki` | 24–27 | 140–163 | 144–197 |
| `nv_qall` | 23–26 | 107–161 | 100 |
| `nv_q1` | 21–26 | 159–180 | 116–156 |
| `nv_fence` | 21–26 | 143–188 | 101–147 |
| `nv_signal` | 12–13 (16 once) | 99–149 | **45 (46–47 GB/s)** |

The CPU proxy (`NVSHMEM_IB_ENABLE_IBGDA=0`, job 19801874) was far behind:
360–450 µs one-way for small messages, and about 5.5 ms with 32 blocks.

Many 32–256 KiB medians land at exactly 43.31 µs one-way, across unrelated
modes. That looks like a timer or polling artifact, not transfer time, so the
mid sizes are left out here.

## What it shows

- **The kernel boundary costs about 6 µs per message**: `mpi` minus `mpi_nokernel`.
- **Waiting for the NIC between data and flag costs about 12 µs.** Every mode
  that waits takes 21–27 µs. Who waits makes no difference, because
  `nvshmem_quiet` already waits on all of the GPU's NIC queues. Fence is no
  cheaper: IBGDA turns it into a quiet when the GPU has more than one queue.
- **With no wait (`nv_signal`), small messages tie the host path at 12 µs,**
  and 2 MiB over 32 blocks runs at 46 GB/s: twice what MPI gets (21.5 GB/s).
- **Put + flush cannot express "data, then flag" without that wait.** The
  device API in mpiwg-rma PR #13 has only Put, Get and flush, so it cannot
  reach the `nv_signal` numbers. A put-with-notify (as in NVSHMEM's
  `putmem_signal`) would close the gap.
