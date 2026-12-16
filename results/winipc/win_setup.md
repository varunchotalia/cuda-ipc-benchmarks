# Window construction cost: job 11680410 (November 2026)

How long it takes to build a window once, before any communication.
`winipc/bench/bench_win_setup.cu`, run by `scripts/jobs/winipc/run_win_setup.sbatch`.
Node h200x8-03 (H200 SXM, NVSwitch, every GPU pair reachable), np=4,
commit `17cd68e`. Three trials; each mode runs in its own process per trial.

Three ways to get a buffer every rank can reach:

- **host**: `MPI_Win_allocate` over host memory, no interposer. What a plain
  MPI window costs.
- **manual**: hand-written CUDA IPC. `cudaMalloc`, `cudaIpcGetMemHandle`,
  `MPI_Allgather` of the handles, then `cudaIpcOpenMemHandle` for every peer.
- **winipc**: `MPI_Win_allocate` with `cuda_ipc=1` through the interposer,
  delivery probe on (`verify=1`, the default) or off (`verify=0`).

**setup** is create plus the peer opens (for winipc with `verify=0` the opens
move from create into `MPI_Win_shared_query`, so setup counts both). Each
step is barrier-fenced and taken as the max over ranks. **first** is the first
window in the process; **steady** is the median of the next 19. Context
creation (`cudaFree(0)`) happens before timing starts.

## Results (ms, median of 3 trials)

| bytes | mode | setup, first | setup, steady | free, steady |
|--:|---|--:|--:|--:|
| 4 MiB | host | 3.7 | 2.9 | 2.0 |
| 4 MiB | manual | 24.4 | 12.7 | 1.2 |
| 4 MiB | winipc, verify=1 | 110.9 | 4.0 | 1.0 |
| 4 MiB | winipc, verify=0 | 108.5 | 3.1 | 1.0 |
| 256 MiB | host | 167.5 | 166.4 | 153.2 |
| 256 MiB | manual | 24.3 | 13.2 | 1.7 |
| 256 MiB | winipc, verify=1 | 114.3 | 4.6 | 1.1 |
| 256 MiB | winipc, verify=0 | 111.9 | 3.8 | 1.1 |

Where WinIPC's first window goes (4 MiB, verify=1, median of 3; phases are
each the max over ranks, so they need not add up):

| phase | first | steady |
|---|--:|--:|
| real `PMPI_Win_create` over the device buffer | 91.5 | 1.6 |
| `cudaMalloc` | 15.1 | 0.4 |
| `MPI_Allgather` of handles | 2.8 | 0.1 |
| delivery probe (writes + checks) | 1.5 | 1.0 |
| peer opens | 0.0 | 0.9 |
| export, checks | 0.6 | 0.1 |

## What it shows

1. **WinIPC's first window costs about 110 ms, and almost all of it is the
   real MPI window**, not WinIPC's own work. The interposer hands the device
   buffer to `PMPI_Win_create`, and the first such call takes about 90 ms.
   Later ones take 1.6 ms. The cause is not measured. One guess: Open MPI/UCX
   doing one-off CUDA setup the first time it sees device memory in a window.
   This matches the talk's earlier "about 97 ms" figure.
2. **After the first window, WinIPC is cheaper than hand-written IPC**: 3–5 ms
   vs about 13 ms. Almost all of manual's cost is `cudaIpcOpenMemHandle` for
   three peers (about 12 ms every time), while WinIPC's opens take about
   1 ms. Why the same call is ten times cheaper inside WinIPC is not known.
   One guess, not checked: the real MPI window has already mapped the peers,
   so the driver reuses that mapping.
3. **The delivery probe costs about 1 ms per window** (steady: 4.0 vs 3.1 ms
   at 4 MiB). On the first window it disappears into the 90 ms.
4. **Size barely matters for GPU windows; it dominates host windows.** At
   256 MiB a host window takes 166 ms to build and 153 ms to free, every
   time. WinIPC and manual stay within a few ms of their 4 MiB cost.
5. WinIPC's first `cudaMalloc` takes 15 ms, while manual's whole create
   (including its `cudaMalloc`) takes 0.6 ms. Not explained.

Caveats: np=4 only (np=8 was not run), one node, one job. One outlier:
trial 1 at 256 MiB, verify=1, first window, took 265 ms (probe 91 ms, real
window 149 ms); the other two trials took 104 and 114 ms. The median above
hides it.
