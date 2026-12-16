# WinIPC

WinIPC lets an MPI program get direct pointers to other GPUs' memory through
standard MPI window calls. It is a PMPI interposer: load it with `LD_PRELOAD`
in front of any MPI library. Windows over GPU memory are backed by CUDA IPC
(same node) or CUDA fabric handles (multi-node NVLink).
`MPI_Win_shared_query` then returns a device pointer to the target's memory,
which kernels can load from and store to.

> The file is still `mpiwrap_ipc.cc` and the library is `libmpiwrap.so`. Queued
> Slurm jobs use those names, so the rename waits until they finish.

## What it changes

| Call | Behavior |
|---|---|
| `MPI_Win_allocate` | With info `cuda_ipc=1`, allocates device memory and returns it in `baseptr`. Without that key, it passes straight through. |
| `MPI_Win_create` | If `base` is a device pointer, exchanges IPC handles. Host memory passes straight through. |
| `MPI_Win_shared_query` | Returns the target's device pointer, size and `disp_unit`. |
| `MPI_Win_free` | Unmaps peers and frees memory WinIPC allocated. |
| `MPIX_Win_get_device_handle` | Extension (proposed `MPI_Win_get_device_handle`, mpiwg-rma PR #13). Returns a device-side window for `MPIX_Put` / `MPIX_Get` / `MPIX_Win_flush_all` in [include/winipc_device.cuh](include/winipc_device.cuh). |

All other MPI calls go to the real MPI library unchanged.

## Device RMA across nodes (GDAKI)

Compile the application with `-DMPIW_GDAKI` and `-rdc=true`, and link
NVSHMEM (`libnvshmem_device.a`, `-lnvshmem_host`). Then a `cuda_ipc=1`
window from `MPI_Win_allocate` that spans nodes, on a communicator congruent
with `MPI_COMM_WORLD`, comes from NVSHMEM's symmetric heap. Its device handle
reaches every peer:

- **Same-node peers** that NVSHMEM maps over NVLink and that pass the delivery
  probe use plain loads and stores.
- **Every other peer** goes through the NIC, posted by the GPU thread itself
  (NVSHMEM IBGDA, no CPU proxy). `MPIX_Win_flush_all` then waits for the NIC.
- **`MPI_Win_shared_query`** reports NIC-only peers as unavailable (size 0),
  since there is no pointer to them.
- **The heap is symmetric:** every rank allocates the largest size any rank
  asked for.

NVSHMEM has to be initialised from the application's own binary. So the
header registers callbacks with the interposer at load time, and the
interposer calls NVSHMEM only through them. Results are in
[results/winipc/gdaki.md](../results/winipc/gdaki.md).

## Peers that can't be reached

Following MPI 4.1 §13.2.3, `MPI_Win_shared_query` reports such a peer as
**success with size 0** and a NULL base. The application tests the size and
sends to that peer with ordinary MPI. A peer is unavailable when:

- it is on another node and the system has no fabric handles (or `WINIPC_DISABLE_FABRIC=1`);
- `cudaDeviceCanAccessPeer` says no;
- the delivery probe fails (below).

**Delivery probe.** On H200 NVL nodes (two 4-GPU NVLink islands),
`cudaDeviceCanAccessPeer` returns true across islands and the IPC open
succeeds, but stores silently never arrive. So at window creation each rank
writes a marker into every peer's memory, and each owner checks which markers
arrived. A pair counts as reachable only if markers arrived in both
directions, so the two ranks always agree on whether to use IPC or MPI
for each other; otherwise both report the other unavailable. This
costs two barriers and one `Alltoall` per window. Any built-in version needs
the same check or an equivalent.

## Usage

```c
MPI_Info info;
MPI_Info_create(&info);
MPI_Info_set(info, "cuda_ipc", "1");
double *mine;
MPI_Win_allocate(bytes, sizeof(double), info, comm, &mine, &win);

for (int p = 0; p < nprocs; p++) {
    MPI_Aint sz; int disp;
    MPI_Win_shared_query(win, p, &sz, &disp, &peer[p]);
    use_mpi[p] = (sz == 0);   // unavailable: fall back to MPI_Isend/Irecv
}
// kernels write through peer[p]; then cudaDeviceSynchronize + MPI_Barrier
```

```bash
LD_PRELOAD=/path/to/libmpiwrap.so mpirun -np 4 ./app
```

## Limits

- **Synchronization is the application's job.** WinIPC does not intercept
  fence, lock or flush. Complete GPU stores (`cudaDeviceSynchronize` or a
  device fence), then synchronize ranks (a barrier or a message).
- **Multi-node windows only support pointer access.** When a window spans nodes, the real MPI
  window has size 0. `MPI_Put`/`MPI_Get` on it do not reach the GPU memory.
- **Fabric handles require `MPI_Win_allocate`** (VMM memory) and a running
  IMEX daemon. `MPI_Win_create` over a `cudaMalloc` pointer is same-node IPC only.
- **The device handle** supports same-node IPC windows and GDAKI windows
  (above), not fabric ones.
  The device RMA supports contiguous predefined datatypes only, using
  standard-ABI handles (`MPIX_ABI_DOUBLE`, etc.).
- At window creation, a failed IPC handle export or fabric allocation calls
  `MPI_Abort`. It is not returned as an error code.
- It is not thread-safe: window state is in a global map with no lock.

## Environment variables

| Variable | Effect |
|---|---|
| `WINIPC_DISABLE_FABRIC=1` | Use per-peer IPC with MPI fallback even on fabric-capable hardware. `MPIWRAP_DISABLE_FABRIC` still works. |
| `WINIPC_GDAKI=0` / `force` | Off: never use GDAKI. Force: use it even for windows on one node (for testing NIC loopback). Default: only for windows that span nodes, and only if the app was built with `-DMPIW_GDAKI`. |
| `WINIPC_VERIFY_PEERS=0` | Skip the delivery probe. Only use it to reproduce results from before the probe was added. |

Log lines are written to stderr and start with `[winipc]`.

## Build and test

Build with a C++ compiler, **not nvcc**. nvcc links `libnvomp`, which makes
`LD_PRELOAD` fail. From the repository root:

```bash
cmake -B build && cmake --build build --target mpiwrap test_ipc_win
LD_PRELOAD=$PWD/build/libmpiwrap.so mpirun -np 2 ./build/test_ipc_win
```

Without CMake:

```bash
mpicxx -O2 -fPIC -shared -I$CUDA_HOME/include winipc/mpiwrap_ipc.cc \
    -o libmpiwrap.so -L$CUDA_HOME/lib64 -L$CUDA_HOME/lib64/stubs -lcudart -lcuda
```

The `stubs` directory is only needed on machines without a GPU driver, such as login nodes.

| File | Contents |
|---|---|
| `mpiwrap_ipc.cc` | The interposer: the intercepted MPI calls and `MPIX_Win_get_device_handle`. Includes `internal/` (one translation unit) |
| `internal/` | What those calls use: `common.h` (window metadata, timers, helpers), `fabric.cc` (fabric handles), `probe.cc` (delivery probe), `gdaki.cc` (inter-node device RMA) |
| `include/` | What apps include: `winipc_device.cuh` (`MPIX_Put`/`Get`/`Win_flush_all`) and `winipc_dev_win.h` (device-side window, shared with the interposer) |
| `tests/test_ipc_win.cu`, `bench/bench_ipc.cu`, `bench/bench_kernels.cu` | Sanity check: bandwidth, latency and atomics between 2 GPUs |
| `tests/test_device_rma.cu`, `bench/bench_device_rma.cu` | Device RMA test and benchmark |
| `tests/test_gdaki_rma.cu`, `bench/bench_gdaki.cu` | Inter-node device RMA test, and GDAKI vs host MPI |
| `bench/bench_win_setup.cu` | Window construction cost |
| `tests/test_island_p2p.cu` | Shows the cross-island store failure on H200 NVL |
