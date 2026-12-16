// mpiwrap_ipc.cc - WinIPC: MPI interception for CUDA IPC
//
// (Formerly "mpiwrap". This file name, the built .so and the CMake target keep
// the old spelling for now -- queued Slurm jobs reference them by name.)
//
// Intercepts MPI_Win_create/allocate/shared_query/free to add CUDA IPC support.
// Use with: LD_PRELOAD=./libmpiwrap.so mpirun ...
//
// The code lives in winipc/, one file per part. This file only includes them,
// so every build still compiles just mpiwrap_ipc.cc (one translation unit):
//   winipc/common.h      window metadata, construction timers, helpers
//   winipc/fabric.cc     windows over multi-node NVLink (fabric handles)
//   winipc/probe.cc      the peer delivery probe
//   winipc/gdaki.cc      GDAKI windows: device RMA to other nodes via the NIC
//   winipc/mpi_win.cc    the intercepted MPI functions
//   winipc/extensions.cc MPIX_Win_get_device_handle and other non-MPI hooks
//
// WINIPC_DISABLE_FABRIC=1 forces cross-node windows onto the per-peer
// hybrid-MPI fallback even on fabric-capable (NVL72-class) hardware --
// useful for an apples-to-apples fabric-vs-no-fabric comparison.
// MPIWRAP_DISABLE_FABRIC is still honoured as a deprecated alias, so an
// already-submitted job or a collaborator's script does not silently lose the
// setting and run WITH fabric when it meant to run without.
//
// WINIPC_VERIFY_PEERS=0 skips the peer delivery probe (see
// winipc/probe.cc) and restores the pre-2026-09-10 behaviour, in
// which a peer that opens but never delivers is reported as reachable. Use it
// only to reproduce measurements taken before the probe existed.
//
// WINIPC_GDAKI picks when MPI_Win_allocate(cuda_ipc=1) uses GDAKI, i.e. puts
// the window in NVSHMEM's symmetric heap so device code can reach peers on
// other nodes through the NIC (see winipc/gdaki.cc):
//   unset or 1  when the window spans nodes and fabric handles are not
//               available (the default)
//   force       for every cuda_ipc window, even on one node (for testing;
//               with NVSHMEM_DISABLE_P2P=1 every peer then goes via the NIC)
//   0           never
// Either way it needs an app built with -DMPIW_GDAKI and a window
// communicator congruent with MPI_COMM_WORLD; otherwise it falls back.

#include "winipc/common.h"
#include "winipc/fabric.cc"
#include "winipc/probe.cc"
#include "winipc/gdaki.cc"
#include "winipc/mpi_win.cc"
#include "winipc/extensions.cc"
