// winipc_dev_win.h - device-side window metadata shared by host and device code
//
// Plain C++ on purpose: the interposer (winipc.cc) is compiled by mpicxx,
// never nvcc, so this header cannot contain __device__ code. The device
// functions live in winipc_device.cuh, which includes this file.
#pragma once
#include <mpi.h>

// How a device thread reaches each target rank.
enum {
  MPIX_TRANSPORT_NONE = 0,   // unreachable from this GPU: operations fail
  MPIX_TRANSPORT_IPC  = 1,   // peer_base[r] is a mapped pointer: plain loads/stores
  MPIX_TRANSPORT_NIC  = 2,   // GDAKI: the GPU thread posts the transfer to the
                             //   NIC itself (NVSHMEM IBGDA); target address is
                             //   sym_base + offset on PE pe[r]
};

// Which threads take part in one call. Every thread of the scope must make
// the same call with the same arguments (like nvshmemx_*_warp / *_block).
enum {
  MPIX_SCOPE_THREAD = 0,
  MPIX_SCOPE_WARP   = 1,
  MPIX_SCOPE_BLOCK  = 2,
};

// Filled by MPIX_Win_get_device_handle and copied to device memory as ONE
// allocation: this struct, then its arrays. MPI_Win_free releases it.
struct mpiw_dev_win {
  int        my_rank;
  int        comm_size;
  int        device_id;
  char     **peer_base;   // [comm_size] IPC-mapped bases, in MY address space
  MPI_Aint  *peer_size;   // [comm_size] for bounds checks
  int       *disp_unit;   // [comm_size]
  int       *transport;   // [comm_size] MPIX_TRANSPORT_*
  int        ipc_peers;   // how many OTHER ranks are MPIX_TRANSPORT_IPC; with
                          //   none, a flush needs no system-wide fence
  // GDAKI windows only (see mpiw_gdaki_ops below); zero/NULL otherwise.
  int        nic_peers;   // how many entries of transport[] are NIC
  char      *sym_base;    // my own base in the NVSHMEM symmetric heap: the
                          //   same offset names the same byte on every PE
  int       *pe;          // [comm_size] NVSHMEM PE of each window rank
};

// GDAKI (inter-node device RMA) runs on NVSHMEM's IBGDA transport. NVSHMEM's
// init and its device state must live in the APPLICATION binary (they come
// from libnvshmem_device.a, which only an nvcc -rdc link can pull in), so the
// interposer cannot call NVSHMEM itself. Instead winipc_device.cuh, compiled
// into the app with -DMPIW_GDAKI, hands the interposer these callbacks at
// load time through winipc_register_gdaki(). Without them, windows that span
// nodes behave as before (remote peers unavailable).
#define MPIW_GDAKI_OPS_VERSION 1
struct mpiw_gdaki_ops {
  int    version;                            // MPIW_GDAKI_OPS_VERSION
  int    (*init)(MPI_Comm world);            // collective over world
  void  *(*alloc)(size_t bytes);             // collective, same bytes everywhere
  void   (*release)(void *ptr);              // collective
  void  *(*ptr)(const void *sym, int pe);    // NVLink-mapped address or NULL
  int    (*my_pe)(void);
  void   (*finalize)(void);                  // collective
};

#ifdef __cplusplus
extern "C" {
#endif
// MPIX_Win_get_device_handle, an extension.
// info must carry "device_id", the CUDA device the window was created on.
// *device_win is a DEVICE pointer to an mpiw_dev_win, typed as MPI_Win: pass
// it only to device functions. Host calls (lock_all, unlock_all, free) still
// take the original win.
int MPIX_Win_get_device_handle(MPI_Win win, MPI_Info info, MPI_Win *device_win);
// Not MPI: called by winipc_device.cuh's load-time constructor (MPIW_GDAKI).
void winipc_register_gdaki(const struct mpiw_gdaki_ops *ops);
#ifdef __cplusplus
}
#endif
