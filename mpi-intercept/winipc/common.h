// winipc/common.h - what every part of WinIPC shares: the per-window
// metadata, the construction timers, small helpers, the GDAKI state the MPI
// entry points read, and forward declarations of each part's entry points.
//
// Part of WinIPC (libmpiwrap.so). Not compiled on its own: mpiwrap_ipc.cc
// #includes every part, in order, into one translation unit.
#pragma once

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mpi.h>
#include <cuda_runtime_api.h>
#include <cuda.h>
#include "../include/winipc_dev_win.h"

#define LOG(fmt, ...) fprintf(stderr, "[winipc] " fmt "\n", ##__VA_ARGS__)

// ============================================================================
// WINDOW METADATA
// ============================================================================

struct WinMeta {
    MPI_Comm comm;
    int rank, size;
    size_t win_size;                        // MY size (peer_sizes has the rest)
    int disp_unit = 1;                      // as passed at window construction
    cudaIpcMemHandle_t* handles = nullptr;  // IPC handle from each rank
    size_t* peer_sizes = nullptr;           // size of EACH rank, gathered at create
    int* peer_devs = nullptr;               // CUDA device ordinal of EACH rank
    int* peer_disps = nullptr;              // disp_unit of EACH rank
    void* dev_handle = nullptr;             // device mpiw_dev_win, if one was made
    void** opened = nullptr;                // cached opened pointers
    int* reachable = nullptr;               // probe verdict, NULL if not probed
    void* self_base = nullptr;              // my own base pointer
    bool self_base_owned = false;           // true if we cudaMalloc'd it
    // fabric mode: multi-node NVLink (GB200/GH200 NVL-class systems)
    bool fabric = false;
    unsigned long long* fab_sizes = nullptr;              // padded bytes per rank
    CUmemGenericAllocationHandle* fab_handles = nullptr;  // own + imported
    // GDAKI mode: the window lives in the NVSHMEM symmetric heap
    bool gdaki = false;
    int* pes = nullptr;                     // NVSHMEM PE of EACH rank
};

static std::map<MPI_Win, WinMeta*> g_wins;

// ============================================================================
// CONSTRUCTION TIMERS
// ============================================================================
// Wall time, in seconds, of each phase of the most recent window construction
// on this rank. Read by mpi-intercept/bench/bench_win_setup.cu through
// winipc_setup_times() (looked up with dlsym, so the benchmark also runs
// without the interposer). Costs a few PMPI_Wtime calls per construction.
// Keep this list in step with the copy in bench_win_setup.cu.
enum {
    WT_TOTAL,      // the whole MPI_Win_allocate / MPI_Win_create call
    WT_CHECKS,     // ranks_span_nodes (a Comm_split_type), plus the fabric-
                   //   support Allreduce when the window spans nodes
    WT_ALLOC,      // cudaMalloc, or cuMemCreate on the fabric path
    WT_EXPORT,     // cudaIpcGetMemHandle / cuMemExportToShareableHandle
    WT_ALLGATHER,  // every Allgather of handles, sizes, devices, disp_units
    WT_MPIWIN,     // PMPI_Win_create of the real MPI window
    WT_OPEN,       // peer opens done during construction: the delivery
                   //   probe's cudaIpcOpenMemHandle calls, or fabric
                   //   import + map
    WT_VERIFY,     // delivery probe, excluding its opens
    WT_NFIELDS
};
static double g_wt[WT_NFIELDS];
static double g_wt_t0 = 0.0;
static int g_wt_depth = 0;   // MPI_Win_allocate calls MPI_Win_create

// Covers one construction call; nested calls do not reset the timers.
struct WtScope {
    WtScope() {
        if (g_wt_depth++ == 0) {
            for (double& t : g_wt) t = 0.0;
            g_wt_t0 = PMPI_Wtime();
        }
    }
    ~WtScope() {
        if (--g_wt_depth == 0) g_wt[WT_TOTAL] = PMPI_Wtime() - g_wt_t0;
    }
};
#define WT_ADD(field, stmt) \
    do { double _wt0 = PMPI_Wtime(); stmt; \
         g_wt[field] += PMPI_Wtime() - _wt0; } while (0)

// ============================================================================
// HELPERS
// ============================================================================

static bool is_device_ptr(const void* p) {
    if (!p) return false;
    cudaPointerAttributes attr;
    if (cudaPointerGetAttributes(&attr, p) != cudaSuccess) return false;
    return attr.type == cudaMemoryTypeDevice;
}

// All MPI work performed BY the interposer goes through PMPI_*, not MPI_*.
// Calling MPI_* here would re-enter the profiling layer: our own calls would be
// intercepted again by this library, and by any other PMPI tool layered with it
// (Score-P and friends), which both distorts what such a tool reports and makes
// the composition order significant. An interposer should be invisible to the
// profiling interface it is built on.
static bool info_has_cuda(MPI_Info info) {
    if (info == MPI_INFO_NULL) return false;
    char val[8]; int flag;
    PMPI_Info_get(info, "cuda_ipc", 7, val, &flag);
    return flag && val[0] == '1';
}

static bool ranks_span_nodes(MPI_Comm comm) {
    const double t0 = PMPI_Wtime();
    MPI_Comm node;
    PMPI_Comm_split_type(comm, MPI_COMM_TYPE_SHARED, 0, MPI_INFO_NULL, &node);
    int nsize, csize;
    PMPI_Comm_size(node, &nsize);
    PMPI_Comm_size(comm, &csize);
    PMPI_Comm_free(&node);
    g_wt[WT_CHECKS] += PMPI_Wtime() - t0;
    return nsize != csize;
}

// ============================================================================
// GDAKI STATE (owned by gdaki.cc; MPI_Finalize in mpiwrap_ipc.cc reads it too)
// ============================================================================

static const mpiw_gdaki_ops* g_gdaki_ops = nullptr;
static bool g_gdaki_inited = false;

enum { GDAKI_OFF, GDAKI_AUTO, GDAKI_FORCE };

// ============================================================================
// ENTRY POINTS OF EACH PART
// ============================================================================

// fabric.cc: multi-node NVLink windows (GB200/GH200 NVL-class systems)
#if CUDA_VERSION >= 12040
static bool fabric_supported();
static int fabric_win_allocate(MPI_Aint size, int disp_unit, MPI_Info info,
                               MPI_Comm comm, void* baseptr, MPI_Win* win);
#endif

// probe.cc: does a store to each peer actually arrive?
static void verify_peer_delivery(WinMeta* m);

// gdaki.cc: windows in NVSHMEM's symmetric heap, peers reached via the NIC
static int gdaki_mode();
static bool gdaki_usable(MPI_Comm comm);
static int gdaki_win_allocate(MPI_Aint size, int disp_unit, MPI_Info info,
                              MPI_Comm comm, void* baseptr, MPI_Win* win);
