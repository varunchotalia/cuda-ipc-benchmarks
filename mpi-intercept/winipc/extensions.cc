// winipc/extensions.cc - non-MPI entry points: the device handle and hooks
//
// Part of WinIPC (libmpiwrap.so). Not compiled on its own: mpiwrap_ipc.cc
// #includes every part, in order, into one translation unit.

#include "common.h"

extern "C" {

// Proposed MPI_Win_get_device_handle (mpiwg-rma PR #13). Copies this window's
// peer table into device memory as an mpiw_dev_win and returns its device
// address as *device_win. Purely local -- no collectives -- so ranks may call
// it at different times.
int MPIX_Win_get_device_handle(MPI_Win win, MPI_Info info, MPI_Win* device_win)
{
    if (!device_win) return MPI_ERR_ARG;

    // Only windows over device memory are in g_wins. That also rejects
    // dynamic windows, which the interposer never intercepts.
    auto it = g_wins.find(win);
    if (it == g_wins.end()) return MPI_ERR_WIN;
    WinMeta* m = it->second;
    if (m->fabric) {
        LOG("MPIX_Win_get_device_handle: fabric windows are not supported yet");
        return MPI_ERR_WIN;
    }

    // info must name the device, and it must be the one the window was
    // created on: the peer mappings in opened[] were made on that device.
    char val[32];
    int flag = 0;
    if (info != MPI_INFO_NULL)
        PMPI_Info_get(info, "device_id", sizeof(val) - 1, val, &flag);
    if (!flag) return MPI_ERR_INFO_NOKEY;
    char* end;
    long dev_id = strtol(val, &end, 10);
    if (end == val || *end != '\0' || dev_id != m->peer_devs[m->rank])
        return MPI_ERR_INFO_VALUE;

    // A second call returns the handle the first one built.
    if (m->dev_handle) {
        *device_win = (MPI_Win)m->dev_handle;
        return MPI_SUCCESS;
    }

    // One allocation: the struct, then its arrays, 8-byte members first so
    // every array stays aligned. Built on the host, then copied over whole.
    const int n = m->size;
    const size_t off_base = sizeof(mpiw_dev_win);
    const size_t off_size = off_base + n * sizeof(char*);
    const size_t off_disp = off_size + n * sizeof(MPI_Aint);
    const size_t off_tran = off_disp + n * sizeof(int);
    const size_t off_pe   = off_tran + n * sizeof(int);
    const size_t total    = off_pe + n * sizeof(int);

    char* host = (char*)calloc(1, total);
    if (!host) return MPI_ERR_NO_MEM;

    // Allocate on the window's device without changing the caller's.
    int prev_dev = 0;
    cudaGetDevice(&prev_dev);
    cudaSetDevice((int)dev_id);
    char* dev = nullptr;
    if (cudaMalloc((void**)&dev, total) != cudaSuccess) {
        cudaGetLastError();
        cudaSetDevice(prev_dev);
        free(host);
        return MPI_ERR_NO_MEM;
    }

    auto* w      = (mpiw_dev_win*)host;
    auto* base   = (char**)(host + off_base);
    auto* size   = (MPI_Aint*)(host + off_size);
    auto* disp   = (int*)(host + off_disp);
    auto* tran   = (int*)(host + off_tran);
    auto* pe     = (int*)(host + off_pe);
    w->my_rank   = m->rank;
    w->comm_size = n;
    w->device_id = (int)dev_id;
    // The array pointers hold DEVICE addresses: the GPU follows them.
    w->peer_base = (char**)(dev + off_base);
    w->peer_size = (MPI_Aint*)(dev + off_size);
    w->disp_unit = (int*)(dev + off_disp);
    w->transport = (int*)(dev + off_tran);
    w->pe        = (int*)(dev + off_pe);
    w->sym_base  = m->gdaki ? (char*)m->self_base : nullptr;
    w->nic_peers = 0;

    for (int r = 0; r < n; r++) {
        pe[r] = m->pes ? m->pes[r] : -1;
        if (m->gdaki) {
            // opened[r] survives only for NVLink peers that passed the probe
            // (and for myself); everyone else is reached through the NIC.
            const bool nvl = m->opened[r] != nullptr;
            base[r] = nvl ? (char*)m->opened[r] : nullptr;
            size[r] = (MPI_Aint)m->peer_sizes[r];
            disp[r] = m->peer_disps[r];
            tran[r] = nvl ? MPIX_TRANSPORT_IPC : MPIX_TRANSPORT_NIC;
            if (!nvl) w->nic_peers++;
            continue;
        }
        // shared_query applies every reachability check the host path uses
        // (probe verdict, peer-access gate) and opens the peer if needed. An
        // unavailable peer comes back as success with size 0.
        void* p = nullptr;
        MPI_Aint sz = 0;
        bool ok = MPI_Win_shared_query(win, r, &sz, nullptr, &p) == MPI_SUCCESS
                  && sz > 0 && p != nullptr;
        base[r] = ok ? (char*)p : nullptr;
        size[r] = ok ? sz : 0;
        disp[r] = m->peer_disps[r];
        tran[r] = ok ? MPIX_TRANSPORT_IPC : MPIX_TRANSPORT_NONE;
    }

    cudaMemcpy(dev, host, total, cudaMemcpyHostToDevice);
    cudaSetDevice(prev_dev);
    free(host);

    m->dev_handle = dev;
    *device_win = (MPI_Win)dev;
    return MPI_SUCCESS;
}

// Not an MPI routine: mpiw_device.cuh, compiled into the app with
// -DMPIW_GDAKI, calls this from a load-time constructor to hand over its
// NVSHMEM callbacks. Before MPI_Init, so it must not call MPI.
void winipc_register_gdaki(const mpiw_gdaki_ops* ops)
{
    if (ops && ops->version == MPIW_GDAKI_OPS_VERSION) g_gdaki_ops = ops;
    else LOG("ignoring GDAKI callbacks of version %d (want %d): rebuild the "
             "app against this mpiw_device.cuh", ops ? ops->version : -1,
             MPIW_GDAKI_OPS_VERSION);
}

// Not an MPI routine: lets mpi-intercept/bench/bench_win_setup.cu read the phase
// times of this rank's most recent window construction (see CONSTRUCTION
// TIMERS). Copies up to n of them, in seconds, and returns how many exist.
int winipc_setup_times(double* t, int n)
{
    const int k = n < WT_NFIELDS ? n : WT_NFIELDS;
    for (int i = 0; i < k; i++) t[i] = g_wt[i];
    return WT_NFIELDS;
}

} // extern "C"
