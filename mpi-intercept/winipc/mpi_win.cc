// winipc/mpi_win.cc - the intercepted MPI functions
//
// Part of WinIPC (libmpiwrap.so). Not compiled on its own: mpiwrap_ipc.cc
// #includes every part, in order, into one translation unit.

#include "common.h"

extern "C" {

int MPI_Win_create(void* base, MPI_Aint size, int disp,
                   MPI_Info info, MPI_Comm comm, MPI_Win* win)
{
    if (!is_device_ptr(base))
        return PMPI_Win_create(base, size, disp, info, comm, win);

    WtScope wt_scope;
    int rank, nprocs;
    PMPI_Comm_rank(comm, &rank);
    PMPI_Comm_size(comm, &nprocs);

    cudaIpcMemHandle_t my_handle;
    cudaError_t herr;
    WT_ADD(WT_EXPORT, herr = cudaIpcGetMemHandle(&my_handle, base));
    if (herr != cudaSuccess) {
        LOG("FATAL: cudaIpcGetMemHandle failed");
        PMPI_Abort(comm, 1);
    }

    const double t_ag0 = PMPI_Wtime();
    auto* handles = (cudaIpcMemHandle_t*)malloc(nprocs * sizeof(cudaIpcMemHandle_t));
    PMPI_Allgather(&my_handle, sizeof(my_handle), MPI_BYTE,
                  handles, sizeof(my_handle), MPI_BYTE, comm);

    // Gather every rank's window size too. MPI_Win_shared_query is specified to
    // report the TARGET's size, so returning our own would be wrong for any
    // window whose ranks allocate different amounts -- the collective is already
    // here, so this costs one extra Allgather at construction and nothing later.
    auto* peer_sizes = (size_t*)malloc(nprocs * sizeof(size_t));
    size_t my_size = (size_t)size;
    PMPI_Allgather(&my_size, sizeof(size_t), MPI_BYTE,
                  peer_sizes, sizeof(size_t), MPI_BYTE, comm);

    // Gather each rank's CUDA device ordinal and disp_unit, in one Allgather.
    // shared_query needs the device to ask cudaDeviceCanAccessPeer before
    // trusting an opened handle -- see the long comment there. The device
    // handle (MPIX_Win_get_device_handle) needs every rank's disp_unit,
    // because a device Put scales target_disp by the TARGET's unit.
    int mine[2] = {-1, disp};
    cudaGetDevice(&mine[0]);
    auto* both = (int*)malloc(2 * nprocs * sizeof(int));
    PMPI_Allgather(mine, 2, MPI_INT, both, 2, MPI_INT, comm);
    auto* peer_devs = (int*)malloc(nprocs * sizeof(int));
    auto* peer_disps = (int*)malloc(nprocs * sizeof(int));
    for (int r = 0; r < nprocs; r++) {
        peer_devs[r] = both[2 * r];
        peer_disps[r] = both[2 * r + 1];
    }
    free(both);
    g_wt[WT_ALLGATHER] += PMPI_Wtime() - t_ag0;

    // spanning communicators get a zero-size key window: the app only uses
    // the handle for shared_query/free, and registering device memory with
    // the MPI library across nodes is exactly what we are bypassing
    const bool spans = ranks_span_nodes(comm);
    int rc;
    WT_ADD(WT_MPIWIN, rc = spans
                 ? PMPI_Win_create(NULL, 0, disp, info, comm, win)
                 : PMPI_Win_create(base, size, disp, info, comm, win));
    if (rc != MPI_SUCCESS) PMPI_Abort(comm, rc);

    auto* m = new WinMeta();
    m->comm = comm;
    m->rank = rank;
    m->size = nprocs;
    m->win_size = size;
    m->disp_unit = disp;
    m->handles = handles;
    m->peer_sizes = peer_sizes;
    m->peer_devs = peer_devs;
    m->peer_disps = peer_disps;
    m->opened = (void**)calloc(nprocs, sizeof(void*));
    m->self_base = base;
    m->self_base_owned = false;
    m->opened[rank] = base;

    g_wins[*win] = m;
    verify_peer_delivery(m);
    return rc;
}

int MPI_Win_allocate(MPI_Aint size, int disp_unit, MPI_Info info,
                     MPI_Comm comm, void* baseptr, MPI_Win* win)
{
    if (!info_has_cuda(info))
        return PMPI_Win_allocate(size, disp_unit, info, comm, baseptr, win);

    WtScope wt_scope;
    const bool spans = ranks_span_nodes(comm);
    if (spans) {
#if CUDA_VERSION >= 12040
        int ok = 0, allok = 0;
        WT_ADD(WT_CHECKS, {
            ok = fabric_supported() ? 1 : 0;
            PMPI_Allreduce(&ok, &allok, 1, MPI_INT, MPI_MIN, comm);
        });
        if (allok)
            return fabric_win_allocate(size, disp_unit, info, comm, baseptr, win);
#endif
    }
    // gdaki_mode() reads the environment, which every rank of a job shares,
    // so all ranks take this branch together (gdaki_usable is collective).
    const int gmode = gdaki_mode();
    if (gmode == GDAKI_FORCE || (spans && gmode == GDAKI_AUTO)) {
        bool use;
        WT_ADD(WT_CHECKS, use = gdaki_usable(comm));
        if (use)
            return gdaki_win_allocate(size, disp_unit, info, comm, baseptr, win);
    }
    if (spans) {
        LOG("window spans nodes without fabric support: same-node peers map "
            "via CUDA IPC; shared_query reports remote peers as unavailable "
            "(size 0) so the app can fall back to MPI for them");
        // fall through: per-peer CUDA IPC. The delivery probe opens every peer
        // at window construction; only with WINIPC_VERIFY_PEERS=0 are peers
        // opened lazily, in shared_query.
    }

    void* d_ptr;
    cudaError_t merr;
    WT_ADD(WT_ALLOC, merr = cudaMalloc(&d_ptr, size));
    if (merr != cudaSuccess) {
        // We report the failure through the MPI return code, so clear it
        // rather than leaving it for the app's next kernel launch to trip over.
        cudaGetLastError();
        LOG("cudaMalloc failed for size %zu", (size_t)size);
        return MPI_ERR_NO_MEM;
    }

    int rc = MPI_Win_create(d_ptr, size, disp_unit, info, comm, win);
    if (rc != MPI_SUCCESS) { cudaFree(d_ptr); return rc; }

    g_wins[*win]->self_base_owned = true;

    *(void**)baseptr = d_ptr;
    return MPI_SUCCESS;
}

// MPI 4.1 §13.2.3: a rank whose segment cannot be accessed directly is reported
// with size 0 and a baseptr as if MPI_Alloc_mem had been called with size 0 --
// a successful call, not an error. Any other return code is an MPI error, which
// a real MPI hands to the window's error handler (abort by default). We return
// NULL; the caller must test the size, not the pointer.
static int report_unavailable(int target_disp,
                              MPI_Aint* size, int* disp, void* baseptr)
{
    if (baseptr) *(void**)baseptr = nullptr;
    if (size)    *size = 0;
    if (disp)    *disp = target_disp;
    return MPI_SUCCESS;
}

int MPI_Win_shared_query(MPI_Win win, int target,
                         MPI_Aint* size, int* disp, void* baseptr)
{
    auto it = g_wins.find(win);
    if (it == g_wins.end())
        return PMPI_Win_shared_query(win, target, size, disp, baseptr);

    WinMeta* m = it->second;

    if (target < 0 || target >= m->size) return MPI_ERR_RANK;

    // MPI reports the TARGET's disp_unit, not the caller's
    const int target_disp = m->peer_disps ? m->peer_disps[target]
                                          : m->disp_unit;

    if (m->fabric) {
        if (baseptr) *(void**)baseptr = m->opened[target];
        if (size)    *size = (MPI_Aint)m->fab_sizes[target];
        if (disp)    *disp = target_disp;
        return MPI_SUCCESS;
    }

    // Probe verdict, when one was taken, outranks every other signal here: it
    // is the only one that observed an actual store arriving.
    if (m->reachable && !m->reachable[target]) {
        LOG("Rank %d: peer %d opened but did not deliver during the window "
            "probe; reporting it unavailable (size 0) so the caller falls "
            "back to MPI", m->rank, target);
        return report_unavailable(target_disp, size, disp, baseptr);
    }

    if (!m->opened[target] && m->gdaki)   // reachable only through the NIC,
        return report_unavailable(target_disp, size, disp, baseptr);  // no pointer

    if (!m->opened[target]) {
        // Peer-access gate. cudaIpcOpenMemHandle is asked for LAZY peer
        // enablement, so on a node whose GPUs form separate peer-accessible
        // islands it can RETURN SUCCESS for a target in the other island. The
        // caller then writes through a pointer that never lands, gets no error,
        // and silently computes on stale ghost data.
        //
        // Observed on h200x8-04 (GPUs 0-3 and 4-7 are NVLink islands, PCIe
        // between them). Job 83189: at 8 ranks the stencil returned L2
        // 0.6600931148 instead of 5.1449605829, deterministically and at full
        // speed, while ranks 3 and 4 -- the pair straddling the boundary --
        // both reported "IPC setup complete" and never took the MPI fallback.
        // np=4 fits inside one island and was correct.
        //
        // Section III-C of the paper states that an unavailable peer is
        // reported so the application can fall back to MPI. That was true only
        // for peers on other nodes, where the open itself fails. Ask the
        // hardware directly instead of inferring reachability from the open.
        //
        // Only meaningful when both ranks are on this node; if they are not,
        // the open fails on its own and the check below never runs.
        if (m->peer_devs) {
            int mydev = -1, can = 0;
            cudaGetDevice(&mydev);
            int peerdev = m->peer_devs[target];
            if (mydev >= 0 && peerdev >= 0 && mydev != peerdev &&
                cudaDeviceCanAccessPeer(&can, mydev, peerdev) == cudaSuccess &&
                !can) {
                cudaGetLastError();
                LOG("Rank %d (dev %d) cannot peer-access rank %d (dev %d); "
                    "reporting it unavailable (size 0) so the caller falls "
                    "back to MPI", m->rank, mydev, target, peerdev);
                return report_unavailable(target_disp, size, disp, baseptr);
            }
        }

        void* ptr;
        cudaError_t cerr = cudaIpcOpenMemHandle(&ptr, m->handles[target],
                                                cudaIpcMemLazyEnablePeerAccess);
        if (cerr != cudaSuccess) {
            // Expected whenever the window spans nodes without fabric support:
            // the remote peer's handle is unopenable here, so it is reported
            // unavailable and the app falls back to MPI for it. Nothing is
            // cached: a later query retries the open. Clear the error -- CUDA
            // keeps it as the thread's last error, and the app's next kernel
            // launch would otherwise report this failure as its own (thrust
            // throws "parallel_for failed: cudaErrorInvalidDevice").
            cudaGetLastError();
            LOG("Failed to open IPC handle for rank %d: %s; reporting it "
                "unavailable (size 0)", target, cudaGetErrorString(cerr));
            return report_unavailable(target_disp, size, disp, baseptr);
        }
        m->opened[target] = ptr;
    }

    if (baseptr) *(void**)baseptr = m->opened[target];
    if (size)    *size = (MPI_Aint)(m->peer_sizes ? m->peer_sizes[target]
                                                  : m->win_size);
    if (disp)    *disp = target_disp;
    return MPI_SUCCESS;
}

int MPI_Win_free(MPI_Win* win)
{
    auto it = g_wins.find(*win);
    if (it != g_wins.end()) {
        WinMeta* m = it->second;
        if (m->fabric) {
            for (int i = 0; i < m->size; i++) {
                if (m->opened[i]) {
                    cuMemUnmap((CUdeviceptr)m->opened[i], m->fab_sizes[i]);
                    cuMemAddressFree((CUdeviceptr)m->opened[i], m->fab_sizes[i]);
                }
                cuMemRelease(m->fab_handles[i]);
            }
            free(m->fab_sizes);
            free(m->fab_handles);
            free(m->peer_disps);
            free(m->opened);
            delete m;
            g_wins.erase(it);
            return PMPI_Win_free(win);
        }
        if (m->gdaki) {
            if (m->dev_handle) cudaFree(m->dev_handle);
            // Same-node mappings belong to NVSHMEM; the release is collective,
            // like MPI_Win_free itself.
            g_gdaki_ops->release(m->self_base);
            free(m->peer_sizes);
            free(m->peer_devs);
            free(m->peer_disps);
            free(m->pes);
            free(m->reachable);
            free(m->opened);
            delete m;
            g_wins.erase(it);
            return PMPI_Win_free(win);
        }
        for (int i = 0; i < m->size; i++) {
            if (i != m->rank && m->opened[i])
                cudaIpcCloseMemHandle(m->opened[i]);
        }
        if (m->dev_handle)
            cudaFree(m->dev_handle);
        free(m->peer_devs);
        free(m->peer_disps);
        free(m->reachable);
        if (m->self_base_owned)
            cudaFree(m->self_base);
        free(m->opened);
        free(m->handles);
        free(m->peer_sizes);
        delete m;
        g_wins.erase(it);
    }
    return PMPI_Win_free(win);
}

// NVSHMEM was initialized over MPI_COMM_WORLD, so it must be finalized while
// MPI is still up.
int MPI_Finalize(void)
{
    if (g_gdaki_inited) {
        g_gdaki_ops->finalize();
        g_gdaki_inited = false;
    }
    return PMPI_Finalize();
}

} // extern "C"
