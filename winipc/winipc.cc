// winipc.cc - WinIPC: MPI interception for CUDA IPC
//
// (Called mpiwrap, as mpiwrap_ipc.cc / libmpiwrap.so, until December 2026.)
//
// Intercepts MPI_Win_create/allocate/shared_query/free to add CUDA IPC support.
// Use with: LD_PRELOAD=./libwinipc.so mpirun ...
//
// This file holds everything the library exposes: the intercepted MPI
// functions, then the non-MPI entry points (MPIX_Win_get_device_handle and
// the hooks). The machinery they call lives in internal/ and is #included
// below, so every build still compiles just this file (one translation unit):
//   internal/common.h      window metadata, construction timers, helpers
//   internal/fabric.cc     windows over multi-node NVLink (fabric handles)
//   internal/probe.cc      the peer delivery probe
//   internal/gdaki.cc      GDAKI windows: device RMA to other nodes via the NIC
//
// WINIPC_DISABLE_FABRIC=1 forces cross-node windows onto the per-peer
// hybrid-MPI fallback even on fabric-capable (NVL72-class) hardware --
// useful for an apples-to-apples fabric-vs-no-fabric comparison.
// MPIWRAP_DISABLE_FABRIC is still honoured as a deprecated alias, so an
// already-submitted job or a collaborator's script does not silently lose the
// setting and run WITH fabric when it meant to run without.
//
// WINIPC_VERIFY_PEERS=0 skips the peer delivery probe (see
// internal/probe.cc) and restores the pre-2026-09-10 behaviour, in
// which a peer that opens but never delivers is reported as reachable. Use it
// only to reproduce measurements taken before the probe existed.
//
// WINIPC_GDAKI picks when MPI_Win_allocate(cuda_ipc=1) uses GDAKI, i.e. puts
// the window in NVSHMEM's symmetric heap so device code can reach peers on
// other nodes through the NIC (see internal/gdaki.cc):
//   unset or 1  when the window spans nodes and fabric handles are not
//               available (the default)
//   force       for every cuda_ipc window, even on one node (for testing;
//               with NVSHMEM_DISABLE_P2P=1 every peer then goes via the NIC)
//   0           never
// Either way it needs an app built with -DMPIW_GDAKI and a window
// communicator congruent with MPI_COMM_WORLD; otherwise it falls back.

#include "internal/common.h"
#include "internal/fabric.cc"
#include "internal/probe.cc"
#include "internal/gdaki.cc"

extern "C" {

// ============================================================================
// INTERCEPTED MPI FUNCTIONS
// ============================================================================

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

// ============================================================================
// EXTENSIONS: not MPI functions
// ============================================================================

// MPIX_Win_get_device_handle, an extension. Copies this window's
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
    w->ipc_peers = 0;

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
            else if (r != m->rank) w->ipc_peers++;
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
        if (ok && r != m->rank) w->ipc_peers++;
    }

    cudaMemcpy(dev, host, total, cudaMemcpyHostToDevice);
    cudaSetDevice(prev_dev);
    free(host);

    m->dev_handle = dev;
    *device_win = (MPI_Win)dev;
    return MPI_SUCCESS;
}

// Not an MPI routine: winipc_device.cuh, compiled into the app with
// -DMPIW_GDAKI, calls this from a load-time constructor to hand over its
// NVSHMEM callbacks. Before MPI_Init, so it must not call MPI.
void winipc_register_gdaki(const mpiw_gdaki_ops* ops)
{
    if (ops && ops->version == MPIW_GDAKI_OPS_VERSION) g_gdaki_ops = ops;
    else LOG("ignoring GDAKI callbacks of version %d (want %d): rebuild the "
             "app against this winipc_device.cuh", ops ? ops->version : -1,
             MPIW_GDAKI_OPS_VERSION);
}

// Not an MPI routine: lets winipc/bench/bench_win_setup.cu read the phase
// times of this rank's most recent window construction (see CONSTRUCTION
// TIMERS). Copies up to n of them, in seconds, and returns how many exist.
int winipc_setup_times(double* t, int n)
{
    const int k = n < WT_NFIELDS ? n : WT_NFIELDS;
    for (int i = 0; i < k; i++) t[i] = g_wt[i];
    return WT_NFIELDS;
}

} // extern "C"
