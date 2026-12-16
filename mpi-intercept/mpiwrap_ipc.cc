// mpiwrap_ipc.cc - WinIPC: MPI interception for CUDA IPC
//
// (Formerly "mpiwrap". This file name, the built .so and the CMake target keep
// the old spelling for now -- queued Slurm jobs reference them by name.)
//
// Intercepts MPI_Win_create/allocate/shared_query/free to add CUDA IPC support.
// Use with: LD_PRELOAD=./libmpiwrap.so mpirun ...
//
// WINIPC_DISABLE_FABRIC=1 forces cross-node windows onto the per-peer
// hybrid-MPI fallback even on fabric-capable (NVL72-class) hardware --
// useful for an apples-to-apples fabric-vs-no-fabric comparison.
// MPIWRAP_DISABLE_FABRIC is still honoured as a deprecated alias, so an
// already-submitted job or a collaborator's script does not silently lose the
// setting and run WITH fabric when it meant to run without.
//
// WINIPC_VERIFY_PEERS=0 skips the peer delivery probe (see
// verify_peer_delivery below) and restores the pre-2026-09-10 behaviour, in
// which a peer that opens but never delivers is reported as reachable. Use it
// only to reproduce measurements taken before the probe existed.
//
// WINIPC_GDAKI picks when MPI_Win_allocate(cuda_ipc=1) uses GDAKI, i.e. puts
// the window in NVSHMEM's symmetric heap so device code can reach peers on
// other nodes through the NIC (see GDAKI WINDOWS below):
//   unset or 1  when the window spans nodes and fabric handles are not
//               available (the default)
//   force       for every cuda_ipc window, even on one node (for testing;
//               with NVSHMEM_DISABLE_P2P=1 every peer then goes via the NIC)
//   0           never
// Either way it needs an app built with -DMPIW_GDAKI and a window
// communicator congruent with MPI_COMM_WORLD; otherwise it falls back.

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mpi.h>
#include <cuda_runtime_api.h>
#include <cuda.h>
#include "mpiw_dev_win.h"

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
// on this rank. Read by mpi-intercept/bench_win_setup.cu through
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

#if CUDA_VERSION >= 12040
// Fabric handles (CU_MEM_HANDLE_TYPE_FABRIC + IMEX) let peers on OTHER nodes
// of a multi-node NVLink domain map this allocation. Requires VMM-allocated
// memory, so this path only exists for MPI_Win_allocate, where we own the
// allocation -- not MPI_Win_create over an app cudaMalloc pointer.
static bool fabric_supported() {
    // Lets a benchmark force the per-peer hybrid-MPI path even on hardware
    // that supports fabric handles, e.g. to compare against the fabric path.
    // MPIWRAP_DISABLE_FABRIC is the pre-rebrand name, still honoured: dropping
    // it would turn a stale script into a silent fabric-ON run.
    const char* disable = getenv("WINIPC_DISABLE_FABRIC");
    if (!disable) disable = getenv("MPIWRAP_DISABLE_FABRIC");
    if (disable && disable[0] == '1') return false;
    if (cuInit(0) != CUDA_SUCCESS) return false;
    int curdev = 0;
    if (cudaGetDevice(&curdev) != cudaSuccess) return false;
    CUdevice dev;
    if (cuDeviceGet(&dev, curdev) != CUDA_SUCCESS) return false;
    int v = 0;
    if (cuDeviceGetAttribute(&v, CU_DEVICE_ATTRIBUTE_HANDLE_TYPE_FABRIC_SUPPORTED,
                             dev) != CUDA_SUCCESS) return false;
    return v != 0;
}

static int fabric_win_allocate(MPI_Aint size, int disp_unit, MPI_Info info,
                               MPI_Comm comm, void* baseptr, MPI_Win* win)
{
    int rank, nprocs;
    PMPI_Comm_rank(comm, &rank);
    PMPI_Comm_size(comm, &nprocs);
    int curdev = 0;
    cudaGetDevice(&curdev);

    CUmemAllocationProp prop;
    memset(&prop, 0, sizeof(prop));
    prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    prop.location.id = curdev;
    prop.requestedHandleTypes = CU_MEM_HANDLE_TYPE_FABRIC;
    size_t gran = 0;
    cuMemGetAllocationGranularity(&gran, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM);
    unsigned long long padded = ((size + gran - 1) / gran) * gran;
    if (padded == 0) padded = gran;

    CUmemGenericAllocationHandle mine;
    CUresult cres;
    WT_ADD(WT_ALLOC, cres = cuMemCreate(&mine, padded, &prop, 0));
    if (cres != CUDA_SUCCESS) {
        LOG("FATAL: cuMemCreate(FABRIC, %llu bytes) failed -- is the IMEX "
            "daemon running?", padded);
        PMPI_Abort(comm, 1);
    }
    CUmemFabricHandle myfh;
    memset(&myfh, 0, sizeof(myfh));
    WT_ADD(WT_EXPORT, cres = cuMemExportToShareableHandle(
                          &myfh, mine, CU_MEM_HANDLE_TYPE_FABRIC, 0));
    if (cres != CUDA_SUCCESS) {
        LOG("FATAL: cuMemExportToShareableHandle(FABRIC) failed");
        PMPI_Abort(comm, 1);
    }

    auto* allfh = (CUmemFabricHandle*)malloc(nprocs * sizeof(CUmemFabricHandle));
    auto* sizes = (unsigned long long*)malloc(nprocs * sizeof(unsigned long long));
    // shared_query reports the TARGET's disp_unit, which may differ per rank
    auto* disps = (int*)malloc(nprocs * sizeof(int));
    WT_ADD(WT_ALLGATHER, {
        PMPI_Allgather(&myfh, sizeof(myfh), MPI_BYTE,
                      allfh, sizeof(myfh), MPI_BYTE, comm);
        PMPI_Allgather(&padded, 1, MPI_UNSIGNED_LONG_LONG,
                      sizes, 1, MPI_UNSIGNED_LONG_LONG, comm);
        PMPI_Allgather(&disp_unit, 1, MPI_INT, disps, 1, MPI_INT, comm);
    });

    auto* handles = (CUmemGenericAllocationHandle*)
        malloc(nprocs * sizeof(CUmemGenericAllocationHandle));
    void** opened = (void**)calloc(nprocs, sizeof(void*));
    CUmemAccessDesc acc;
    memset(&acc, 0, sizeof(acc));
    acc.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    acc.location.id = curdev;
    acc.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    const double t_open0 = PMPI_Wtime();
    for (int r = 0; r < nprocs; r++) {
        if (r == rank) {
            handles[r] = mine;
        }
        else if (cuMemImportFromShareableHandle(&handles[r], &allfh[r],
                                                CU_MEM_HANDLE_TYPE_FABRIC)
                 != CUDA_SUCCESS) {
            LOG("FATAL: fabric import from rank %d failed", r);
            PMPI_Abort(comm, 1);
        }
        CUdeviceptr va = 0;
        if (cuMemAddressReserve(&va, sizes[r], gran, 0, 0) != CUDA_SUCCESS ||
            cuMemMap(va, sizes[r], 0, handles[r], 0) != CUDA_SUCCESS ||
            cuMemSetAccess(va, sizes[r], &acc, 1) != CUDA_SUCCESS) {
            LOG("FATAL: fabric map for rank %d failed", r);
            PMPI_Abort(comm, 1);
        }
        opened[r] = (void*)va;
    }
    g_wt[WT_OPEN] += PMPI_Wtime() - t_open0;
    free(allfh);

    // zero-size window: purely the app-visible key for shared_query/free
    int rc;
    WT_ADD(WT_MPIWIN, rc = PMPI_Win_create(NULL, 0, disp_unit, info, comm, win));
    if (rc != MPI_SUCCESS) PMPI_Abort(comm, rc);

    auto* m = new WinMeta();
    m->comm = comm;
    m->rank = rank;
    m->size = nprocs;
    m->win_size = padded;
    m->disp_unit = disp_unit;
    m->handles = nullptr;
    m->peer_sizes = nullptr;   // fabric path reports sizes from fab_sizes
    m->peer_disps = disps;
    m->opened = opened;
    m->self_base = opened[rank];
    m->self_base_owned = false;
    m->fabric = true;
    m->fab_sizes = sizes;
    m->fab_handles = handles;
    g_wins[*win] = m;

    *(void**)baseptr = opened[rank];
    LOG("fabric window: %d ranks, %llu bytes/rank (multi-node NVLink)",
        nprocs, padded);
    return MPI_SUCCESS;
}
#endif /* CUDA_VERSION >= 12040 */

// ============================================================================
// PEER DELIVERY PROBE
// ============================================================================

// Both cudaDeviceCanAccessPeer and a successful cudaIpcOpenMemHandle report
// REACHABILITY, and on a node whose GPUs form bridged NVLink islands the two
// can agree that a peer is fine while its writes never arrive. On h200x8-04
// (GPUs 0-3 and 4-7 are NVLink islands, PCIe between them)
// cudaDeviceCanAccessPeer(3,4) returns TRUE and the open succeeds, yet job
// 90162 -- built at 95a4607, i.e. WITH the canAccessPeer gate in
// MPI_Win_shared_query -- returned stencil L2 0.6600931148 instead of
// 5.1449605829 at np=8, with no rank reporting a failure and no rank taking
// its MPI fallback. np=4, inside a single island, was correct.
//
// Only an actual write, checked by the rank that owns the memory, separates
// "the mapping opened" from "the store landed". Each rank writes a sentinel
// into slot[myrank] of every peer; the Alltoall then turns "whose writes
// reached me" into "which of my writes reached their target", which is the
// direction MPI_Win_shared_query has to gate on. A peer that does not deliver
// is reported unavailable (size 0), which is what makes the documented MPI
// fallback actually happen on this topology.
//
// The verdict is made SYMMETRIC: a pair counts as reachable only if writes
// landed in both directions. Applications pick IPC or MPI for a neighbour
// from their own query and use that one answer for both sending and
// receiving, so if rank a could reach b but not the reverse, a would write
// through the pointer while b posted an MPI receive that never matches (a
// hang), or b would read a buffer a never wrote (a wrong answer). With both
// directions required, a's verdict for b and b's verdict for a are computed
// from the same two bits and always agree.
//
// Costs one extra pass of opens, two barriers and one Alltoall per window.
// Because it opens every peer eagerly it also moves the per-peer
// cudaIpcOpenMemHandle cost out of MPI_Win_shared_query and into window
// construction -- set WINIPC_VERIFY_PEERS=0 to reproduce setup-cost numbers
// measured before this existed.
static const unsigned long long PROBE_MAGIC = 0x57494E4950430000ULL; // "WINIPC"

static void verify_peer_delivery_impl(WinMeta* m)
{
    const char* off = getenv("WINIPC_VERIFY_PEERS");
    if (off && off[0] == '0') return;
    if (m->size < 2 || !m->opened) return;

    const size_t slot_bytes = (size_t)m->size * sizeof(unsigned long long);

    unsigned long long* saved = (unsigned long long*)malloc(slot_bytes);
    unsigned long long* got   = (unsigned long long*)malloc(slot_bytes);
    int* seen   = (int*)calloc(m->size, sizeof(int));
    int* landed = (int*)calloc(m->size, sizeof(int));
    // Device-side source for the sentinel: the applications reach a peer with
    // a device-to-device copy, so the probe has to use one too. A host-to-
    // device write can take a different route and would not prove the path the
    // app is about to use.
    unsigned long long* d_sentinel = nullptr;
    if (cudaMalloc((void**)&d_sentinel, sizeof(unsigned long long))
        != cudaSuccess) {
        cudaGetLastError();
        d_sentinel = nullptr;
    }

    // EVERY reason to skip has to be unanimous: a rank that bails out here
    // after the others have entered the barriers below would hang the job.
    int ok = (m->win_size >= slot_bytes && saved && got && seen && landed
              && d_sentinel) ? 1 : 0;
    int all_ok = 0;
    PMPI_Allreduce(&ok, &all_ok, 1, MPI_INT, MPI_MIN, m->comm);
    if (!all_ok) {
        if (m->rank == 0)
            LOG("peer delivery probe skipped (window < %zu bytes, or setup "
                "allocation failed) -- a peer that opens but never delivers "
                "will NOT be detected on this window", slot_bytes);
        free(saved); free(got); free(seen); free(landed);
        if (d_sentinel) cudaFree(d_sentinel);
        return;
    }

    // MPI_Win_create is handed the application's own buffer, which may already
    // hold live data, so the probe region is saved and put back afterwards.
    cudaMemcpy(saved, m->self_base, slot_bytes, cudaMemcpyDeviceToHost);
    cudaMemset(m->self_base, 0, slot_bytes);
    cudaDeviceSynchronize();
    PMPI_Barrier(m->comm);

    const unsigned long long sentinel = PROBE_MAGIC + (unsigned long long)m->rank;
    cudaMemcpy(d_sentinel, &sentinel, sizeof(sentinel), cudaMemcpyHostToDevice);
    for (int p = 0; p < m->size; p++) {
        if (p == m->rank) continue;
        if (!m->opened[p]) {
            if (!m->handles) continue;   // GDAKI: no NVLink mapping to try
            void* ptr = nullptr;
            cudaError_t oerr;
            WT_ADD(WT_OPEN, oerr = cudaIpcOpenMemHandle(
                                &ptr, m->handles[p],
                                cudaIpcMemLazyEnablePeerAccess));
            if (oerr != cudaSuccess) {
                cudaGetLastError();   // cannot even open: stays unreachable
                continue;
            }
            m->opened[p] = ptr;
        }
        unsigned long long* slot = (unsigned long long*)m->opened[p] + m->rank;
        if (cudaMemcpy(slot, d_sentinel, sizeof(sentinel),
                       cudaMemcpyDeviceToDevice) != cudaSuccess)
            cudaGetLastError();
    }
    cudaDeviceSynchronize();
    PMPI_Barrier(m->comm);

    cudaMemcpy(got, m->self_base, slot_bytes, cudaMemcpyDeviceToHost);
    for (int p = 0; p < m->size; p++)
        seen[p] = (p == m->rank) ||
                  (got[p] == PROBE_MAGIC + (unsigned long long)p);

    // seen[p]   = "p's write reached me"
    // landed[p] = "my write reached p"   (the transpose, which is what the
    // caller of shared_query is about to rely on)
    PMPI_Alltoall(seen, 1, MPI_INT, landed, 1, MPI_INT, m->comm);

    cudaMemcpy(m->self_base, saved, slot_bytes, cudaMemcpyHostToDevice);
    cudaDeviceSynchronize();

    // Symmetric verdict (see the comment above this function): p is reachable
    // only if my write reached p AND p's write reached me. Rank p computes
    // its verdict for me from the same two bits, so the two always agree.
    // On a GDAKI window only peers that HAD an NVLink mapping were tested;
    // the rest go through the NIC anyway and are not failures.
    int bad = 0, oneway = 0, mapped_bad = 0;
    for (int p = 0; p < m->size; p++) {
        if (p == m->rank) continue;
        if (landed[p] != seen[p]) oneway++;
        landed[p] = landed[p] && seen[p];
        if (landed[p]) continue;
        bad++;
        if (m->opened[p]) {   // opened, but not delivering both ways: drop it
            mapped_bad++;
            if (m->handles)   // so nobody writes through it
                cudaIpcCloseMemHandle(m->opened[p]);
            m->opened[p] = nullptr;
        }
    }
    m->reachable = landed;
    if (m->gdaki) {
        if (mapped_bad)
            LOG("rank %d: %d same-node peers mapped over NVLink did not "
                "deliver in both directions; using the NIC for them instead",
                m->rank, mapped_bad);
    } else if (bad)
        LOG("rank %d: %d of %d peers did not deliver in both directions (%d "
            "of them in one direction only); reporting them unavailable "
            "(size 0) so the caller falls back to MPI",
            m->rank, bad, m->size - 1, oneway);

    free(saved); free(got); free(seen);
    cudaFree(d_sentinel);
}

// Times the probe for winipc_setup_times: WT_VERIFY gets everything except
// the opens, which the impl adds to WT_OPEN itself.
static void verify_peer_delivery(WinMeta* m)
{
    const double t0 = PMPI_Wtime();
    const double open0 = g_wt[WT_OPEN];
    verify_peer_delivery_impl(m);
    g_wt[WT_VERIFY] += (PMPI_Wtime() - t0) - (g_wt[WT_OPEN] - open0);
}

// ============================================================================
// GDAKI WINDOWS
// ============================================================================
// GPU-initiated RMA to peers on OTHER nodes. Built on NVSHMEM's IBGDA
// transport: a GPU thread writes the NIC's work request and rings its doorbell
// itself, with no CPU proxy. That needs the target memory registered with the
// NIC on every rank and a remote key per peer, which NVSHMEM's symmetric heap
// provides, so a GDAKI window is allocated from that heap:
//
//  - MPI_Win_allocate only. MPI_Win_create gets the app's own buffer, which
//    is not in the heap.
//  - The communicator must be congruent with MPI_COMM_WORLD, because
//    NVSHMEM's allocation is collective over all PEs.
//  - Every rank allocates the LARGEST requested size (the heap is symmetric);
//    bounds checks still use each rank's own size.
//  - Same-node peers that NVSHMEM maps over NVLink (nvshmem_ptr != NULL) and
//    that pass the delivery probe keep plain loads/stores; every other peer
//    goes through the NIC.
//
// NVSHMEM itself is called only through g_gdaki_ops, which the app registers
// (see mpiw_gdaki_ops in mpiw_dev_win.h for why).

static const mpiw_gdaki_ops* g_gdaki_ops = nullptr;
static bool g_gdaki_inited = false;

enum { GDAKI_OFF, GDAKI_AUTO, GDAKI_FORCE };
static int gdaki_mode() {
    const char* v = getenv("WINIPC_GDAKI");
    if (!v || !*v) return GDAKI_AUTO;
    if (!strcmp(v, "force")) return GDAKI_FORCE;
    return v[0] == '0' ? GDAKI_OFF : GDAKI_AUTO;
}

// Collective over comm; every rank gets the same answer.
static bool gdaki_usable(MPI_Comm comm) {
    int cmp = MPI_UNEQUAL;
    PMPI_Comm_compare(comm, MPI_COMM_WORLD, &cmp);
    const int have_ops = g_gdaki_ops != nullptr;
    const int congruent = cmp == MPI_IDENT || cmp == MPI_CONGRUENT;
    int mine[2] = {have_ops, congruent}, all[2] = {0, 0};
    PMPI_Allreduce(mine, all, 2, MPI_INT, MPI_MIN, comm);
    if (all[0] && all[1]) return true;
    int rank = 0;
    PMPI_Comm_rank(comm, &rank);
    if (rank == 0)
        LOG("GDAKI not used for this window: %s",
            !all[0] ? "the application was not built with -DMPIW_GDAKI (on "
                      "at least one rank)"
                    : "its communicator is not congruent with MPI_COMM_WORLD");
    return false;
}

static int gdaki_win_allocate(MPI_Aint size, int disp_unit, MPI_Info info,
                              MPI_Comm comm, void* baseptr, MPI_Win* win)
{
    int rank, nprocs;
    PMPI_Comm_rank(comm, &rank);
    PMPI_Comm_size(comm, &nprocs);

    // NVSHMEM init (once per process) is counted as allocation time.
    if (!g_gdaki_inited) {
        int rc;
        WT_ADD(WT_ALLOC, rc = g_gdaki_ops->init(MPI_COMM_WORLD));
        if (rc != 0) {
            LOG("FATAL: NVSHMEM init failed (%d)", rc);
            PMPI_Abort(comm, 1);
        }
        g_gdaki_inited = true;
    }

    // Sizes, devices, disp_units and PEs of every rank, in one Allgather.
    struct Info { unsigned long long size; int dev, disp, pe, pad; };
    Info me = {(unsigned long long)size, -1, disp_unit, g_gdaki_ops->my_pe(), 0};
    cudaGetDevice(&me.dev);
    auto* all = (Info*)malloc(nprocs * sizeof(Info));
    WT_ADD(WT_ALLGATHER, PMPI_Allgather(&me, sizeof(Info), MPI_BYTE, all,
                                        sizeof(Info), MPI_BYTE, comm));
    auto* peer_sizes = (size_t*)malloc(nprocs * sizeof(size_t));
    auto* peer_devs  = (int*)malloc(nprocs * sizeof(int));
    auto* peer_disps = (int*)malloc(nprocs * sizeof(int));
    auto* pes        = (int*)malloc(nprocs * sizeof(int));
    unsigned long long biggest = 8;   // nvshmem_malloc(0) returns NULL
    for (int r = 0; r < nprocs; r++) {
        peer_sizes[r] = (size_t)all[r].size;
        peer_devs[r]  = all[r].dev;
        peer_disps[r] = all[r].disp;
        pes[r]        = all[r].pe;
        if (all[r].size > biggest) biggest = all[r].size;
    }
    free(all);

    void* base;
    WT_ADD(WT_ALLOC, base = g_gdaki_ops->alloc((size_t)biggest));
    if (!base) {   // NVSHMEM's heap is NVSHMEM_SYMMETRIC_SIZE (default 1 GiB)
        LOG("FATAL: nvshmem_malloc(%llu) failed -- raise "
            "NVSHMEM_SYMMETRIC_SIZE?", biggest);
        PMPI_Abort(comm, 1);
    }

    // Same-node peers NVSHMEM has mapped over NVLink; NULL means "use the NIC".
    void** opened = (void**)calloc(nprocs, sizeof(void*));
    int mapped = 0;
    WT_ADD(WT_OPEN, {
        for (int r = 0; r < nprocs; r++) {
            opened[r] = r == rank ? base : g_gdaki_ops->ptr(base, pes[r]);
            if (r != rank && opened[r]) mapped++;
        }
    });

    // zero-size window: the app-visible key for shared_query/free/lock_all
    int rc;
    WT_ADD(WT_MPIWIN, rc = PMPI_Win_create(NULL, 0, disp_unit, info, comm, win));
    if (rc != MPI_SUCCESS) PMPI_Abort(comm, rc);

    auto* m = new WinMeta();
    m->comm = comm;
    m->rank = rank;
    m->size = nprocs;
    m->win_size = (size_t)biggest;   // what is really there, for the probe
    m->disp_unit = disp_unit;
    m->peer_sizes = peer_sizes;
    m->peer_devs = peer_devs;
    m->peer_disps = peer_disps;
    m->opened = opened;
    m->self_base = base;
    m->self_base_owned = false;      // released through g_gdaki_ops
    m->gdaki = true;
    m->pes = pes;
    g_wins[*win] = m;

    verify_peer_delivery(m);   // may drop NVLink peers; they fall to the NIC

    int nvlink = 0;
    for (int r = 0; r < nprocs; r++)
        if (r != rank && opened[r]) nvlink++;
    if (rank == 0)
        LOG("GDAKI window: %d ranks, %llu bytes/rank; rank 0 reaches %d peers "
            "over NVLink and %d through the NIC", nprocs, biggest, nvlink,
            nprocs - 1 - nvlink);

    *(void**)baseptr = base;
    return MPI_SUCCESS;
}

// ============================================================================
// INTERCEPTED FUNCTIONS
// ============================================================================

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

// Not an MPI routine: lets mpi-intercept/bench_win_setup.cu read the phase
// times of this rank's most recent window construction (see CONSTRUCTION
// TIMERS). Copies up to n of them, in seconds, and returns how many exist.
int winipc_setup_times(double* t, int n)
{
    const int k = n < WT_NFIELDS ? n : WT_NFIELDS;
    for (int i = 0; i < k; i++) t[i] = g_wt[i];
    return WT_NFIELDS;
}

} // extern "C"
