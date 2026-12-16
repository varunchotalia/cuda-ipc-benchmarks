// internal/fabric.cc - windows over multi-node NVLink (fabric handles)
//
// Part of WinIPC (libmpiwrap.so). Not compiled on its own: mpiwrap_ipc.cc
// #includes every part, in order, into one translation unit.

#include "common.h"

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
