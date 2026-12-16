// internal/gdaki.cc - GDAKI windows: inter-node device RMA via the NIC
//
// Part of WinIPC (libmpiwrap.so). Not compiled on its own: mpiwrap_ipc.cc
// #includes every part, in order, into one translation unit.

#include "common.h"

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
// (see mpiw_gdaki_ops in winipc_dev_win.h for why).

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
