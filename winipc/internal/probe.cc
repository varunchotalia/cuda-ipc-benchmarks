// internal/probe.cc - the peer delivery probe
//
// Part of WinIPC (libmpiwrap.so). Not compiled on its own: mpiwrap_ipc.cc
// #includes every part, in order, into one translation unit.

#include "common.h"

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
