// bench_gdaki.cu - what GPU-initiated RMA buys between two nodes
//
// Two ranks, one GPU each, on different nodes. Ping-pong: rank 0 sends a
// message, rank 1 sends it back; one round trip = two one-way messages.
// Build with -DMPIW_GDAKI -rdc=true and NVSHMEM; see scripts/jobs/gdaki/run_bench_gdaki.sbatch.
//
//   ./bench_gdaki gdaki         ONE kernel runs every round trip. Each block
//                               does MPIX_Put + flush, then puts a flag; the
//                               other side's kernel spins on the flag. The
//                               GPU writes the NIC's work requests itself
//                               (NVSHMEM IBGDA).
//   ./bench_gdaki proxy         The same kernel, run with
//                               NVSHMEM_IB_ENABLE_IBGDA=0: NVSHMEM's IBRC
//                               transport, where a CPU proxy thread posts what
//                               the GPU asks for. Separates "the GPU drives the
//                               NIC" from "communication stays in the kernel".
//   ./bench_gdaki mpi           What an app does without device RMA: a kernel
//                               runs, the CPU waits for it to end, sends with
//                               CUDA-aware MPI_Send, receives with MPI_Recv,
//                               then launches the next kernel. The kernel only
//                               touches one value per block, so what is timed
//                               is the kernel boundary + MPI, not compute.
//   ./bench_gdaki mpi_nokernel  MPI_Send/MPI_Recv of device buffers alone: the
//                               floor of the host path, without kernels.
//
// Raw NVSHMEM on the same window, same ping-pong, no MPIX layer. Each one
// changes one thing, to find where the gdaki mode's time goes:
//   ./bench_gdaki nv_qall    put; EVERY thread nvshmem_quiet; flag (p); thread
//                            0 quiets. What MPIX_Win_flush_all does today.
//   ./bench_gdaki nv_q1      the same, but one thread per block quiets.
//                            nvshmem_quiet already waits on every NIC queue of
//                            the GPU, so the other 127 only repeat its work.
//   ./bench_gdaki nv_fence   put; thread 0 nvshmem_fence; flag. No wait in the
//                            loop. (IBGDA turns fence into quiet when the GPU
//                            has more than one NIC queue; this shows if it does.)
//   ./bench_gdaki nv_signal  nvshmemx_putmem_signal_nbi_block: data and flag in
//                            one call, ordered by the NIC, no wait. The floor
//                            of what IBGDA can do here.
// The flag goes out as nvshmem_uint64_p here, not as a put from memory.
// Three more add one thing the gdaki mode does that nv_qall does not, to find
// why gdaki is slower with 32 blocks:
//   ./bench_gdaki nv_qall_tfs    nv_qall + __threadfence_system before each
//                                quiet, as MPIX_Win_flush_all does.
//   ./bench_gdaki nv_qall_mflag  nv_qall, but the flag is stored to memory,
//                                fenced, and sent with nvshmem_putmem_nbi (the
//                                NIC reads it from GPU memory), as MPIX_Put does.
//   ./bench_gdaki nv_qall_both   both. If it matches gdaki, the MPIX calls'
//                                own overhead is not the cause.
//
// blocks = how many thread blocks share one message (each sends bytes/blocks
// as its own put + flag). The host modes always send one MPI message of
// `bytes`, launched over the same number of blocks.
//
// Each case: 1 untimed run, then the median of TRIALS timed runs. Times are
// rank 0's wall time per round trip; oneway = rtt / 2; GB/s = bytes / oneway.
// ok=1 means rank 0 got back exactly what it sent.
#include <mpi.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include "../include/winipc_device.cuh"

#define MAXB    (2u << 20)   // largest message, bytes
#define MAXBLK  32
#define TRIALS  5
#define THREADS 128

// GDAKI window layout, in bytes (disp_unit 1)
#define OFF_DATA 0                          // incoming message
#define OFF_SRC  (OFF_DATA + MAXB)          // rank 0's outgoing message
#define OFF_FLAG (OFF_SRC + MAXB)           // incoming flag, one per block
#define OFF_FSRC (OFF_FLAG + MAXBLK * 8)    // outgoing flag value, one per block
#define WIN_BYTES (OFF_FSRC + MAXBLK * 8)

static unsigned char pattern(size_t i) { return (unsigned char)(i * 7 + 3); }

struct PP {
    char* base; MPI_Win dwin; int rank, peer;
    int chunk; unsigned long long seq0; int iters; long long timeout; int* err;
    int pe;   // the peer's NVSHMEM PE, for the raw modes
};

// Block b of either rank owns bytes [b*chunk, (b+1)*chunk) and flag b.
__device__ bool wait_flag(volatile unsigned long long* f, unsigned long long s,
                          long long timeout, int* err) {
    __shared__ int stop;
    if (threadIdx.x == 0) {
        stop = 0;
        const long long t0 = clock64();
        while (*f < s)
            if (clock64() - t0 > timeout) { atomicExch(err, -1); stop = 1; break; }
    }
    __syncthreads();
    __threadfence();
    return !stop;
}

__global__ void pingpong(PP a) {
    const int b = blockIdx.x;
    const MPI_Aint ddisp = OFF_DATA + (MPI_Aint)b * a.chunk;
    const MPI_Aint fdisp = OFF_FLAG + (MPI_Aint)b * 8;
    // rank 0 sends its pattern; rank 1 sends back what it received
    const char* src = a.base + (a.rank == 0 ? OFF_SRC : OFF_DATA) + (size_t)b * a.chunk;
    volatile unsigned long long* myflag = (unsigned long long*)(a.base + OFF_FLAG) + b;
    unsigned long long* fsrc = (unsigned long long*)(a.base + OFF_FSRC) + b;

    for (int it = 0; it < a.iters; it++) {
        const unsigned long long s = a.seq0 + it + 1;
        if (a.rank == 1 && !wait_flag(myflag, s, a.timeout, a.err)) return;
        int rc = MPIX_Put(src, a.chunk, MPIX_ABI_BYTE, a.peer, ddisp, a.chunk,
                          MPIX_ABI_BYTE, a.dwin, MPIX_SCOPE_BLOCK);
        rc |= MPIX_Win_flush_all(a.dwin, MPIX_SCOPE_BLOCK);   // data first...
        if (threadIdx.x == 0) {                                // ...then the flag
            *fsrc = s;                // 8 bytes: MPIX_Put sends the value inline
            rc |= MPIX_Put(fsrc, 1, MPIX_ABI_UINT64_T, a.peer, fdisp, 1,
                           MPIX_ABI_UINT64_T, a.dwin, MPIX_SCOPE_THREAD);
            rc |= MPIX_Win_flush_all(a.dwin, MPIX_SCOPE_THREAD);
        }
        if (rc) atomicExch(a.err, rc);
        if (a.rank == 0 && !wait_flag(myflag, s, a.timeout, a.err)) return;
    }
}

enum { NV_QALL, NV_Q1, NV_FENCE, NV_SIGNAL, NV_QALL_TFS, NV_QALL_MFLAG, NV_QALL_BOTH, NV_COUNT };

// The same ping-pong in raw NVSHMEM; v picks how data and flag are ordered.
__global__ void pingpong_nv(PP a, int v) {
    const int b = blockIdx.x;
    char* dst = a.base + OFF_DATA + (size_t)b * a.chunk;
    const char* src = a.base + (a.rank == 0 ? OFF_SRC : OFF_DATA) + (size_t)b * a.chunk;
    unsigned long long* flag = (unsigned long long*)(a.base + OFF_FLAG) + b;
    unsigned long long* fsrc = (unsigned long long*)(a.base + OFF_FSRC) + b;
    const bool qall  = v == NV_QALL || v >= NV_QALL_TFS;
    const bool tfs   = v == NV_QALL_TFS || v == NV_QALL_BOTH;
    const bool mflag = v == NV_QALL_MFLAG || v == NV_QALL_BOTH;

    for (int it = 0; it < a.iters; it++) {
        const unsigned long long s = a.seq0 + it + 1;
        if (a.rank == 1 && !wait_flag(flag, s, a.timeout, a.err)) return;
        if (v == NV_SIGNAL) {
            nvshmemx_putmem_signal_nbi_block(dst, src, a.chunk, (uint64_t*)flag, s,
                                             NVSHMEM_SIGNAL_SET, a.pe);
        } else {
            nvshmemx_putmem_nbi_block(dst, src, a.chunk, a.pe);
            if (tfs) __threadfence_system();
            __syncthreads();                       // every thread has posted
            if (qall) { nvshmem_quiet(); __syncthreads(); }
            if (threadIdx.x == 0) {
                if (v == NV_Q1)    nvshmem_quiet();
                if (v == NV_FENCE) nvshmem_fence();
                if (mflag) {
                    *fsrc = s;
                    __threadfence_system();        // the NIC reads fsrc from memory
                    nvshmem_putmem_nbi(flag, fsrc, sizeof s, a.pe);
                } else {
                    nvshmem_uint64_p((uint64_t*)flag, s, a.pe);
                }
                if (tfs) __threadfence_system();
                if (v != NV_FENCE) nvshmem_quiet();
            }
        }
        if (a.rank == 0 && !wait_flag(flag, s, a.timeout, a.err)) return;
    }
    __syncthreads();
    if (threadIdx.x == 0) nvshmem_quiet();   // nothing left in flight at exit
}

// The host path's kernel: one store per block, so the kernel costs only its
// launch and its end.
__global__ void step(char* buf, int chunk) {
    if (threadIdx.x == 0) {
        volatile char* p = buf + (size_t)blockIdx.x * chunk;
        p[0] = p[0];
    }
}

#define CK(call) do { cudaError_t e_ = (call); if (e_ != cudaSuccess) { \
    fprintf(stderr, "rank %d: %s failed: %s\n", rank, #call, cudaGetErrorString(e_)); \
    MPI_Abort(MPI_COMM_WORLD, 1); } } while (0)

int main(int argc, char** argv)
{
    MPI_Init(&argc, &argv);
    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    const std::string mode = argc > 1 ? argv[1] : "";
    const char* nv_names[NV_COUNT] = {"nv_qall", "nv_q1", "nv_fence", "nv_signal",
                                      "nv_qall_tfs", "nv_qall_mflag", "nv_qall_both"};
    int nv = -1;   // which raw NVSHMEM variant, or -1
    for (int i = 0; i < NV_COUNT; i++) if (mode == nv_names[i]) nv = i;
    const bool dev_mode = mode == "gdaki" || mode == "proxy" || nv >= 0;
    if (size != 2 || !(dev_mode || mode == "mpi" || mode == "mpi_nokernel")) {
        if (rank == 0) fprintf(stderr, "usage: mpirun -np 2 %s gdaki|proxy|nv_qall|nv_q1|"
                               "nv_fence|nv_signal|nv_qall_tfs|nv_qall_mflag|nv_qall_both|mpi|mpi_nokernel\n", argv[0]);
        MPI_Abort(MPI_COMM_WORLD, 2);
    }
    // proxy and gdaki differ only in this variable; refuse a mislabelled run
    const char* ib = getenv("NVSHMEM_IB_ENABLE_IBGDA");
    const bool ibgda_off = ib && ib[0] == '0';
    if ((mode == "proxy") != ibgda_off && dev_mode) {
        if (rank == 0) fprintf(stderr, "mode %s needs NVSHMEM_IB_ENABLE_IBGDA%s\n",
                               mode.c_str(), mode == "proxy" ? "=0" : " unset or 1");
        MPI_Abort(MPI_COMM_WORLD, 2);
    }

    MPI_Comm node;
    int lrank, nlocal, ndev;
    MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, 0, MPI_INFO_NULL, &node);
    MPI_Comm_rank(node, &lrank);
    MPI_Comm_size(node, &nlocal);
    MPI_Comm_free(&node);
    CK(cudaGetDeviceCount(&ndev));
    const int dev = lrank % ndev;
    CK(cudaSetDevice(dev));
    const int peer = 1 - rank;
    int clock_khz = 0;
    CK(cudaDeviceGetAttribute(&clock_khz, cudaDevAttrClockRate, dev));

    std::vector<unsigned char> h(MAXB), got(MAXB);
    for (size_t i = 0; i < MAXB; i++) h[i] = pattern(i);

    // ---- setup ----
    MPI_Win win = MPI_WIN_NULL, dwin = MPI_WIN_NULL;
    char* base = nullptr;                       // device modes: the window
    char *sbuf = nullptr, *rbuf = nullptr;      // host modes
    int* d_err;
    CK(cudaMalloc((void**)&d_err, sizeof(int)));
    const char* transport = "-";
    int peer_pe = -1;
    if (dev_mode) {
        MPI_Info info;
        MPI_Info_create(&info);
        MPI_Info_set(info, "cuda_ipc", "1");
        MPI_Win_allocate(WIN_BYTES, 1, info, MPI_COMM_WORLD, &base, &win);
        CK(cudaMemset(base, 0, WIN_BYTES));
        CK(cudaMemcpy(base + OFF_SRC, h.data(), MAXB, cudaMemcpyHostToDevice));
        CK(cudaDeviceSynchronize());
        char s[16];
        snprintf(s, sizeof s, "%d", dev);
        MPI_Info_set(info, "device_id", s);
        if (MPIX_Win_get_device_handle(win, info, &dwin) != MPI_SUCCESS) {
            fprintf(stderr, "rank %d: MPIX_Win_get_device_handle failed\n", rank);
            MPI_Abort(MPI_COMM_WORLD, 1);
        }
        MPI_Info_free(&info);
        mpiw_dev_win hw;
        int tran[2];
        CK(cudaMemcpy(&hw, (void*)dwin, sizeof hw, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(tran, hw.transport, sizeof tran, cudaMemcpyDeviceToHost));
        transport = tran[peer] == MPIX_TRANSPORT_NIC ? "NIC" :
                    tran[peer] == MPIX_TRANSPORT_IPC ? "NVLink" : "none";
        if (tran[peer] == MPIX_TRANSPORT_NONE) {
            fprintf(stderr, "rank %d: peer unreachable\n", rank);
            MPI_Abort(MPI_COMM_WORLD, 1);
        }
        if (nv >= 0 && tran[peer] != MPIX_TRANSPORT_NIC) {   // raw modes are NIC-only
            fprintf(stderr, "rank %d: %s needs the peer behind the NIC\n", rank, mode.c_str());
            MPI_Abort(MPI_COMM_WORLD, 1);
        }
        if (hw.pe) CK(cudaMemcpy(&peer_pe, hw.pe + peer, sizeof(int), cudaMemcpyDeviceToHost));
    } else {
        CK(cudaMalloc((void**)&sbuf, MAXB));
        CK(cudaMalloc((void**)&rbuf, MAXB));
        CK(cudaMemcpy(sbuf, h.data(), MAXB, cudaMemcpyHostToDevice));
    }
    MPI_Barrier(MPI_COMM_WORLD);   // nobody sends into a window not yet zeroed

    if (rank == 0) {
        printf("# mode=%s nodes: %s, ranks per node %d, peer reached via %s, "
               "NVSHMEM_IB_ENABLE_IBGDA=%s, SM clock %.0f MHz\n", mode.c_str(),
               getenv("SLURM_JOB_NODELIST") ? getenv("SLURM_JOB_NODELIST") : "?",
               nlocal, transport, ib ? ib : "(unset)", clock_khz / 1e3);
        if (nlocal > 1)
            printf("# WARNING: both ranks on one node; this is not the inter-node case\n");
        printf("# %-12s %6s %8s %6s %10s %10s %8s %3s\n", "mode", "blocks", "bytes",
               "iters", "rtt_us", "oneway_us", "GB/s", "ok");
    }

    unsigned long long seq = 0;   // flags only ever grow, so no resets
    const long long timeout = (long long)clock_khz * 1000 * 5;   // about 5 s

    // One ping-pong run of `iters` round trips; returns rank 0's seconds.
    auto run = [&](int blocks, int bytes, int iters) -> double {
        const int chunk = bytes / blocks;
        int herr = 0;
        CK(cudaMemset(d_err, 0, sizeof(int)));
        MPI_Barrier(MPI_COMM_WORLD);
        double t0 = MPI_Wtime(), t = 0;
        if (dev_mode) {
            PP a{base, dwin, rank, peer, chunk, seq, iters, timeout, d_err, peer_pe};
            if (nv >= 0) pingpong_nv<<<blocks, THREADS>>>(a, nv);
            else         pingpong<<<blocks, THREADS>>>(a);
            CK(cudaDeviceSynchronize());
            t = MPI_Wtime() - t0;
            seq += iters;
            CK(cudaMemcpy(&herr, d_err, sizeof herr, cudaMemcpyDeviceToHost));
        } else if (rank == 0) {
            for (int it = 0; it < iters; it++) {
                if (mode == "mpi") {
                    step<<<blocks, THREADS>>>(sbuf, chunk);
                    CK(cudaStreamSynchronize(0));   // the kernel must END first
                }
                MPI_Send(sbuf, bytes, MPI_BYTE, peer, 0, MPI_COMM_WORLD);
                MPI_Recv(rbuf, bytes, MPI_BYTE, peer, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
            }
            t = MPI_Wtime() - t0;
        } else {
            for (int it = 0; it < iters; it++) {
                MPI_Recv(rbuf, bytes, MPI_BYTE, peer, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
                if (mode == "mpi") {
                    step<<<blocks, THREADS>>>(rbuf, chunk);
                    CK(cudaStreamSynchronize(0));
                }
                MPI_Send(rbuf, bytes, MPI_BYTE, peer, 0, MPI_COMM_WORLD);
            }
        }
        if (herr) {
            fprintf(stderr, "rank %d: %s (blocks %d, bytes %d)\n", rank,
                    herr == -1 ? "a flag never arrived (timeout)" : "an MPIX call failed",
                    blocks, bytes);
            MPI_Abort(MPI_COMM_WORLD, 1);
        }
        return t;
    };

    const int sizes[] = {8, 64, 512, 4096, 32768, 262144, 2097152};
    for (int blocks : {1, MAXBLK})
    for (int bytes : sizes) {
        if (bytes / blocks < 8 || bytes % blocks) continue;
        const int iters = bytes <= 4096 ? 1000 : bytes <= 262144 ? 300 : 50;
        // rank 0's receive buffer starts empty, so ok=1 means the data came back
        CK(cudaMemset(dev_mode ? base + OFF_DATA : rbuf, 0, MAXB));
        CK(cudaDeviceSynchronize());
        run(blocks, bytes, 10);   // untimed
        if (rank == 0) CK(cudaMemset(dev_mode ? base + OFF_DATA : rbuf, 0, MAXB));
        CK(cudaDeviceSynchronize());
        std::vector<double> t;
        for (int k = 0; k < TRIALS; k++) t.push_back(run(blocks, bytes, iters));
        std::sort(t.begin(), t.end());
        if (rank == 0) {
            CK(cudaMemcpy(got.data(), dev_mode ? base + OFF_DATA : rbuf, bytes,
                          cudaMemcpyDeviceToHost));
            const bool ok = memcmp(got.data(), h.data(), bytes) == 0;
            const double rtt = t[TRIALS / 2] / iters;
            printf("RESULT %-12s %6d %8d %6d %10.2f %10.2f %8.3f %3d\n", mode.c_str(),
                   blocks, bytes, iters, rtt * 1e6, rtt / 2 * 1e6,
                   bytes / (rtt / 2) / 1e9, ok);
            fflush(stdout);
        }
    }

    if (win != MPI_WIN_NULL) MPI_Win_free(&win);
    cudaFree(d_err); cudaFree(sbuf); cudaFree(rbuf);
    MPI_Finalize();
    return 0;
}
