// bench_win_setup.cu -- what does it cost to build a WinIPC window?
//
// Times one-time window setup three ways. Run each mode in its own process:
// the first construction in a process also pays one-off CUDA IPC start-up
// costs, and that is part of what an application that builds one window pays.
//
//   host    MPI_Win_allocate without the cuda_ipc key: a plain MPI window over
//           host memory. The "what does MPI cost" baseline.
//   manual  Hand-written CUDA IPC, as an application does it without a window:
//           cudaMalloc + cudaIpcGetMemHandle + MPI_Allgather of the handles
//           ("create"), then cudaIpcOpenMemHandle for every peer ("query").
//   winipc  MPI_Win_allocate with cuda_ipc=1 ("create"), then
//           MPI_Win_shared_query for every rank ("query"). Needs
//           LD_PRELOAD=libmpiwrap.so. With the delivery probe on (default)
//           every peer is opened and tested inside MPI_Win_allocate; with
//           WINIPC_VERIFY_PEERS=0 the opens move into the queries. So compare
//           "setup" (create + query), not create alone.
//
// Each rep builds and frees one window. Rep 0 is reported on its own ("first")
// and reps 1..N-1 as a median ("steady"). Every step has a barrier in front
// of it and is reported as the max over ranks of that rank's wall time.
// "setup" is the max over ranks of each rank's create + query.
//
// For winipc the interposer's own timers (winipc_setup_times) split
// MPI_Win_allocate into checks / alloc / export / allgather / mpi_win / open /
// verify, each the max over ranks, so they need not add up to create_ms.
//
// Usage:  mpirun -np P [-x LD_PRELOAD=.../libmpiwrap.so] \
//             ./bench_win_setup host|manual|winipc [reps=20] [bytes=4194304]
// Output: one "RESULT key=value ..." line per (mode, first|steady) on rank 0.

#include <mpi.h>
#include <cuda_runtime.h>
#include <dlfcn.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

static int g_rank = 0, g_size = 1;

#define CK(call)                                                             \
    do {                                                                     \
        cudaError_t e_ = (call);                                             \
        if (e_ != cudaSuccess) {                                             \
            fprintf(stderr, "rank %d: %s failed: %s\n", g_rank, #call,       \
                    cudaGetErrorString(e_));                                 \
            MPI_Abort(MPI_COMM_WORLD, 1);                                    \
        }                                                                    \
    } while (0)

// Same order as the enum in internal/common.h (CONSTRUCTION TIMERS).
enum { WT_TOTAL, WT_CHECKS, WT_ALLOC, WT_EXPORT, WT_ALLGATHER, WT_MPIWIN,
       WT_OPEN, WT_VERIFY, WT_NFIELDS };
static const char* WT_NAMES[WT_NFIELDS] = {
    "ip_total", "ip_checks", "ip_alloc", "ip_export", "ip_allgather",
    "ip_mpi_win", "ip_open", "ip_verify" };
typedef int (*setup_times_fn)(double*, int);

enum { S_CREATE, S_QUERY, S_SETUP, S_FREE, S_N };
static const char* S_NAMES[S_N] = { "create", "query", "setup", "free" };

struct Sample {
    double s[S_N];          // seconds, max over ranks
    double ph[WT_NFIELDS];  // seconds, max over ranks (winipc only)
    int unavailable;        // peers reported unreachable, summed over ranks
};

static double max_over_ranks(double v)
{
    double r = 0.0;
    MPI_Allreduce(&v, &r, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
    return r;
}

static double median(std::vector<double> v)
{
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    const size_t n = v.size();
    return (n % 2) ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

// One construction + query + free. Each step: barrier, time, max over ranks.
static Sample run_once(const std::string& mode, size_t bytes,
                       setup_times_fn times)
{
    Sample out;
    memset(&out, 0, sizeof(out));
    double t_create = 0.0, t_query = 0.0, t_free = 0.0, t0;
    int unavailable = 0;

    if (mode == "host") {
        void* base = nullptr;
        MPI_Win win;
        MPI_Barrier(MPI_COMM_WORLD);
        t0 = MPI_Wtime();
        MPI_Win_allocate((MPI_Aint)bytes, 1, MPI_INFO_NULL, MPI_COMM_WORLD,
                         &base, &win);
        t_create = MPI_Wtime() - t0;
        // No query: the MPI library here is MPI 3.1, where shared_query on a
        // non-shared window is an error, and host memory is not what the
        // other modes return anyway.
        MPI_Barrier(MPI_COMM_WORLD);
        t0 = MPI_Wtime();
        MPI_Win_free(&win);
        t_free = MPI_Wtime() - t0;
    } else if (mode == "manual") {
        void* d = nullptr;
        cudaIpcMemHandle_t h;
        std::vector<cudaIpcMemHandle_t> handles(g_size);
        std::vector<void*> peer(g_size, nullptr);

        MPI_Barrier(MPI_COMM_WORLD);
        t0 = MPI_Wtime();
        CK(cudaMalloc(&d, bytes));
        CK(cudaIpcGetMemHandle(&h, d));
        MPI_Allgather(&h, sizeof(h), MPI_BYTE, handles.data(), sizeof(h),
                      MPI_BYTE, MPI_COMM_WORLD);
        t_create = MPI_Wtime() - t0;

        MPI_Barrier(MPI_COMM_WORLD);
        t0 = MPI_Wtime();
        for (int p = 0; p < g_size; p++) {
            if (p == g_rank) continue;
            if (cudaIpcOpenMemHandle(&peer[p], handles[p],
                                     cudaIpcMemLazyEnablePeerAccess)
                != cudaSuccess) {
                cudaGetLastError();
                peer[p] = nullptr;
                unavailable++;
            }
        }
        t_query = MPI_Wtime() - t0;

        MPI_Barrier(MPI_COMM_WORLD);
        t0 = MPI_Wtime();
        for (int p = 0; p < g_size; p++)
            if (peer[p]) CK(cudaIpcCloseMemHandle(peer[p]));
        MPI_Barrier(MPI_COMM_WORLD);   // nobody still maps my buffer
        CK(cudaFree(d));
        t_free = MPI_Wtime() - t0;
    } else {  // winipc
        void* base = nullptr;
        MPI_Win win;
        MPI_Info info;
        MPI_Info_create(&info);
        MPI_Info_set(info, "cuda_ipc", "1");

        MPI_Barrier(MPI_COMM_WORLD);
        t0 = MPI_Wtime();
        MPI_Win_allocate((MPI_Aint)bytes, 1, info, MPI_COMM_WORLD, &base, &win);
        t_create = MPI_Wtime() - t0;
        MPI_Info_free(&info);

        double ph[WT_NFIELDS] = {0};
        times(ph, WT_NFIELDS);
        for (int i = 0; i < WT_NFIELDS; i++) out.ph[i] = max_over_ranks(ph[i]);

        MPI_Barrier(MPI_COMM_WORLD);
        t0 = MPI_Wtime();
        for (int r = 0; r < g_size; r++) {
            MPI_Aint sz = 0;
            int disp = 0;
            void* p = nullptr;
            MPI_Win_shared_query(win, r, &sz, &disp, &p);
            if (r != g_rank && sz == 0) unavailable++;
        }
        t_query = MPI_Wtime() - t0;

        MPI_Barrier(MPI_COMM_WORLD);
        t0 = MPI_Wtime();
        MPI_Win_free(&win);
        t_free = MPI_Wtime() - t0;
    }

    out.s[S_CREATE] = max_over_ranks(t_create);
    out.s[S_QUERY]  = max_over_ranks(t_query);
    out.s[S_SETUP]  = max_over_ranks(t_create + t_query);
    out.s[S_FREE]   = max_over_ranks(t_free);
    MPI_Allreduce(&unavailable, &out.unavailable, 1, MPI_INT, MPI_SUM,
                  MPI_COMM_WORLD);
    return out;
}

static void print_result(const char* which, const std::string& mode,
                         size_t bytes, const char* verify, int nreps,
                         const double* s, const double* ph, int unavailable)
{
    printf("RESULT mode=%s np=%d verify=%s bytes=%zu which=%s reps=%d",
           mode.c_str(), g_size, verify, bytes, which, nreps);
    for (int i = 0; i < S_N; i++) printf(" %s_ms=%.3f", S_NAMES[i], s[i] * 1e3);
    if (ph)
        for (int i = 0; i < WT_NFIELDS; i++)
            printf(" %s_ms=%.3f", WT_NAMES[i], ph[i] * 1e3);
    printf(" unavailable=%d\n", unavailable);
    fflush(stdout);
}

int main(int argc, char** argv)
{
    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &g_rank);
    MPI_Comm_size(MPI_COMM_WORLD, &g_size);

    const std::string mode = argc > 1 ? argv[1] : "";
    const int reps = argc > 2 ? atoi(argv[2]) : 20;
    const size_t bytes = argc > 3 ? strtoull(argv[3], nullptr, 10) : 4u << 20;
    if ((mode != "host" && mode != "manual" && mode != "winipc") || reps < 2) {
        if (g_rank == 0)
            fprintf(stderr, "usage: %s host|manual|winipc [reps>=2] [bytes]\n",
                    argv[0]);
        MPI_Finalize();
        return 2;
    }

    // One GPU per rank, by rank on the node.
    MPI_Comm node;
    MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, 0, MPI_INFO_NULL,
                        &node);
    int lrank = 0, ndev = 0;
    MPI_Comm_rank(node, &lrank);
    MPI_Comm_free(&node);
    CK(cudaGetDeviceCount(&ndev));
    CK(cudaSetDevice(lrank % ndev));
    CK(cudaFree(0));   // context creation is not window setup

    setup_times_fn times = nullptr;
    if (mode == "winipc") {
        times = (setup_times_fn)dlsym(RTLD_DEFAULT, "winipc_setup_times");
        if (!times) {
            if (g_rank == 0)
                fprintf(stderr, "winipc mode needs LD_PRELOAD=libmpiwrap.so "
                        "(winipc_setup_times not found)\n");
            MPI_Abort(MPI_COMM_WORLD, 2);
        }
    }
    const char* v = getenv("WINIPC_VERIFY_PEERS");
    const char* verify = mode != "winipc" ? "na" : (v && v[0] == '0') ? "0" : "1";

    if (g_rank == 0) {
        char host[MPI_MAX_PROCESSOR_NAME];
        int len = 0;
        MPI_Get_processor_name(host, &len);
        cudaDeviceProp prop;
        CK(cudaGetDeviceProperties(&prop, 0));
        printf("# bench_win_setup mode=%s np=%d reps=%d bytes=%zu verify=%s "
               "host=%s gpu=\"%s\"\n", mode.c_str(), g_size, reps, bytes,
               verify, host, prop.name);
    }

    std::vector<Sample> samples;
    for (int r = 0; r < reps; r++)
        samples.push_back(run_once(mode, bytes, times));

    if (g_rank == 0) {
        const Sample& f = samples[0];
        print_result("first", mode, bytes, verify, 1, f.s,
                     times ? f.ph : nullptr, f.unavailable);

        double s[S_N], ph[WT_NFIELDS];
        int unavailable = 0;
        for (int i = 0; i < S_N; i++) {
            std::vector<double> v;
            for (int r = 1; r < reps; r++) v.push_back(samples[r].s[i]);
            s[i] = median(v);
        }
        for (int i = 0; i < WT_NFIELDS; i++) {
            std::vector<double> v;
            for (int r = 1; r < reps; r++) v.push_back(samples[r].ph[i]);
            ph[i] = median(v);
        }
        for (int r = 1; r < reps; r++)
            unavailable = std::max(unavailable, samples[r].unavailable);
        print_result("steady", mode, bytes, verify, reps - 1, s,
                     times ? ph : nullptr, unavailable);
    }

    MPI_Finalize();
    return 0;
}
