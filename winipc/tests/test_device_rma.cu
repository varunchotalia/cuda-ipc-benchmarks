// test_device_rma.cu - device-initiated Put/Get through WinIPC's device handle
//
//   LD_PRELOAD=$MPIWRAP_LIB mpirun -np 4 ./test_device_rma
//
// Each rank puts into rank+1 from a kernel, once per scope (thread, warp,
// block), then gets back what it put, at the same three scopes. Then:
//   - flag: put, flush, then put a flag; the target's kernel spins on the
//     flag and checks the data while the origin may still be running. This
//     is the pattern flush exists for (an ended kernel says nothing here).
//     Passing shows the pattern works; it cannot show that leaving the flush
//     out would break it.
//   - many blocks: 8 blocks of 256 threads put (and then get) at once, every
//     thread, warp or block its own chunk, each flushing its own scope.
// A target this GPU cannot reach (e.g. across the NVLink islands of
// h200x8-04) must fail with MPI_ERR_OTHER; that is reported as SKIP, not
// FAIL. Ends with one "RESULT" line from rank 0.
#include <mpi.h>
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include "../include/winipc_device.cuh"

#define K 1024   // doubles per region

// Window layout: region (test, src) starts at disp (test * size + src) * K.
enum { T_PUT_THREAD, T_PUT_WARP, T_PUT_BLOCK, NPUT };
static const int   SCOPE[NPUT]   = {MPIX_SCOPE_THREAD, MPIX_SCOPE_WARP, MPIX_SCOPE_BLOCK};
static const int   THREADS[NPUT] = {1, 32, 256};
static const char* NAME[NPUT]    = {"thread", "warp", "block"};

__host__ __device__ static double val(int test, int src, int i) { return src * 100000.0 + test * 10000.0 + i; }

// Many-blocks test: MB_BLOCKS x MB_THREADS threads, one chunk per group.
#define MB_BLOCKS  8
#define MB_THREADS 256
#define MB_ELEMS   32768   // doubles per (scope, src) region
static const int MB_CHUNK[NPUT] = {16, 128, 1024};   // 2048, 64 and 8 groups
static double mval(int test, int src, int i) { return src * 1e6 + test * 1e5 + i; }

__global__ void put_kernel(const double* src, int target, MPI_Aint disp,
                           MPI_Win dwin, int scope, int* rc) {
    int r = MPIX_Put(src, K, MPIX_ABI_DOUBLE, target, disp, K, MPIX_ABI_DOUBLE, dwin, scope);
    int f = MPIX_Win_flush_all(dwin, scope);
    if (threadIdx.x == 0) { rc[0] = r; rc[1] = f; }
}

__global__ void get_kernel(double* dst, int target, MPI_Aint disp,
                           MPI_Win dwin, int scope, int* rc) {
    int r = MPIX_Get(dst, K, MPIX_ABI_DOUBLE, target, disp, K, MPIX_ABI_DOUBLE, dwin, scope);
    int f = MPIX_Win_flush_all(dwin, scope);
    if (threadIdx.x == 0) { rc[0] = r; rc[1] = f; }
}

// One warp. Put my data to target, flush, then put the flag; then wait for
// my own source's flag and check its data, in the same kernel.
// out: [0] put rc, [1] flag rc, [2] 1 if the flag never came, [3] bad values
__global__ void flag_kernel(const double* src, const unsigned long long* flagsrc,
                            int me, int target, int source, MPI_Aint data_disp0,
                            MPI_Aint flag_disp0, double* win_buf, MPI_Win dwin,
                            int do_put, int do_wait, long long timeout, int* out) {
    const unsigned lane = threadIdx.x;
    int r = MPI_SUCCESS, f = MPI_SUCCESS;
    if (do_put) {
        r = MPIX_Put(src, K, MPIX_ABI_DOUBLE, target, data_disp0 + (MPI_Aint)me * K,
                     K, MPIX_ABI_DOUBLE, dwin, MPIX_SCOPE_WARP);
        MPIX_Win_flush_all(dwin, MPIX_SCOPE_WARP);   // data is at the target...
        if (lane == 0) {                             // ...before the flag goes
            f = MPIX_Put(flagsrc, 1, MPIX_ABI_UINT64_T, target, flag_disp0 + me, 1,
                         MPIX_ABI_UINT64_T, dwin, MPIX_SCOPE_THREAD);
            MPIX_Win_flush_all(dwin, MPIX_SCOPE_THREAD);
        }
        __syncwarp();
    }
    int timed_out = 0, bad = 0;
    if (do_wait) {
        volatile unsigned long long* flag =
            (volatile unsigned long long*)(win_buf + flag_disp0 + source);
        if (lane == 0) {
            const long long t0 = clock64();
            while (*flag != (unsigned long long)(source + 1))
                if (clock64() - t0 > timeout) { timed_out = 1; break; }
        }
        timed_out = __shfl_sync(0xffffffff, timed_out, 0);
        __threadfence();   // read the data only after seeing the flag
        if (!timed_out) {
            volatile double* d = win_buf + data_disp0 + (MPI_Aint)source * K;
            for (int i = lane; i < K; i += 32) bad += d[i] != val(NPUT, source, i);
        }
        for (int o = 16; o > 0; o >>= 1) bad += __shfl_down_sync(0xffffffff, bad, o);
    }
    if (lane == 0) { out[0] = r; out[1] = f; out[2] = timed_out; out[3] = bad; }
}

// Many blocks at once: every group (thread, warp or block, per scope) moves
// its own chunk, then flushes its own scope. rc[0]/rc[1]: last failing
// op/flush code, 0 if none.
__global__ void multi_kernel(double* local, int target, MPI_Aint disp0, int chunk,
                             MPI_Win dwin, int scope, int get, int* rc) {
    int group;
    if (scope == MPIX_SCOPE_BLOCK)     group = blockIdx.x;
    else if (scope == MPIX_SCOPE_WARP) group = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    else                               group = blockIdx.x * blockDim.x + threadIdx.x;
    const MPI_Aint off = (MPI_Aint)group * chunk;
    int r = get ? MPIX_Get(local + off, chunk, MPIX_ABI_DOUBLE, target, disp0 + off,
                           chunk, MPIX_ABI_DOUBLE, dwin, scope)
                : MPIX_Put(local + off, chunk, MPIX_ABI_DOUBLE, target, disp0 + off,
                           chunk, MPIX_ABI_DOUBLE, dwin, scope);
    int f = MPIX_Win_flush_all(dwin, scope);
    if (r != MPI_SUCCESS) atomicExch(&rc[0], r);
    if (f != MPI_SUCCESS) atomicExch(&rc[1], f);
}

// Bad arguments, one call each, from a single thread.
// Targets myself: always reachable, so each call fails only for its own reason.
__global__ void error_kernel(MPI_Win dwin, int t, int size, MPI_Aint win_elems,
                             MPI_Datatype host_double, int* rc) {
    double x = 0;
    rc[0] = MPIX_Put(&x, 1, MPIX_ABI_DOUBLE, size, 0, 1, MPIX_ABI_DOUBLE, dwin, MPIX_SCOPE_THREAD);
    rc[1] = MPIX_Put(&x, 1, host_double, t, 0, 1, host_double, dwin, MPIX_SCOPE_THREAD);
    rc[2] = MPIX_Put(&x, 1, MPIX_ABI_DOUBLE, t, 0, 1, MPIX_ABI_INT64_T, dwin, MPIX_SCOPE_THREAD);
    rc[3] = MPIX_Put(&x, 1, MPIX_ABI_DOUBLE, t, 0, 2, MPIX_ABI_DOUBLE, dwin, MPIX_SCOPE_THREAD);
    rc[4] = MPIX_Put(&x, 1, MPIX_ABI_DOUBLE, t, win_elems, 1, MPIX_ABI_DOUBLE, dwin, MPIX_SCOPE_THREAD);
    rc[5] = MPIX_Put(&x, 1, MPIX_ABI_DOUBLE, t, 0, 1, MPIX_ABI_DOUBLE, dwin, 7);
}

#define CK(call) do { cudaError_t e_ = (call); if (e_ != cudaSuccess) { \
    fprintf(stderr, "rank %d: %s failed: %s\n", rank, #call, cudaGetErrorString(e_)); \
    MPI_Abort(MPI_COMM_WORLD, 1); } } while (0)

int main(int argc, char** argv)
{
    MPI_Init(&argc, &argv);
    int rank, size, lrank, ndev;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    MPI_Comm node;
    MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, 0, MPI_INFO_NULL, &node);
    MPI_Comm_rank(node, &lrank);
    CK(cudaGetDeviceCount(&ndev));
    int dev = lrank % ndev;
    if (size > 64) {   // all_rc below holds 64 ranks
        if (rank == 0) fprintf(stderr, "run with at most 64 ranks\n");
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    CK(cudaSetDevice(dev));

    int fails = 0, skips = 0;
    auto check = [&](bool ok, const char* what, int got, int want) {
        if (!ok) { fails++; printf("rank %d: FAIL %s: got %d, want %d\n", rank, what, got, want); }
    };

    // Window layout, in doubles:
    //   [NPUT][size][K]          put/get per scope        (disp (t*size+src)*K)
    //   [size][K]                flag test data           (flag_data0)
    //   [size]                   flag test flags          (flag0)
    //   [NPUT][size][MB_ELEMS]   many-blocks test         (multi0)
    const MPI_Aint flag_data0 = (MPI_Aint)NPUT * size * K;
    const MPI_Aint flag0      = flag_data0 + (MPI_Aint)size * K;
    const MPI_Aint multi0     = flag0 + size;
    auto multi_disp = [&](int t, int src) {
        return multi0 + ((MPI_Aint)t * size + src) * MB_ELEMS;
    };
    const size_t elems = (size_t)multi_disp(NPUT, 0);
    double* win_buf;
    CK(cudaMalloc((void**)&win_buf, elems * sizeof(double)));
    CK(cudaMemset(win_buf, 0, elems * sizeof(double)));
    MPI_Win win;
    MPI_Win_create(win_buf, elems * sizeof(double), sizeof(double), MPI_INFO_NULL,
                   MPI_COMM_WORLD, &win);

    // ---- host-side checks of MPIX_Win_get_device_handle ----
    MPI_Win dwin = MPI_WIN_NULL, dwin2 = MPI_WIN_NULL;
    int rc = MPIX_Win_get_device_handle(win, MPI_INFO_NULL, &dwin);
    check(rc == MPI_ERR_INFO_NOKEY, "no device_id", rc, MPI_ERR_INFO_NOKEY);

    MPI_Info info;
    char s[16];
    MPI_Info_create(&info);
    snprintf(s, sizeof s, "%d", dev + 1);
    MPI_Info_set(info, "device_id", s);
    rc = MPIX_Win_get_device_handle(win, info, &dwin);
    check(rc == MPI_ERR_INFO_VALUE, "wrong device_id", rc, MPI_ERR_INFO_VALUE);
    MPI_Info_set(info, "device_id", "abc");
    rc = MPIX_Win_get_device_handle(win, info, &dwin);
    check(rc == MPI_ERR_INFO_VALUE, "non-numeric device_id", rc, MPI_ERR_INFO_VALUE);

    char* host_mem = (char*)malloc(64);
    MPI_Win host_win;
    MPI_Win_create(host_mem, 64, 1, MPI_INFO_NULL, MPI_COMM_WORLD, &host_win);
    snprintf(s, sizeof s, "%d", dev);
    MPI_Info_set(info, "device_id", s);
    rc = MPIX_Win_get_device_handle(host_win, info, &dwin);
    check(rc == MPI_ERR_WIN, "host-memory window", rc, MPI_ERR_WIN);
    MPI_Win_free(&host_win);
    free(host_mem);

    rc = MPIX_Win_get_device_handle(win, info, &dwin);
    check(rc == MPI_SUCCESS, "get_device_handle", rc, MPI_SUCCESS);
    rc = MPIX_Win_get_device_handle(win, info, &dwin2);
    check(rc == MPI_SUCCESS && dwin2 == dwin, "second call returns same handle",
          dwin2 == dwin, 1);
    MPI_Info_free(&info);
    if (rc != MPI_SUCCESS) MPI_Abort(MPI_COMM_WORLD, 1);

    int* d_rc;
    CK(cudaMalloc((void**)&d_rc, 8 * sizeof(int)));
    int h_rc[8];

    // ---- device-side argument errors ----
    error_kernel<<<1, 1>>>(dwin, rank, size, (MPI_Aint)elems, MPI_DOUBLE, d_rc);
    CK(cudaMemcpy(h_rc, d_rc, 6 * sizeof(int), cudaMemcpyDeviceToHost));
    const int want_err[6] = {MPI_ERR_RANK, MPI_ERR_TYPE, MPI_ERR_TYPE,
                             MPI_ERR_COUNT, MPI_ERR_RMA_RANGE, MPI_ERR_ARG};
    const char* err_name[6] = {"target out of range", "Open MPI host MPI_DOUBLE",
                               "mismatched datatypes", "mismatched counts",
                               "disp past window end", "bad scope"};
    for (int i = 0; i < 6; i++) check(h_rc[i] == want_err[i], err_name[i], h_rc[i], want_err[i]);

    // ---- Put to rank+1, one test per scope ----
    const int target = (rank + 1) % size, source = (rank - 1 + size) % size;
    double* d_src;
    double* h = (double*)malloc(elems * sizeof(double));
    CK(cudaMalloc((void**)&d_src, K * sizeof(double)));
    int put_rc[NPUT];

    MPI_Win_lock_all(0, win);   // host opens the epoch on win, as in the spec
    for (int t = 0; t < NPUT; t++) {
        for (int i = 0; i < K; i++) h[i] = val(t, rank, i);
        CK(cudaMemcpy(d_src, h, K * sizeof(double), cudaMemcpyHostToDevice));
        put_kernel<<<1, THREADS[t]>>>(d_src, target, (MPI_Aint)(t * size + rank) * K,
                                      dwin, SCOPE[t], d_rc);
        CK(cudaMemcpy(h_rc, d_rc, 2 * sizeof(int), cudaMemcpyDeviceToHost));
        put_rc[t] = h_rc[0];
        if (h_rc[0] == MPI_ERR_OTHER) {
            skips++;
            printf("rank %d: SKIP put/%s -> %d: unreachable (MPI_ERR_OTHER)\n",
                   rank, NAME[t], target);
        } else {
            check(h_rc[0] == MPI_SUCCESS, "put rc", h_rc[0], MPI_SUCCESS);
        }
        check(h_rc[1] == MPI_SUCCESS, "flush rc", h_rc[1], MPI_SUCCESS);
    }
    MPI_Win_unlock_all(win);
    MPI_Barrier(MPI_COMM_WORLD);

    // Did the data land? Check what my source put into me, unless it could not.
    int all_rc[NPUT * 64];
    MPI_Allgather(put_rc, NPUT, MPI_INT, all_rc, NPUT, MPI_INT, MPI_COMM_WORLD);
    CK(cudaMemcpy(h, win_buf, elems * sizeof(double), cudaMemcpyDeviceToHost));
    for (int t = 0; t < NPUT; t++) {
        if (all_rc[source * NPUT + t] != MPI_SUCCESS) continue;
        const double* reg = h + (size_t)(t * size + source) * K;
        int bad = 0;
        for (int i = 0; i < K; i++) bad += reg[i] != val(t, source, i);
        if (bad) {
            fails++;
            printf("rank %d: FAIL put/%s from %d: %d of %d values wrong (first: %g, want %g)\n",
                   rank, NAME[t], source, bad, K, reg[0], val(t, source, 0));
        }
    }

    // ---- Get back from rank+1 what I put there, per scope ----
    MPI_Win_lock_all(0, win);
    for (int t = 0; t < NPUT; t++) {
        if (put_rc[t] != MPI_SUCCESS) continue;   // nothing to read back
        CK(cudaMemset(d_src, 0, K * sizeof(double)));
        get_kernel<<<1, THREADS[t]>>>(d_src, target, (MPI_Aint)(t * size + rank) * K,
                                      dwin, SCOPE[t], d_rc);
        CK(cudaMemcpy(h_rc, d_rc, 2 * sizeof(int), cudaMemcpyDeviceToHost));
        check(h_rc[0] == MPI_SUCCESS, "get rc", h_rc[0], MPI_SUCCESS);
        CK(cudaMemcpy(h, d_src, K * sizeof(double), cudaMemcpyDeviceToHost));
        int bad = 0;
        for (int i = 0; i < K; i++) bad += h[i] != val(t, rank, i);
        if (bad) {
            fails++;
            printf("rank %d: FAIL get/%s from %d: %d of %d values wrong\n",
                   rank, NAME[t], target, bad, K);
        }
    }
    MPI_Win_unlock_all(win);

    // ---- flag: put + flush + flag, checked inside the target's kernel ----
    // Reachability from the put test above: skip what could not be reached,
    // and do not wait for a flag my source cannot send.
    {
        const int do_put  = put_rc[T_PUT_WARP] == MPI_SUCCESS;
        const int do_wait = all_rc[source * NPUT + T_PUT_WARP] == MPI_SUCCESS;
        for (int i = 0; i < K; i++) h[i] = val(NPUT, rank, i);
        CK(cudaMemcpy(d_src, h, K * sizeof(double), cudaMemcpyHostToDevice));
        unsigned long long* d_flagsrc;
        const unsigned long long flagval = rank + 1;
        CK(cudaMalloc((void**)&d_flagsrc, sizeof flagval));
        CK(cudaMemcpy(d_flagsrc, &flagval, sizeof flagval, cudaMemcpyHostToDevice));
        int clock_khz = 0;
        CK(cudaDeviceGetAttribute(&clock_khz, cudaDevAttrClockRate, dev));
        const long long timeout = (long long)clock_khz * 1000 * 10;   // about 10 s
        MPI_Barrier(MPI_COMM_WORLD);   // every flag is still 0
        MPI_Win_lock_all(0, win);
        flag_kernel<<<1, 32>>>(d_src, d_flagsrc, rank, target, source, flag_data0,
                               flag0, win_buf, dwin, do_put, do_wait, timeout, d_rc);
        CK(cudaMemcpy(h_rc, d_rc, 4 * sizeof(int), cudaMemcpyDeviceToHost));
        MPI_Win_unlock_all(win);
        if (!do_put) { skips++; printf("rank %d: SKIP flag -> %d: unreachable\n", rank, target); }
        check(h_rc[0] == MPI_SUCCESS, "flag test data put rc", h_rc[0], MPI_SUCCESS);
        check(h_rc[1] == MPI_SUCCESS, "flag test flag put rc", h_rc[1], MPI_SUCCESS);
        if (h_rc[2]) {
            fails++;
            printf("rank %d: FAIL flag from %d never arrived (10 s)\n", rank, source);
        } else if (h_rc[3]) {
            fails++;
            printf("rank %d: FAIL flag from %d arrived before its data: %d of %d "
                   "values missing\n", rank, source, h_rc[3], K);
        }
        cudaFree(d_flagsrc);
        MPI_Barrier(MPI_COMM_WORLD);
    }

    // ---- many blocks at once: put, then get back, per scope ----
    {
        double* d_multi;
        double* hm = (double*)malloc(MB_ELEMS * sizeof(double));
        CK(cudaMalloc((void**)&d_multi, MB_ELEMS * sizeof(double)));
        int mrc[NPUT], all_mrc[NPUT * 64];
        MPI_Win_lock_all(0, win);
        for (int t = 0; t < NPUT; t++) {
            const int n = MB_BLOCKS * (t == T_PUT_THREAD ? MB_THREADS :
                                       t == T_PUT_WARP ? MB_THREADS / 32 : 1) * MB_CHUNK[t];
            for (int i = 0; i < n; i++) hm[i] = mval(t, rank, i);
            CK(cudaMemcpy(d_multi, hm, n * sizeof(double), cudaMemcpyHostToDevice));
            CK(cudaMemset(d_rc, 0, 2 * sizeof(int)));
            multi_kernel<<<MB_BLOCKS, MB_THREADS>>>(d_multi, target, multi_disp(t, rank),
                                                    MB_CHUNK[t], dwin, SCOPE[t], 0, d_rc);
            CK(cudaMemcpy(h_rc, d_rc, 2 * sizeof(int), cudaMemcpyDeviceToHost));
            mrc[t] = h_rc[0];
            if (h_rc[0] == MPI_ERR_OTHER) {
                skips++;
                printf("rank %d: SKIP many-blocks put/%s -> %d: unreachable\n",
                       rank, NAME[t], target);
            } else {
                check(h_rc[0] == MPI_SUCCESS, "many-blocks put rc", h_rc[0], MPI_SUCCESS);
            }
            check(h_rc[1] == MPI_SUCCESS, "many-blocks flush rc", h_rc[1], MPI_SUCCESS);
        }
        MPI_Win_unlock_all(win);
        MPI_Barrier(MPI_COMM_WORLD);
        MPI_Allgather(mrc, NPUT, MPI_INT, all_mrc, NPUT, MPI_INT, MPI_COMM_WORLD);
        for (int t = 0; t < NPUT; t++) {
            if (all_mrc[source * NPUT + t] != MPI_SUCCESS) continue;
            const int n = MB_BLOCKS * (t == T_PUT_THREAD ? MB_THREADS :
                                       t == T_PUT_WARP ? MB_THREADS / 32 : 1) * MB_CHUNK[t];
            CK(cudaMemcpy(hm, win_buf + multi_disp(t, source), n * sizeof(double),
                          cudaMemcpyDeviceToHost));
            int bad = 0;
            for (int i = 0; i < n; i++) bad += hm[i] != mval(t, source, i);
            if (bad) {
                fails++;
                printf("rank %d: FAIL many-blocks put/%s from %d: %d of %d values wrong\n",
                       rank, NAME[t], source, bad, n);
            }
        }
        MPI_Win_lock_all(0, win);
        for (int t = 0; t < NPUT; t++) {
            if (mrc[t] != MPI_SUCCESS) continue;
            const int n = MB_BLOCKS * (t == T_PUT_THREAD ? MB_THREADS :
                                       t == T_PUT_WARP ? MB_THREADS / 32 : 1) * MB_CHUNK[t];
            CK(cudaMemset(d_multi, 0, MB_ELEMS * sizeof(double)));
            CK(cudaMemset(d_rc, 0, 2 * sizeof(int)));
            multi_kernel<<<MB_BLOCKS, MB_THREADS>>>(d_multi, target, multi_disp(t, rank),
                                                    MB_CHUNK[t], dwin, SCOPE[t], 1, d_rc);
            CK(cudaMemcpy(h_rc, d_rc, 2 * sizeof(int), cudaMemcpyDeviceToHost));
            check(h_rc[0] == MPI_SUCCESS, "many-blocks get rc", h_rc[0], MPI_SUCCESS);
            CK(cudaMemcpy(hm, d_multi, n * sizeof(double), cudaMemcpyDeviceToHost));
            int bad = 0;
            for (int i = 0; i < n; i++) bad += hm[i] != mval(t, rank, i);
            if (bad) {
                fails++;
                printf("rank %d: FAIL many-blocks get/%s <- %d: %d of %d values wrong\n",
                       rank, NAME[t], target, bad, n);
            }
        }
        MPI_Win_unlock_all(win);
        cudaFree(d_multi);
        free(hm);
    }

    int tot_fail = 0, tot_skip = 0;
    MPI_Reduce(&fails, &tot_fail, 1, MPI_INT, MPI_SUM, 0, MPI_COMM_WORLD);
    MPI_Reduce(&skips, &tot_skip, 1, MPI_INT, MPI_SUM, 0, MPI_COMM_WORLD);
    if (rank == 0)
        printf("RESULT np=%d %s fails=%d skips=%d\n", size,
               tot_fail ? "FAIL" : "PASS", tot_fail, tot_skip);

    MPI_Win_free(&win);   // also frees the device handle
    cudaFree(d_src); cudaFree(d_rc); cudaFree(win_buf); free(h);
    MPI_Comm_free(&node);
    MPI_Finalize();
    return tot_fail ? 1 : 0;
}
