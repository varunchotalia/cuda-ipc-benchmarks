// test_gdaki_rma.cu - device-initiated Put/Get to peers on other nodes (GDAKI)
//
// Build with -DMPIW_GDAKI -rdc=true and NVSHMEM (see scripts/jobs/gdaki/run_gdaki_rma.sbatch):
//   LD_PRELOAD=$WINIPC_LIB mpirun -np 2 --map-by ppr:1:node ./test_gdaki_rma
// On one node, WINIPC_GDAKI=force NVSHMEM_DISABLE_P2P=1 sends every peer
// through the NIC too.
//
// Every rank targets rank+1 and is targeted by rank-1:
//   1. put, then flush, at thread / warp / block scope; the target checks it
//   2. get back what it put, at the same three scopes
//   3. put + flush + flag: the target's kernel spins on the flag and checks
//      the data while the origin's kernel may still be running. Over the NIC
//      a finished kernel does NOT mean its puts have landed, so this is the
//      case flush exists for.
//   4. the same put and get from a plain cudaMalloc buffer, registered with
//      MPIX_Gdaki_register_buffer (origin buffers outside the window)
//   5. a put past the end of a NIC target's window: MPI_ERR_RMA_RANGE
//   6. small puts: 1, 2, 4 and 8 bytes at each scope, which MPIX_Put sends
//      inside the NIC request (inline), plus one misaligned 4-byte put that
//      must take the normal path. The target checks the value and that the
//      rest of its 8-byte slot is untouched.
// Ends with one "RESULT" line from rank 0, with how many peers each rank
// reached through the NIC.
#include <mpi.h>
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include "../include/winipc_device.cuh"

#define K 1024   // doubles per region

enum { S_THREAD, S_WARP, S_BLOCK, NSCOPE };
static const int   SCOPE[NSCOPE]   = {MPIX_SCOPE_THREAD, MPIX_SCOPE_WARP, MPIX_SCOPE_BLOCK};
static const int   THREADS[NSCOPE] = {1, 32, 256};
static const char* NAME[NSCOPE]    = {"thread", "warp", "block"};
enum { T_FLAG = NSCOPE, T_REG, NTEST };   // value tags beyond the scopes

// Small-put cases: k < 12 is SMALL_BYTES[k % 4] bytes at scope k / 4; the last
// is 4 bytes at thread scope from a misaligned origin (offset 2).
#define NSMALL 13
static const int SMALL_BYTES[4] = {1, 2, 4, 8};
static int small_bytes(int k) { return k < 12 ? SMALL_BYTES[k % 4] : 4; }
static int small_scope(int k) { return k < 12 ? k / 4 : S_THREAD; }
static int small_off(int k)   { return k < 12 ? 0 : 2; }
static unsigned long long small_val(int src, int k) {   // masked to the size
    unsigned long long v = 0x0123456789ABCDEFull ^
                           (0x9E3779B97F4A7C15ull * (unsigned long long)(src * NSMALL + k + 1));
    const int b = small_bytes(k);
    return b == 8 ? v : v & ((1ull << (8 * b)) - 1);
}

__host__ __device__ static double val(int test, int src, int i) {
    return src * 100000.0 + test * 10000.0 + i + 0.5;
}

// Window layout, in doubles (disp_unit 8). P = comm size.
struct Layout {
    int P;
    __host__ __device__ MPI_Aint put(int s, int src) const { return ((MPI_Aint)s * P + src) * K; }  // [NSCOPE][P]
    __host__ __device__ MPI_Aint flagdata(int src)   const { return ((MPI_Aint)NSCOPE * P + src) * K; }
    __host__ __device__ MPI_Aint reg(int src)        const { return ((MPI_Aint)(NSCOPE + 1) * P + src) * K; }
    __host__ __device__ MPI_Aint flag(int src)       const { return (MPI_Aint)(NSCOPE + 2) * P * K + src; }
    __host__ __device__ MPI_Aint src()               const { return (MPI_Aint)(NSCOPE + 2) * P * K + P; }  // K
    __host__ __device__ MPI_Aint get(int s)          const { return src() + K + (MPI_Aint)s * K; }       // NSCOPE*K
    __host__ __device__ MPI_Aint flagsrc()           const { return get(NSCOPE); }                       // 1
    __host__ __device__ MPI_Aint small(int src)      const { return flagsrc() + 1 + (MPI_Aint)src * NSMALL; }  // [P][NSMALL]
    __host__ __device__ MPI_Aint smallsrc()          const { return small(P); }                          // NSMALL
    __host__ __device__ MPI_Aint total()             const { return smallsrc() + NSMALL; }
};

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

// One warp. Put my data to target, flush, then put the flag. Then wait for
// my own source's flag and check its data, in the same kernel.
// out: [0] put rc, [1] flag rc, [2] 1 if the flag never came, [3] bad values
__global__ void flag_kernel(const double* src, const unsigned long long* flagsrc,
                            int me, int target, int source, Layout L,
                            double* win_base, MPI_Win dwin, long long timeout,
                            int* out) {
    const unsigned lane = threadIdx.x;
    int r = MPIX_Put(src, K, MPIX_ABI_DOUBLE, target, L.flagdata(me), K,
                     MPIX_ABI_DOUBLE, dwin, MPIX_SCOPE_WARP);
    MPIX_Win_flush_all(dwin, MPIX_SCOPE_WARP);   // data has landed at target...
    int f = MPI_SUCCESS;
    if (lane == 0) {                             // ...before the flag is sent
        f = MPIX_Put(flagsrc, 1, MPIX_ABI_UINT64_T, target, L.flag(me), 1,
                     MPIX_ABI_UINT64_T, dwin, MPIX_SCOPE_THREAD);
        MPIX_Win_flush_all(dwin, MPIX_SCOPE_THREAD);
    }
    __syncwarp();

    volatile unsigned long long* flag =
        (volatile unsigned long long*)(win_base + L.flag(source));
    int timed_out = 0;
    if (lane == 0) {
        const long long t0 = clock64();
        while (*flag != (unsigned long long)(source + 1))
            if (clock64() - t0 > timeout) { timed_out = 1; break; }
    }
    timed_out = __shfl_sync(0xffffffff, timed_out, 0);
    __threadfence();   // read the data only after seeing the flag

    int bad = 0;
    if (!timed_out) {
        volatile double* d = win_base + L.flagdata(source);
        for (int i = lane; i < K; i += 32) bad += d[i] != val(T_FLAG, source, i);
    }
    for (int o = 16; o > 0; o >>= 1) bad += __shfl_down_sync(0xffffffff, bad, o);
    if (lane == 0) { out[0] = r; out[1] = f; out[2] = timed_out; out[3] = bad; }
}

__global__ void small_kernel(const void* origin, int bytes, int target, MPI_Aint disp,
                             MPI_Win dwin, int scope, int* rc) {
    const MPI_Datatype dt = bytes == 1 ? MPIX_ABI_UINT8_T  : bytes == 2 ? MPIX_ABI_UINT16_T :
                            bytes == 4 ? MPIX_ABI_UINT32_T : MPIX_ABI_UINT64_T;
    int r = MPIX_Put(origin, 1, dt, target, disp, 1, dt, dwin, scope);
    int f = MPIX_Win_flush_all(dwin, scope);
    if (threadIdx.x == 0) { rc[0] = r; rc[1] = f; }
}

__global__ void range_kernel(int target, MPI_Aint past_end, MPI_Win dwin,
                             const double* src, int* rc) {
    rc[0] = MPIX_Put(src, 1, MPIX_ABI_DOUBLE, target, past_end, 1,
                     MPIX_ABI_DOUBLE, dwin, MPIX_SCOPE_THREAD);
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
    MPI_Comm_free(&node);
    CK(cudaGetDeviceCount(&ndev));
    const int dev = lrank % ndev;
    CK(cudaSetDevice(dev));
    if (size < 2) {
        if (rank == 0) fprintf(stderr, "run with at least 2 ranks\n");
        MPI_Abort(MPI_COMM_WORLD, 1);
    }

    int fails = 0;
    auto fail = [&](const char* fmt, auto... a) {
        fails++;
        printf("rank %d: FAIL ", rank);
        printf(fmt, a...);
        printf("\n");
        fflush(stdout);
    };

    const Layout L{size};
    const int target = (rank + 1) % size, source = (rank - 1 + size) % size;

    MPI_Info info;
    MPI_Info_create(&info);
    MPI_Info_set(info, "cuda_ipc", "1");
    double* base = nullptr;
    MPI_Win win;
    MPI_Win_allocate(L.total() * sizeof(double), sizeof(double), info,
                     MPI_COMM_WORLD, &base, &win);
    CK(cudaMemset(base, 0, L.total() * sizeof(double)));
    CK(cudaDeviceSynchronize());
    // Nobody may put into a window its owner has not finished zeroing. Over
    // NVLink a put can land before the target's memset (job 19797943, run D).
    MPI_Barrier(MPI_COMM_WORLD);

    char s[16];
    snprintf(s, sizeof s, "%d", dev);
    MPI_Info_set(info, "device_id", s);
    MPI_Win dwin;
    int rc = MPIX_Win_get_device_handle(win, info, &dwin);
    MPI_Info_free(&info);
    if (rc != MPI_SUCCESS) {
        fprintf(stderr, "rank %d: MPIX_Win_get_device_handle returned %d\n", rank, rc);
        MPI_Abort(MPI_COMM_WORLD, 1);
    }

    // Which transport does each peer use? Read the handle back.
    mpiw_dev_win hw;
    CK(cudaMemcpy(&hw, (void*)dwin, sizeof hw, cudaMemcpyDeviceToHost));
    int* tran = (int*)malloc(size * sizeof(int));
    CK(cudaMemcpy(tran, hw.transport, size * sizeof(int), cudaMemcpyDeviceToHost));
    char line[512];
    int len = snprintf(line, sizeof line, "rank %d (%s, dev %d): peers", rank,
                       getenv("SLURMD_NODENAME") ? getenv("SLURMD_NODENAME") : "?", dev);
    for (int p = 0; p < size && len < (int)sizeof line - 16; p++)
        if (p != rank)
            len += snprintf(line + len, sizeof line - len, " %d:%s", p,
                            tran[p] == MPIX_TRANSPORT_NIC ? "NIC" :
                            tran[p] == MPIX_TRANSPORT_IPC ? "NVLink" : "none");
    printf("%s\n", line);
    fflush(stdout);
    const int nic_to_target = tran[target] == MPIX_TRANSPORT_NIC;
    for (int p = 0; p < size; p++)
        if (p != rank && tran[p] == MPIX_TRANSPORT_NONE)
            fail("peer %d unreachable on a GDAKI window", p);

    int *d_rc, h_rc[4];
    CK(cudaMalloc((void**)&d_rc, 4 * sizeof(int)));
    double* h = (double*)malloc(K * sizeof(double));
    double* src = base + L.src();   // origin buffer inside the window

    // ---- 1. put + flush, per scope ----
    MPI_Win_lock_all(0, win);
    for (int t = 0; t < NSCOPE; t++) {
        for (int i = 0; i < K; i++) h[i] = val(t, rank, i);
        CK(cudaMemcpy(src, h, K * sizeof(double), cudaMemcpyHostToDevice));
        put_kernel<<<1, THREADS[t]>>>(src, target, L.put(t, rank), dwin, SCOPE[t], d_rc);
        CK(cudaMemcpy(h_rc, d_rc, 2 * sizeof(int), cudaMemcpyDeviceToHost));
        if (h_rc[0] != MPI_SUCCESS || h_rc[1] != MPI_SUCCESS)
            fail("put/%s -> %d: rc %d, flush rc %d", NAME[t], target, h_rc[0], h_rc[1]);
    }
    MPI_Win_unlock_all(win);
    MPI_Barrier(MPI_COMM_WORLD);
    for (int t = 0; t < NSCOPE; t++) {
        CK(cudaMemcpy(h, base + L.put(t, source), K * sizeof(double), cudaMemcpyDeviceToHost));
        int bad = 0;
        for (int i = 0; i < K; i++) bad += h[i] != val(t, source, i);
        if (bad) fail("put/%s from %d: %d of %d values wrong (first %g, want %g)",
                      NAME[t], source, bad, K, h[0], val(t, source, 0));
    }

    // ---- 2. get back what I put, per scope ----
    MPI_Win_lock_all(0, win);
    for (int t = 0; t < NSCOPE; t++) {
        double* dst = base + L.get(t);
        get_kernel<<<1, THREADS[t]>>>(dst, target, L.put(t, rank), dwin, SCOPE[t], d_rc);
        CK(cudaMemcpy(h_rc, d_rc, 2 * sizeof(int), cudaMemcpyDeviceToHost));
        if (h_rc[0] != MPI_SUCCESS || h_rc[1] != MPI_SUCCESS)
            fail("get/%s <- %d: rc %d, flush rc %d", NAME[t], target, h_rc[0], h_rc[1]);
        CK(cudaMemcpy(h, dst, K * sizeof(double), cudaMemcpyDeviceToHost));
        int bad = 0;
        for (int i = 0; i < K; i++) bad += h[i] != val(t, rank, i);
        if (bad) fail("get/%s <- %d: %d of %d values wrong (first %g, want %g)",
                      NAME[t], target, bad, K, h[0], val(t, rank, 0));
    }
    MPI_Win_unlock_all(win);

    // ---- 3. put + flush + flag, checked inside the target's kernel ----
    for (int i = 0; i < K; i++) h[i] = val(T_FLAG, rank, i);
    CK(cudaMemcpy(src, h, K * sizeof(double), cudaMemcpyHostToDevice));
    const unsigned long long flagval = rank + 1;
    unsigned long long* flagsrc = (unsigned long long*)(base + L.flagsrc());
    CK(cudaMemcpy(flagsrc, &flagval, sizeof flagval, cudaMemcpyHostToDevice));
    int clock_khz = 0;
    CK(cudaDeviceGetAttribute(&clock_khz, cudaDevAttrClockRate, dev));
    const long long timeout = (long long)clock_khz * 1000 * 10;   // about 10 s
    MPI_Barrier(MPI_COMM_WORLD);   // everyone's flag is still 0
    MPI_Win_lock_all(0, win);
    flag_kernel<<<1, 32>>>(src, flagsrc, rank, target, source, L, base, dwin,
                           timeout, d_rc);
    CK(cudaMemcpy(h_rc, d_rc, 4 * sizeof(int), cudaMemcpyDeviceToHost));
    MPI_Win_unlock_all(win);
    if (h_rc[0] != MPI_SUCCESS || h_rc[1] != MPI_SUCCESS)
        fail("flag test -> %d: put rc %d, flag rc %d", target, h_rc[0], h_rc[1]);
    if (h_rc[2]) fail("flag test: flag from %d never arrived (10 s)", source);
    else if (h_rc[3]) fail("flag test: flag from %d arrived but %d of %d values "
                           "were not there yet", source, h_rc[3], K);
    MPI_Barrier(MPI_COMM_WORLD);

    // ---- 4. origin buffer outside the window, registered ----
    double* d_reg;
    CK(cudaMalloc((void**)&d_reg, K * sizeof(double)));
    int reg_rc = MPIX_Gdaki_register_buffer(d_reg, K * sizeof(double));
    if (reg_rc != MPI_SUCCESS) fail("MPIX_Gdaki_register_buffer returned %d", reg_rc);
    int all_reg = 0;
    MPI_Allreduce(&reg_rc, &all_reg, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
    if (all_reg == MPI_SUCCESS) {
        for (int i = 0; i < K; i++) h[i] = val(T_REG, rank, i);
        CK(cudaMemcpy(d_reg, h, K * sizeof(double), cudaMemcpyHostToDevice));
        MPI_Win_lock_all(0, win);
        put_kernel<<<1, 32>>>(d_reg, target, L.reg(rank), dwin, MPIX_SCOPE_WARP, d_rc);
        CK(cudaMemcpy(h_rc, d_rc, 2 * sizeof(int), cudaMemcpyDeviceToHost));
        MPI_Win_unlock_all(win);
        if (h_rc[0] != MPI_SUCCESS) fail("registered put -> %d: rc %d", target, h_rc[0]);
        MPI_Barrier(MPI_COMM_WORLD);
        CK(cudaMemcpy(h, base + L.reg(source), K * sizeof(double), cudaMemcpyDeviceToHost));
        int bad = 0;
        for (int i = 0; i < K; i++) bad += h[i] != val(T_REG, source, i);
        if (bad) fail("registered put from %d: %d of %d values wrong", source, bad, K);

        CK(cudaMemset(d_reg, 0, K * sizeof(double)));
        MPI_Win_lock_all(0, win);
        get_kernel<<<1, 32>>>(d_reg, target, L.reg(rank), dwin, MPIX_SCOPE_WARP, d_rc);
        CK(cudaMemcpy(h_rc, d_rc, 2 * sizeof(int), cudaMemcpyDeviceToHost));
        MPI_Win_unlock_all(win);
        if (h_rc[0] != MPI_SUCCESS) fail("registered get <- %d: rc %d", target, h_rc[0]);
        CK(cudaMemcpy(h, d_reg, K * sizeof(double), cudaMemcpyDeviceToHost));
        bad = 0;
        for (int i = 0; i < K; i++) bad += h[i] != val(T_REG, rank, i);
        if (bad) fail("registered get <- %d: %d of %d values wrong", target, bad, K);
        MPIX_Gdaki_unregister_buffer(d_reg);
    }
    cudaFree(d_reg);

    // ---- 5. bounds check on a NIC target ----
    range_kernel<<<1, 1>>>(target, L.total(), dwin, src, d_rc);
    CK(cudaMemcpy(h_rc, d_rc, sizeof(int), cudaMemcpyDeviceToHost));
    if (h_rc[0] != MPI_ERR_RMA_RANGE)
        fail("put past the end of %d's window: rc %d, want MPI_ERR_RMA_RANGE (%d)",
             target, h_rc[0], MPI_ERR_RMA_RANGE);

    // ---- 6. small puts (sent inline over the NIC) ----
    {
        unsigned char o[NSMALL * 8] = {0};
        for (int k = 0; k < NSMALL; k++) {
            const unsigned long long v = small_val(rank, k);
            memcpy(o + k * 8 + small_off(k), &v, small_bytes(k));   // little-endian
        }
        char* osrc = (char*)(base + L.smallsrc());
        CK(cudaMemcpy(osrc, o, sizeof o, cudaMemcpyHostToDevice));
        MPI_Barrier(MPI_COMM_WORLD);
        MPI_Win_lock_all(0, win);
        for (int k = 0; k < NSMALL; k++) {
            const int t = small_scope(k);
            small_kernel<<<1, THREADS[t]>>>(osrc + k * 8 + small_off(k), small_bytes(k),
                                            target, L.small(rank) + k, dwin, SCOPE[t], d_rc);
            CK(cudaMemcpy(h_rc, d_rc, 2 * sizeof(int), cudaMemcpyDeviceToHost));
            if (h_rc[0] != MPI_SUCCESS || h_rc[1] != MPI_SUCCESS)
                fail("small put %d B/%s%s -> %d: rc %d, flush rc %d", small_bytes(k),
                     NAME[t], small_off(k) ? " misaligned" : "", target, h_rc[0], h_rc[1]);
        }
        MPI_Win_unlock_all(win);
        MPI_Barrier(MPI_COMM_WORLD);
        unsigned long long got[NSMALL];
        CK(cudaMemcpy(got, base + L.small(source), sizeof got, cudaMemcpyDeviceToHost));
        for (int k = 0; k < NSMALL; k++)   // value in the low bytes, the rest still 0
            if (got[k] != small_val(source, k))
                fail("small put %d B/%s%s from %d: slot holds 0x%llx, want 0x%llx",
                     small_bytes(k), NAME[small_scope(k)], small_off(k) ? " misaligned" : "",
                     source, got[k], small_val(source, k));
    }

    int tot_fail = 0, tot_nic = 0;
    MPI_Reduce(&fails, &tot_fail, 1, MPI_INT, MPI_SUM, 0, MPI_COMM_WORLD);
    MPI_Reduce(&nic_to_target, &tot_nic, 1, MPI_INT, MPI_SUM, 0, MPI_COMM_WORLD);
    if (rank == 0)
        printf("RESULT np=%d %s fails=%d nic_targets=%d/%d\n", size,
               tot_fail ? "FAIL" : "PASS", tot_fail, tot_nic, size);

    MPI_Win_free(&win);
    cudaFree(d_rc); free(h); free(tran);
    MPI_Finalize();
    return tot_fail ? 1 : 0;
}
