#!/bin/bash
#SBATCH --job-name=verify_unavail
#SBATCH --partition=h200x8
#SBATCH --nodelist=h200x8-04
#SBATCH --nodes=1
#SBATCH --ntasks=8
#SBATCH --gpus=8
#SBATCH --time=01:00:00
#SBATCH --output=/lustre/nvwulf/home/vchotalia/mpiwrap/logs/verify_unavail_%j.out

# A/B check for "shared_query reports an unavailable peer as size 0, not an
# error". OLD = the tree before the change, NEW = the tree with it. Every run
# is done with both, and the summary at the end compares them.
#
# The change must not alter any result, so the test is OLD == NEW, not "the
# answer is right". That matters at np=8 on this node: the stencil's
# cross-island MPI fallback has never produced the right answer here (L2
# 0.6600931148, jobs 90162/92654; the np=2 isolation run 96753 hung). That bug
# is open and unrelated; this job only shows the change leaves it as it was.
#
# h200x8-04 is required: its GPUs form two NVLink islands (0-3 | 4-7), so np=8
# makes ranks 3 and 4 unavailable to each other and exercises the new path.
#
# Submit (NEW_REV snapshots the working tree, so later edits don't leak in):
#   sbatch --export=ALL,NEW_REV=$(git stash create) \
#          scripts/jobs/winipc/run_verify_unavailable.sbatch
# OLD_REV defaults to e340c00, the commit before the change.
#
# The build steps below use the layout of that era (mpi-intercept/, stencil/,
# transpose/, LULESH/ at the top). A NEW_REV from after the December 2026
# reorganization (winipc/, apps/) needs them updated first.

set -uo pipefail
module load cuda12.8/toolkit/12.8.1 openmpi/gcc14.3/4.1.8 gcc/14.3.0

REPO=/lustre/nvwulf/home/vchotalia/mpiwrap
OLD_REV=${OLD_REV:-e340c00}
NEW_REV=${NEW_REV:?pass NEW_REV=\$(git stash create) at submit time}
WORK=$REPO/build/verify_unavail_${SLURM_JOB_ID:-local}
ARCH="-gencode arch=compute_90,code=sm_90"
T=300   # seconds per mpirun; a cross-island fallback has hung here before
export UCX_LOG_LEVEL=error
unset UCX_TLS

echo "=== node=$(hostname) job=${SLURM_JOB_ID:-none} date=$(date -Is) ==="
echo "=== OLD=$(git -C $REPO log -1 --format='%h %s' $OLD_REV) ==="
echo "=== NEW=$NEW_REV ==="
nvidia-smi -L
nvidia-smi --query-gpu=index,reset_status.reset_required --format=csv 2>/dev/null
nvidia-smi topo -m 2>&1 | head -10

MPI_INC=$(mpicc --showme:incdirs | xargs -n1 printf -- '-I%s ')
MPI_LIB="$(mpicc --showme:libdirs | xargs -n1 printf -- '-L%s ') -lmpi"

# ---------------------------------------------------------------- build
build_tree() {   # $1 = old|new, $2 = rev
    local D=$WORK/$1
    mkdir -p $D/src $D/bin
    git -C $REPO archive $2 | tar -x -C $D/src || return 1
    cd $D/src

    # Interposer: plain C++, never nvcc (see scripts/build/build_mpiwrap.sh)
    mpicxx -O3 -shared -fPIC mpi-intercept/mpiwrap_ipc.cc -o $D/bin/libmpiwrap.so \
        -I$CUDA_HOME/include -L$CUDA_HOME/lib64 -lcudart -lcuda || return 1
    echo "$1 libmpiwrap.so md5 $(md5sum $D/bin/libmpiwrap.so | cut -d' ' -f1)"

    sed "s/const int N = [0-9]*/const int N = 1024/; \
         s/const int TOTAL_W = [0-9]*/const int TOTAL_W = 1024/" \
        stencil/stencil_ipc.cu > $D/stencil_1024.cu
    nvcc -O3 $ARCH $MPI_INC $D/stencil_1024.cu -o $D/bin/stencil $MPI_LIB || return 1

    for M in 0 1; do
        nvcc -O3 $ARCH -DCOMM_MODE=$M -DACCUMULATE=1 $MPI_INC \
            transpose/transpose_ipc.cu -o $D/bin/transpose_m$M $MPI_LIB || return 1
    done

    for B in test_device_rma bench_device_rma; do
        nvcc -O3 -std=c++17 $ARCH -I mpi-intercept $MPI_INC \
            mpi-intercept/$B.cu -o $D/bin/$B \
            $D/bin/libmpiwrap.so -Xlinker -rpath=$D/bin $MPI_LIB -lcuda || return 1
    done

    (cd LULESH/cuda/src && make -j8 lulesh_mpiwrap lulesh_mpiwrap_rp >/dev/null) || return 1
    cp LULESH/cuda/src/lulesh_mpiwrap LULESH/cuda/src/lulesh_mpiwrap_rp $D/bin/
}

for V in old new; do
    REV=$OLD_REV; [ $V = new ] && REV=$NEW_REV
    echo "--- building $V ($REV) ---"
    build_tree $V $REV || { echo "FATAL: $V build failed"; exit 1; }
done
cd $WORK

# ---------------------------------------------------------------- run
# run NAME NP CMD...   -> $WORK/{old,new}/NAME.log, full output also echoed
run() {
    local NAME=$1 NP=$2; shift 2
    for V in old new; do
        local B=$WORK/$V/bin
        echo ""
        echo "############ $NAME [$V] np=$NP ############"
        STENCIL_WARMUP=20 timeout -k 30 $T \
            mpirun -np $NP -x STENCIL_WARMUP -x UCX_LOG_LEVEL \
            -x LD_PRELOAD=$B/libmpiwrap.so $B/"$@" 2>&1 \
            | grep -v "NVML: Failed" | tee $WORK/$V/$NAME.log
        echo "exit=${PIPESTATUS[0]}" | tee -a $WORK/$V/$NAME.log
    done
}

run stencil_np4      4 stencil
run stencil_np8      8 stencil
run transpose_m0_np4 4 transpose_m0 20 4096
run transpose_m1_np4 4 transpose_m1 20 4096
run transpose_m0_np8 8 transpose_m0 20 4096
run transpose_m1_np8 8 transpose_m1 20 4096
run lulesh_np8       8 lulesh_mpiwrap    -s 45 -i 200
run lulesh_rp_np8    8 lulesh_mpiwrap_rp -s 45 -i 200
run device_rma_np8   8 test_device_rma
run bench_rma_np4    4 bench_device_rma
run bench_rma_np8    8 bench_device_rma   # ranks 3, 7: target unavailable

# ---------------------------------------------------------------- compare
# Only the lines that carry a result or a transport decision; timings vary.
key() {
    grep -E "Global L2|not IPC-reachable|Solution validates|ERROR|peers not IPC|Final Origin Energy|SKIP|RESULT|FAIL|unreachable|exit=" "$1" \
        | grep -v "^\[winipc\]" | sed 's/^\[Rank [0-9]*\] //' | sort
}
echo ""
echo "======================================================================"
echo "SUMMARY: OLD vs NEW (result lines, transport decisions, exit codes)"
echo "======================================================================"
ALL=1
for F in $WORK/old/*.log; do
    N=$(basename $F .log)
    if diff <(key $F) <(key $WORK/new/$N.log) >/dev/null; then
        printf "%-18s SAME\n" $N
    else
        printf "%-18s DIFFERENT\n" $N; ALL=0
        diff <(key $F) <(key $WORK/new/$N.log) | sed 's/^/    /'
    fi
done
echo ""
echo "stencil np=4 L2 (must be 5.1449605829):"
grep -h "Global L2" $WORK/{old,new}/stencil_np4.log
echo "new [winipc] lines must say 'unavailable (size 0)':"
grep -h "^\[winipc\]" $WORK/new/*.log | sort | uniq -c
[ $ALL = 1 ] && echo "RESULT: OLD == NEW everywhere" || echo "RESULT: DIFFERENCES ABOVE"
