#!/bin/bash
#SBATCH --job-name=win_setup
#SBATCH --partition=h200x8
#SBATCH --nodelist=h200x8-03
#SBATCH --nodes=1
#SBATCH --time=00:30:00
#SBATCH --output=/lustre/nvwulf/home/vchotalia/mpiwrap/logs/win_setup_%j.out

# Window construction cost on the H200 SXM node (h200x8-03: NVSwitch, every
# GPU pair reachable): plain MPI window vs hand-written CUDA IPC vs WinIPC
# with the delivery probe on and off. Replaces the talk's "about 97 ms" line,
# which came from LULESH job 61540, before the probe existed.
#
# NP is the job's task count. One job per NP, so the 4-GPU run does not wait
# for the whole node:
#   sbatch --ntasks=4 --gpus=4 --export=ALL,REV=$(git rev-parse HEAD) \
#          scripts/jobs/winipc/run_win_setup.sbatch
#   sbatch --ntasks=8 --gpus=8 --export=ALL,REV=$(git rev-parse HEAD) \
#          scripts/jobs/winipc/run_win_setup.sbatch
#
# Builds the interposer and the benchmark from REV in a private directory, so
# later edits and the shared build/ used by other queued jobs do not leak in.
# Each mode runs in its own process TRIALS times, so "first" (rep 0) has more
# than one sample.

set -uo pipefail
module load cuda12.8/toolkit/12.8.1 openmpi/gcc14.3/4.1.8 gcc/14.3.0

REPO=/lustre/nvwulf/home/vchotalia/mpiwrap
REV=${REV:?pass REV=\$(git rev-parse HEAD) at submit time}
NP=${SLURM_NTASKS:?run under sbatch with --ntasks}
REPS=${REPS:-20}
TRIALS=${TRIALS:-3}
SIZES=${SIZES:-"4194304 268435456"}
WORK=$REPO/build/win_setup_${SLURM_JOB_ID}
export UCX_LOG_LEVEL=error
unset UCX_TLS   # exporting it on nvwulf distorts MPI setup costs

echo "=== node=$(hostname) job=$SLURM_JOB_ID rev=$REV np=$NP reps=$REPS" \
     "trials=$TRIALS sizes=\"$SIZES\" date=$(date -Is) ==="
nvidia-smi -L
nvidia-smi topo -m

mkdir -p $WORK && git -C $REPO archive $REV | tar -x -C $WORK && cd $WORK || exit 1
mpicxx -O2 -fPIC -shared -I$CUDA_HOME/include winipc/mpiwrap_ipc.cc \
    -o libmpiwrap.so -L$CUDA_HOME/lib64 -lcudart -lcuda \
  || { echo "FAIL: interposer build"; exit 1; }
MPI_INC=$(mpicc --showme:incdirs | xargs -n1 printf -- '-I%s ')
MPI_LIB="$(mpicc --showme:libdirs | xargs -n1 printf -- '-L%s ') -lmpi"
nvcc -O2 -std=c++17 -gencode arch=compute_90,code=sm_90 $MPI_INC \
    winipc/bench/bench_win_setup.cu -o bench_win_setup $MPI_LIB -ldl \
  || { echo "FAIL: benchmark build"; exit 1; }
md5sum libmpiwrap.so bench_win_setup

run() {   # label, then the rest of the mpirun command line
    local label=$1; shift
    echo ""
    echo "--- $label ---"
    timeout 600 mpirun -np $NP -x UCX_LOG_LEVEL "$@" 2>&1 \
        | grep -v "NVML: Failed\|mca_coll_hcoll"
    local rc=${PIPESTATUS[0]}
    [ $rc = 0 ] || echo "FAILED: $label exit=$rc"
}

PRE="-x LD_PRELOAD=$WORK/libmpiwrap.so"
for t in $(seq 1 $TRIALS); do
  for B in $SIZES; do
    run "trial $t bytes $B host"   ./bench_win_setup host   $REPS $B
    run "trial $t bytes $B manual" ./bench_win_setup manual $REPS $B
    run "trial $t bytes $B winipc verify=1" $PRE -x WINIPC_VERIFY_PEERS=1 \
        ./bench_win_setup winipc $REPS $B
    run "trial $t bytes $B winipc verify=0" $PRE -x WINIPC_VERIFY_PEERS=0 \
        ./bench_win_setup winipc $REPS $B
  done
done

echo ""
echo "=== done $(date -Is) ==="
