#!/bin/bash
#SBATCH --job-name=bench_gdaki
#SBATCH --partition=h200x4
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=1
#SBATCH --time=00:30:00
#SBATCH --output=/lustre/nvwulf/home/vchotalia/mpiwrap/logs/bench_gdaki_%j.out

# Two nodes, one GPU each: GDAKI vs the same kernel through NVSHMEM's CPU
# proxy vs the host MPI path (see mpi-intercept/bench/bench_gdaki.cu). Submit with a
# snapshot of the sources, so edits made while the job waits cannot leak in:
#   S=build/gdaki_src_$(date +%Y%m%d_%H%M%S); mkdir -p $S
#   cp -r mpi-intercept $S/; git rev-parse HEAD > $S/HEAD; git diff > $S/diff
#   sbatch --export=ALL,SRC=$PWD/$S scripts/run_bench_gdaki.sbatch
# The modes run twice, in opposite orders, so drift over the job shows.
# MODES overrides the list (proxy is left out by default: it is 15-200x
# slower than everything else, measured in job 19801874).

set -uo pipefail
module load cuda12.8/toolkit/12.8.1
module load gcc/14.3.0
module load openmpi/gcc14.3/4.1.8

REPO=/lustre/nvwulf/home/vchotalia/mpiwrap
SRC=${SRC:?pass SRC=<snapshot dir holding mpi-intercept/> at submit time}
N=/lustre/nvwulf/software/nvidia/hpc_sdk/Linux_x86_64/25.3/comm_libs/12.8/nvshmem
WORK=$REPO/build/bench_gdaki_${SLURM_JOB_ID}
LOGS=$REPO/logs
export LD_LIBRARY_PATH=$N/lib:${LD_LIBRARY_PATH:-}
export UCX_LOG_LEVEL=error
unset UCX_TLS   # exporting it on nvwulf distorts MPI behaviour

echo "=== job=$SLURM_JOB_ID nodes=$SLURM_JOB_NODELIST date=$(date -Is) ==="
echo "src=$SRC head=$(cat "$SRC/HEAD" 2>/dev/null) diff_lines=$(wc -l < "$SRC/diff" 2>/dev/null)"
srun bash -c 'echo "$(hostname): $(lsmod | grep -c "^nvidia_peermem") nvidia_peermem; $(nvidia-smi --query-gpu=name,clocks.sm --format=csv,noheader)"'

mkdir -p "$WORK" && cd "$WORK" || exit 1
MPI_INC=$(mpicc --showme:incdirs | xargs -n1 printf -- '-I%s ')
MPI_LIB="$(mpicc --showme:libdirs | xargs -n1 printf -- '-L%s ') -lmpi"
I=$SRC/mpi-intercept
mpicxx -O2 -fPIC -shared -I"$CUDA_HOME/include" "$I/mpiwrap_ipc.cc" -o libmpiwrap.so \
    -L"$CUDA_HOME/lib64" -lcudart -lcuda || { echo "FATAL: interposer build"; exit 1; }
nvcc -O3 -std=c++17 -rdc=true -gencode arch=compute_90,code=sm_90 -DMPIW_GDAKI \
    -I"$I" -I"$N/include" $MPI_INC "$I/bench/bench_gdaki.cu" "$N/lib/libnvshmem_device.a" \
    -o bench_gdaki "$WORK/libmpiwrap.so" -Xlinker -rpath="$WORK" \
    -L"$N/lib" -lnvshmem_host $MPI_LIB -lcuda || { echo "FATAL: bench build"; exit 1; }
md5sum libmpiwrap.so bench_gdaki

run() {   # mode, pass number
    local mode=$1 pass=$2
    local full=$LOGS/bench_gdaki_${SLURM_JOB_ID}_${mode}_${pass}.full
    local xs=(-x LD_PRELOAD="$WORK/libmpiwrap.so" -x LD_LIBRARY_PATH -x UCX_LOG_LEVEL
              -x NVSHMEM_DEBUG=INFO)
    [ "$mode" = proxy ] && xs+=(-x NVSHMEM_IB_ENABLE_IBGDA=0)
    echo ""
    echo "### $mode, pass $pass ###"
    timeout 600 mpirun "${xs[@]}" -np 2 --map-by ppr:1:node ./bench_gdaki "$mode" > "$full" 2>&1
    local rc=$?
    grep -E "^# |^RESULT" "$full"
    # which NVSHMEM transport actually carried it (device modes)
    case $mode in gdaki|proxy|nv_*)
        echo "# NVSHMEM: $(grep -c 'NIC handler will be GPU' "$full") x 'NIC handler will be GPU'," \
             "$(grep -ci 'ibgda' "$full") ibgda lines, $(grep -ci 'proxy' "$full") proxy lines";;
    esac
    [ $rc = 0 ] || { echo "EXIT CODE $rc ($mode, pass $pass)$([ $rc = 124 ] && echo ': timed out')";
                     grep -a -E "rank [0-9]|ERROR|error|abort" "$full" | grep -v "^/dvs" | tail -5; }
}

MODES=${MODES:-gdaki nv_qall nv_q1 nv_fence nv_signal mpi mpi_nokernel}
for m in $MODES; do run $m 1; done
for m in $(echo $MODES | tr ' ' '\n' | tac); do run $m 2; done

echo ""
echo "=== done $(date -Is) ==="
