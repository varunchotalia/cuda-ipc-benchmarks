#!/bin/bash
#SBATCH --job-name=gdaki_rma
#SBATCH --partition=h200x4
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=2
#SBATCH --gpus-per-node=2
#SBATCH --time=00:20:00
#SBATCH --output=/lustre/nvwulf/home/vchotalia/mpiwrap/logs/gdaki_rma_%j.out

# Device-initiated RMA to peers on other nodes (GDAKI, via NVSHMEM IBGDA):
# mpi-intercept/tests/test_gdaki_rma.cu. Submit with a snapshot of the sources, so
# edits made while the job waits in the queue do not leak in:
#   S=build/gdaki_src_$(date +%Y%m%d_%H%M%S); mkdir -p $S
#   cp -r mpi-intercept $S/; git rev-parse HEAD > $S/HEAD; git diff > $S/diff
#   sbatch --export=ALL,SRC=$PWD/$S scripts/run_gdaki_rma.sbatch
# One node also works (--nodes=1): only the single-node runs happen then.
#
# Runs:
#   A. 2 nodes, 1 rank each           every peer through the NIC
#   B. 2 nodes, 2 ranks each          NVLink inside a node, NIC across
#   C. 1 node, WINIPC_GDAKI=force,    NIC loopback on one node
#      NVSHMEM_DISABLE_P2P=1
#   D. 1 node, WINIPC_GDAKI=force     NVLink peers mapped by NVSHMEM
#   E. the existing same-node test, built WITHOUT -DMPIW_GDAKI (regression)

set -uo pipefail
module load cuda12.8/toolkit/12.8.1
module load gcc/14.3.0
module load openmpi/gcc14.3/4.1.8

REPO=/lustre/nvwulf/home/vchotalia/mpiwrap
SRC=${SRC:?pass SRC=<snapshot dir holding mpi-intercept/> at submit time}
N=/lustre/nvwulf/software/nvidia/hpc_sdk/Linux_x86_64/25.3/comm_libs/12.8/nvshmem
WORK=$REPO/build/gdaki_rma_${SLURM_JOB_ID}
LOGS=$REPO/logs
export LD_LIBRARY_PATH=$N/lib:${LD_LIBRARY_PATH:-}
export UCX_LOG_LEVEL=error
unset UCX_TLS   # exporting it on nvwulf distorts MPI behaviour

echo "=== job=$SLURM_JOB_ID nodes=$SLURM_JOB_NODELIST date=$(date -Is) ==="
echo "src=$SRC head=$(cat "$SRC/HEAD" 2>/dev/null) diff_lines=$(wc -l < "$SRC/diff" 2>/dev/null)"
srun --ntasks-per-node=1 bash -c 'echo "$(hostname): $(lsmod | grep -c "^nvidia_peermem") nvidia_peermem, $(nvidia-smi -L | wc -l) GPUs"'

mkdir -p "$WORK" && cd "$WORK" || exit 1
MPI_INC=$(mpicc --showme:incdirs | xargs -n1 printf -- '-I%s ')
MPI_LIB="$(mpicc --showme:libdirs | xargs -n1 printf -- '-L%s ') -lmpi"
I=$SRC/mpi-intercept
mpicxx -O2 -fPIC -shared -I"$CUDA_HOME/include" "$I/mpiwrap_ipc.cc" -o libmpiwrap.so \
    -L"$CUDA_HOME/lib64" -lcudart -lcuda || { echo "FATAL: interposer build"; exit 1; }
nvcc -O3 -std=c++17 -rdc=true -gencode arch=compute_90,code=sm_90 -DMPIW_GDAKI \
    -I"$I" -I"$N/include" $MPI_INC "$I/tests/test_gdaki_rma.cu" "$N/lib/libnvshmem_device.a" \
    -o test_gdaki_rma "$WORK/libmpiwrap.so" -Xlinker -rpath="$WORK" \
    -L"$N/lib" -lnvshmem_host $MPI_LIB -lcuda || { echo "FATAL: gdaki test build"; exit 1; }
nvcc -O3 -std=c++17 -gencode arch=compute_90,code=sm_90 -I"$I" $MPI_INC \
    "$I/tests/test_device_rma.cu" -o test_device_rma "$WORK/libmpiwrap.so" \
    -Xlinker -rpath="$WORK" $MPI_LIB -lcuda || { echo "FATAL: device test build"; exit 1; }
md5sum libmpiwrap.so test_gdaki_rma test_device_rma

# label, extra env (space-separated K=V, or -), then mpirun options
run() {
    local label=$1 envs=$2; shift 2
    local full=$LOGS/gdaki_rma_${SLURM_JOB_ID}_${label%%.*}.full
    local xs=(-x LD_PRELOAD="$WORK/libmpiwrap.so" -x LD_LIBRARY_PATH -x UCX_LOG_LEVEL
              -x NVSHMEM_DEBUG=INFO)
    if [ "$envs" != "-" ]; then for kv in $envs; do xs+=(-x "$kv"); done; fi
    echo ""
    echo "### $label ###  (full output: $full)"
    timeout 240 mpirun "${xs[@]}" "$@" > "$full" 2>&1
    local rc=$?
    # the lines that decide the verdict, plus anything that looks like trouble
    grep -E "RESULT|FAIL|peers [0-9]|^\[winipc\]|IBGDA|ibgda|transport|abort|Abort|error|ERROR|WARN|Segmentation|timed out" "$full" \
        | grep -v "UCX  WARN" | head -60
    [ $rc = 0 ] || echo "EXIT CODE $rc ($label)$([ $rc = 124 ] && echo ': timed out')"
}

FIRST=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -1)
if [ "${SLURM_NNODES:-1}" -ge 2 ]; then
    run "A. 2 nodes x 1 rank: all NIC" - -np 2 --map-by ppr:1:node ./test_gdaki_rma
    run "B. 2 nodes x 2 ranks: NVLink + NIC" - -np 4 --map-by ppr:2:node ./test_gdaki_rma
fi
run "C. 1 node, P2P off: NIC loopback" "WINIPC_GDAKI=force NVSHMEM_DISABLE_P2P=1" \
    -np 2 --host "$FIRST:2" ./test_gdaki_rma
run "D. 1 node, P2P on: NVLink via NVSHMEM" "WINIPC_GDAKI=force" \
    -np 2 --host "$FIRST:2" ./test_gdaki_rma
run "E. same-node test without GDAKI" - -np 2 --host "$FIRST:2" ./test_device_rma

echo ""
echo "=== done $(date -Is) ==="
