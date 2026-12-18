#!/bin/bash
#SBATCH --job-name=gdaki_jitter
#SBATCH --partition=h200x4
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=1
#SBATCH --time=00:30:00
#SBATCH --output=/lustre/nvwulf/home/vchotalia/mpiwrap/logs/gdaki_jitter_%j.out

# Why do GPU-initiated 2 MiB transfers jump between ~100 us and 170-260 us
# from one measurement to the next, while host MPI stays at 92-98 us?
# (jobs 19806951, 19813876, 19813952, 19814263). Raw NVSHMEM modes only, so
# WinIPC's own code is out of the picture. Each setting changes one thing:
#   base   NVSHMEM defaults (1 shared DCI, 2 RC QPs per PE, relaxed ordering off)
#   ro     NVSHMEM_IB_ENABLE_RELAXED_ORDERING=1 (UCX, which MPI uses, turns
#          PCIe relaxed ordering on by itself where it helps)
#   rc1    NVSHMEM_IBGDA_NUM_RC_PER_PE=1: every block on one RC queue
#   rc32   NVSHMEM_IBGDA_NUM_RC_PER_PE=32: one RC queue per block
# Settings are interleaved round-robin, REPS times, so drift over the job hits
# all of them alike. Host MPI runs alongside as the steady control. Also
# records the GPU/NIC topology and who else was on the nodes.
# Submit with a source snapshot, as run_bench_gdaki.sbatch describes:
#   sbatch --export=ALL,SRC=$PWD/$S scripts/jobs/gdaki/run_gdaki_jitter.sbatch
# Add --exclusive to rule out other jobs sharing the node's single NIC.

set -uo pipefail
module load cuda12.8/toolkit/12.8.1
module load gcc/14.3.0
module load openmpi/gcc14.3/4.1.8

REPO=/lustre/nvwulf/home/vchotalia/mpiwrap
SRC=${SRC:?pass SRC=<snapshot dir holding winipc/> at submit time}
REPS=${REPS:-4}
N=/lustre/nvwulf/software/nvidia/hpc_sdk/Linux_x86_64/25.3/comm_libs/12.8/nvshmem
WORK=$REPO/build/gdaki_jitter_${SLURM_JOB_ID}
LOGS=$REPO/logs/gdaki_jitter_${SLURM_JOB_ID}
export LD_LIBRARY_PATH=$N/lib:${LD_LIBRARY_PATH:-}
export UCX_LOG_LEVEL=error
unset UCX_TLS   # exporting it on nvwulf distorts MPI behaviour

echo "=== job=$SLURM_JOB_ID nodes=$SLURM_JOB_NODELIST date=$(date -Is) exclusive=$(scontrol show job $SLURM_JOB_ID | grep -o 'OverSubscribe=[A-Z]*') ==="
echo "src=$SRC head=$(cat "$SRC/HEAD" 2>/dev/null) diff_lines=$(wc -l < "$SRC/diff" 2>/dev/null)"

echo ""
echo "### topology (per node) ###"
srun bash -c 'echo "--- $(hostname) CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
  nvidia-smi --query-gpu=index,pci.bus_id,name,clocks.sm,clocks.max.sm,pstate --format=csv,noheader
  nvidia-smi topo -m 2>/dev/null | sed -n "1,12p"
  lscpu | grep -E "Model name|NUMA node[0-9]"
  for d in /sys/class/infiniband/*; do echo "$(basename $d): $(readlink -f $d/device | sed "s|.*/||") numa=$(cat $d/device/numa_node) speed=$(cat $d/ports/1/rate 2>/dev/null)"; done
  lspci -vvv -s $(basename $(readlink -f /sys/class/infiniband/mlx5_0/device)) 2>/dev/null | grep -E "RlxdOrd|MaxReadReq|LnkSta:" | head -4'
echo "--- ucx relaxed ordering: $(ucx_info -c 2>/dev/null | grep -i RELAXED)"

others() {   # other jobs on my nodes right now
    for n in $(scontrol show hostnames "$SLURM_JOB_NODELIST"); do
        echo "# others on $n: $(squeue -h -w $n -o '%i:%b' | grep -v "^$SLURM_JOB_ID:" | tr '\n' ' ')"
    done
}
others

mkdir -p "$WORK" "$LOGS" && cd "$WORK" || exit 1
MPI_INC=$(mpicc --showme:incdirs | xargs -n1 printf -- '-I%s ')
MPI_LIB="$(mpicc --showme:libdirs | xargs -n1 printf -- '-L%s ') -lmpi"
I=$SRC/winipc
mpicxx -O2 -fPIC -shared -I"$CUDA_HOME/include" "$I/winipc.cc" -o libwinipc.so \
    -L"$CUDA_HOME/lib64" -lcudart -lcuda || { echo "FATAL: interposer build"; exit 1; }
nvcc -O3 -std=c++17 -rdc=true -gencode arch=compute_90,code=sm_90 -DMPIW_GDAKI \
    -I"$I" -I"$N/include" $MPI_INC "$I/bench/bench_gdaki.cu" "$N/lib/libnvshmem_device.a" \
    -o bench_gdaki "$WORK/libwinipc.so" -Xlinker -rpath="$WORK" \
    -L"$N/lib" -lnvshmem_host $MPI_LIB -lcuda || { echo "FATAL: bench build"; exit 1; }
md5sum libwinipc.so bench_gdaki

declare -A ENV=(
    [base]=""
    [ro]="NVSHMEM_IB_ENABLE_RELAXED_ORDERING=1"
    [rc1]="NVSHMEM_IBGDA_NUM_RC_PER_PE=1"
    [rc32]="NVSHMEM_IBGDA_NUM_RC_PER_PE=32"
)
SETTINGS="base ro rc1 rc32"

run() {   # setting, mode, rep
    local set=$1 mode=$2 rep=$3
    local full=$LOGS/${set}_${mode}_${rep}.full
    local xs=(-x LD_PRELOAD="$WORK/libwinipc.so" -x LD_LIBRARY_PATH -x UCX_LOG_LEVEL -x NVSHMEM_DEBUG=INFO)
    for kv in ${ENV[$set]}; do xs+=(-x "$kv"); done
    timeout 300 mpirun "${xs[@]}" -np 2 --map-by ppr:1:node ./bench_gdaki "$mode" > "$full" 2>&1
    local rc=$?
    # 2 MiB rows only, tagged with the setting and rep
    grep -E "^RESULT .* 2097152 " "$full" | sed "s/^RESULT/JIT $set $rep/"
    [ $rc = 0 ] || echo "EXIT CODE $rc ($set $mode rep $rep)"
}

echo ""
echo "# JIT setting rep mode blocks bytes iters rtt_us oneway_us GB/s ok"
for rep in $(seq 1 "$REPS"); do
    for set in $SETTINGS; do
        for mode in nv_signal nv_qall; do run $set $mode $rep; done
    done
    run base mpi $rep
    others
done

echo ""
echo "# which RC/DCI counts NVSHMEM actually used, per setting"
for set in $SETTINGS; do
    echo "$set: $(grep -h -o 'Creating [0-9]* [A-Z]* QPs[^"]*' $LOGS/${set}_nv_qall_1.full | sort | uniq -c | tr '\n' ';')" \
         "relaxed: $(grep -h -i -c 'relaxed' $LOGS/${set}_nv_qall_1.full)"
done

echo ""
echo "=== done $(date -Is) ==="
