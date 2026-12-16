#!/bin/bash
# Verification: every halo-exchange variant runs the full sedov problem
# (-s 45 to t=0.01, ~3145 iterations) and must reproduce the staged
# baseline's reported Final Origin Energy.
#SBATCH --job-name=lulesh_verify
#SBATCH --partition=h200x8
#SBATCH --nodes=1
#SBATCH --ntasks=8
#SBATCH --gpus=8
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --output=lulesh_verify_%j.out
# h200x8-03 is the only H200 SXM node (NVSwitch all-to-all); the others are
# NVL with bridged NVLink groups. Pin to it so results are comparable
# run-to-run; drop this line to benchmark the NVL nodes instead.
#SBATCH --nodelist=h200x8-03

module load cuda12.8/toolkit/12.8.0 openmpi/gcc14.3/4.1.8 gcc/14.3.0 2>/dev/null || \
module load cuda12.8/toolkit/12.8.1 openmpi/gcc14.3/4.1.8 gcc/14.3.0

set -euo pipefail

export NVSHMEM_HOME=/lustre/nvwulf/software/nvidia/hpc_sdk/Linux_x86_64/25.3/comm_libs/12.8/nvshmem
export LD_LIBRARY_PATH=$NVSHMEM_HOME/lib:$LD_LIBRARY_PATH
export NVSHMEM_BOOTSTRAP=MPI
# UCX_TLS is deliberately NOT pinned -- see the matching comment in
# run_lulesh.sbatch. Briefly: the "broken CUDA-introspection path" rationale
# was wrong, and restricting UCX_TLS harms host-staged MPI while fabricating a
# lazy-connection penalty for CUDA-aware MPI. UCX defaults are authoritative.
export UCX_LOG_LEVEL=error

# Build the interposer from source rather than trusting the checked-out
# artifact. The .so is gitignored, so the tree can carry a binary built from
# anything -- two hand-built copies had already drifted apart, and different
# harnesses loaded different ones. build_mpiwrap.sh builds WinIPC, exports
# MPIWRAP_LIB and
# prints the build's provenance (md5 + interposed symbol list) into this job's
# log, so "which binary produced this number" is answerable afterwards.
# It must run BEFORE the variant loop so a compile error costs a minute
# instead of the whole slot.
source ~/mpiwrap/scripts/build/build_mpiwrap.sh

cd ~/mpiwrap/apps/LULESH/cuda/src
make -j8 all

# h200x8-03 is H200 SXM (NVSwitch); -01/02/04 are H200 NVL (bridged) --
# numbers are only comparable within the same node type
echo "Node: $(hostname)"
nvidia-smi topo -m

SIZE=45
VARIANTS="staged gpumpi shmwin ipc ipc_rp mpiwrap mpiwrap_rp nvshmem direct"
declare -A ENERGY ELAPSED FOM

for V in $VARIANTS; do
    echo ""
    echo "=== LULESH $V: 8 ranks, 8 GPUs, -s $SIZE, full run to t=0.01 ==="
    case $V in
        mpiwrap|mpiwrap_rp) PRELOAD="-x LD_PRELOAD=$MPIWRAP_LIB" ;;
        *)                  PRELOAD="" ;;
    esac
    mpirun -np 8 $PRELOAD -x UCX_LOG_LEVEL \
        ./lulesh_$V -s $SIZE 2>&1 | tee run_$V.tmp \
        || echo "RUN FAILED: $V"
    ENERGY[$V]=$(awk '/Final Origin Energy/{print $5}' run_$V.tmp)
    ELAPSED[$V]=$(awk '/Elapsed time/{print $4}' run_$V.tmp)
    FOM[$V]=$(awk '/FOM/{print $3}' run_$V.tmp)
    rm -f run_$V.tmp
done

echo ""
echo "==================================================================="
echo "LULESH verification: 8 ranks / 8x H200, -s $SIZE, full run"
echo "==================================================================="

# Reference energy = the most common non-empty value across variants, not
# hardcoded to staged -- so if staged (or any single variant) crashes, the
# remaining variants are still checked against each other instead of all
# being mislabeled MISMATCH against an empty baseline.
REFERENCE=$(for V in $VARIANTS; do echo "${ENERGY[$V]}"; done \
            | grep -v '^$' | sort | uniq -c | sort -rn | head -1 | awk '{print $2}')

printf "%-12s %-16s %-12s %-12s %s\n" "variant" "energy" "elapsed(s)" "FOM(z/s)" "check"
PASS=1
for V in $VARIANTS; do
    CHECK="MATCH"
    if [ -z "${ENERGY[$V]}" ]; then
        CHECK="FAILED (no energy reported)"; PASS=0
    elif [ -z "$REFERENCE" ]; then
        CHECK="UNKNOWN (no variant produced energy)"; PASS=0
    elif [ "${ENERGY[$V]}" != "$REFERENCE" ]; then
        CHECK="MISMATCH"; PASS=0
        # direct's atomicAdd changes summation order; tiny deviation possible
        [ "$V" == "direct" ] && CHECK="MISMATCH(atomics?)"
    fi
    printf "%-12s %-16s %-12s %-12s %s\n" "$V" "${ENERGY[$V]}" "${ELAPSED[$V]}" "${FOM[$V]}" "$CHECK"
done
echo "==================================================================="
echo "Reference energy (consensus across variants): ${REFERENCE:-none}"
[ $PASS -eq 1 ] && echo "ALL VARIANTS: PASS" || echo "CHECK OUTPUT ABOVE"
