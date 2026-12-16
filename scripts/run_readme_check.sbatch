#!/bin/bash
#SBATCH --job-name=readme_check
#SBATCH --partition=h200x4
#SBATCH --nodes=1
#SBATCH --ntasks=2
#SBATCH --gpus=2
#SBATCH --mem=32G
#SBATCH --time=00:15:00
#SBATCH --output=/lustre/nvwulf/home/vchotalia/mpiwrap/logs/readme_check_%j.out

# Runs the build and test commands from mpi-intercept/README.md as written:
#   1. CMake: targets mpiwrap + test_ipc_win, then test_ipc_win at np=2
#   2. Plain mpicxx build of the interposer, same test against that .so
#   3. test_device_rma at np=2 (exercises MPIX_Win_get_device_handle)
# Builds from a snapshot so the shared build/ used by queued jobs is untouched.
#
# Submit:
#   sbatch --export=ALL,REV=$(git stash create) scripts/run_readme_check.sbatch

set -uo pipefail
module load cuda12.8/toolkit/12.8.1 openmpi/gcc14.3/4.1.8 gcc/14.3.0

REPO=/lustre/nvwulf/home/vchotalia/mpiwrap
REV=${REV:?pass REV=\$(git stash create) at submit time}
WORK=$REPO/build/readme_check_${SLURM_JOB_ID:-local}
export UCX_LOG_LEVEL=error
unset UCX_TLS
OK=1

echo "=== node=$(hostname) job=${SLURM_JOB_ID:-none} rev=$REV date=$(date -Is) ==="
nvidia-smi -L

mkdir -p $WORK && git -C $REPO archive $REV | tar -x -C $WORK && cd $WORK || exit 1

echo ""; echo "######## 1. CMake build (README) ########"
cmake -B build >build_cmake.log 2>&1 \
  && cmake --build build --target mpiwrap test_ipc_win -j8 >>build_cmake.log 2>&1 \
  || { tail -30 build_cmake.log; echo "FAIL: cmake build"; OK=0; }
if [ -f build/libmpiwrap.so ]; then
    ldd build/libmpiwrap.so | grep -E 'cuda|mpi|nvomp'
    timeout 300 mpirun -np 2 -x UCX_LOG_LEVEL -x LD_PRELOAD=$PWD/build/libmpiwrap.so \
        ./build/test_ipc_win 2>&1 | grep -v "NVML: Failed"
    rc=${PIPESTATUS[0]}; echo "test_ipc_win (cmake .so) exit=$rc"; [ $rc = 0 ] || OK=0
fi

echo ""; echo "######## 2. Plain mpicxx build (README) ########"
mpicxx -O2 -fPIC -shared -I$CUDA_HOME/include mpi-intercept/mpiwrap_ipc.cc \
    -o libmpiwrap.so -L$CUDA_HOME/lib64 -L$CUDA_HOME/lib64/stubs -lcudart -lcuda \
  || { echo "FAIL: mpicxx build"; OK=0; }
if [ -f libmpiwrap.so ]; then
    ldd libmpiwrap.so | grep -E 'cuda|mpi|nvomp'
    timeout 300 mpirun -np 2 -x UCX_LOG_LEVEL -x LD_PRELOAD=$PWD/libmpiwrap.so \
        ./build/test_ipc_win 2>&1 | grep -v "NVML: Failed"
    rc=${PIPESTATUS[0]}; echo "test_ipc_win (mpicxx .so) exit=$rc"; [ $rc = 0 ] || OK=0
fi

echo ""; echo "######## 3. Device RMA ########"
MPI_INC=$(mpicc --showme:incdirs | xargs -n1 printf -- '-I%s ')
MPI_LIB="$(mpicc --showme:libdirs | xargs -n1 printf -- '-L%s ') -lmpi"
nvcc -O3 -std=c++17 -gencode arch=compute_90,code=sm_90 -I mpi-intercept $MPI_INC \
    mpi-intercept/tests/test_device_rma.cu -o test_device_rma \
    $PWD/libmpiwrap.so -Xlinker -rpath=$PWD $MPI_LIB -lcuda \
  || { echo "FAIL: test_device_rma build"; OK=0; }
if [ -x test_device_rma ]; then
    timeout 300 mpirun -np 2 -x UCX_LOG_LEVEL -x LD_PRELOAD=$PWD/libmpiwrap.so \
        ./test_device_rma 2>&1 | grep -v "NVML: Failed"
    rc=${PIPESTATUS[0]}; echo "test_device_rma exit=$rc"; [ $rc = 0 ] || OK=0
fi

echo ""
[ $OK = 1 ] && echo "RESULT: README commands all worked" || echo "RESULT: FAILURES ABOVE"
