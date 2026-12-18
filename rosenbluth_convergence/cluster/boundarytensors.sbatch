#!/bin/bash
# Stage 1: full 5D boundary tensor(s) for one N_v (../boundarytensors3D_full.jl), on one node
# (2 x 24 cores, 384 GB in our runs; adapt the #SBATCH lines to the cluster). The quadrature is
# compute-bound and runs on all CPUs of the job as Julia threads; the tensor of one potential is held
# in memory (8 N_v^5 bytes) and then written.
# Submit through cluster/submit.sh, which computes phi and psi in two parallel jobs, or directly:
#   BOUNDARYTENSOR_DIR=<dir> sbatch --export=ALL,POTENTIALS=phi cluster/boundarytensors.sbatch <N_v>
# Run from the rosenbluth_convergence directory (results/logs must exist).
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=48
#SBATCH --mem-per-cpu=2GB
#SBATCH --job-name=rosbluth-bt
#SBATCH --time=48:00:00
#SBATCH --account=myaccount
#SBATCH --mail-type=FAIL
#SBATCH --mail-user=myemail@mydomain.com
#SBATCH --output=results/logs/%x-%j.out
set -euo pipefail

NV=${1:?usage: boundarytensors.sbatch <N_v>}
: "${BOUNDARYTENSOR_DIR:?set BOUNDARYTENSOR_DIR to the directory for the boundary tensors}"
export POTENTIALS=${POTENTIALS:-phi,psi}

export JULIA_PROJECT="$PWD/cluster"
THREADS=${SLURM_CPUS_PER_TASK:-1}
export OPENBLAS_NUM_THREADS=1     # BLAS is not used by the quadrature; the threads are Julia threads
# keep the Julia heap below the allocation: 85 % of it (SLURM_MEM_PER_CPU is in MB)
HEAP_MB=$(( ${SLURM_MEM_PER_CPU:-2000} * THREADS * 85 / 100 ))
echo "host $(hostname), N_v = $NV, potentials $POTENTIALS, $THREADS threads, heap hint ${HEAP_MB}M, tensors in $BOUNDARYTENSOR_DIR"
"${JULIA:-julia}" -t "$THREADS" --heap-size-hint="${HEAP_MB}M" ../boundarytensors3D_full.jl "$NV" "$BOUNDARYTENSOR_DIR"
