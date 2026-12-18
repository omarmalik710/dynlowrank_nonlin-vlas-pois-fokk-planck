#!/bin/bash
# Stage 2: B-spline (full boundary tensors) and Fourier solutions for one N_v
# (../poisson3D_fourier-vs-bsplines.jl <N_v>); appends the errors to results/convergence_N<N_v>.csv.
# The boundary tensors are memory-mapped and read once per potential (BLAS matrix product); FFTs and the
# conjugate gradient solver use the Julia threads. Adapt the #SBATCH lines to the cluster.
# Submit through cluster/submit.sh (after stage 1), or directly:
#   BOUNDARYTENSOR_DIR=<dir> sbatch cluster/poisson.sbatch <N_v>
# Run from the rosenbluth_convergence directory (results/logs must exist).
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=16
#SBATCH --mem-per-cpu=6GB
#SBATCH --job-name=rosbluth-poisson
#SBATCH --time=48:00:00
#SBATCH --account=myaccount
#SBATCH --mail-type=FAIL
#SBATCH --mail-user=myemail@mydomain.com
#SBATCH --output=results/logs/%x-%j.out
set -euo pipefail

NV=${1:?usage: poisson.sbatch <N_v>}
: "${BOUNDARYTENSOR_DIR:?set BOUNDARYTENSOR_DIR to the directory of the boundary tensors}"

export JULIA_PROJECT="$PWD/cluster"
export PLOTS=0 RESULTS_CSV="$PWD/results/convergence_N${NV}.csv"
THREADS=${SLURM_CPUS_PER_TASK:-1}
export OPENBLAS_NUM_THREADS=$THREADS   # the boundary-tensor product is a BLAS matrix product
HEAP_MB=$(( ${SLURM_MEM_PER_CPU:-6000} * THREADS * 85 / 100 ))
echo "host $(hostname), N_v = $NV, $THREADS threads, heap hint ${HEAP_MB}M, tensors from $BOUNDARYTENSOR_DIR"
rm -f "$RESULTS_CSV"
"${JULIA:-julia}" -t "$THREADS" --heap-size-hint="${HEAP_MB}M" ../poisson3D_fourier-vs-bsplines.jl "$NV"
