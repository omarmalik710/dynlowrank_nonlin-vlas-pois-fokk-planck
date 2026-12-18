#!/bin/bash
# One sweep of the complexity measurement (measure_counts.jl, case set "cluster") on one node.
# Submit through cluster/submit.sh, which sets the job name, memory and time per sweep, or directly:
#   sbatch --mem=360G --time=24:00:00 cluster/measure.sbatch <sweep> [kernels]
# Run from the bandedtensor_study directory. Adapt the partition/module lines to the cluster.
#SBATCH --job-name=collterm-complexity
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --exclusive
#SBATCH --output=results/cluster/%x_%j.log
##SBATCH --partition=<bigmem partition>
set -euo pipefail

SWEEP=${1:?usage: measure.sbatch <N|r|k> [kernels]}
KERNELS=${2:-B,A,Bgen,Agen}
# module load julia/1.13   # adapt, or put julia on PATH

# memory budget for the skip test: 85 % of the allocation (SLURM_MEM_PER_NODE is in MB)
MEM_GB=$(( ${SLURM_MEM_PER_NODE:?run inside a SLURM job with --mem} * 85 / 100 / 1000 ))
export CASESET=cluster MEM_GB
export JULIA_PROJECT="$PWD/cluster"
THREADS=${SLURM_CPUS_PER_TASK:-1}

echo "host $(hostname), sweep $SWEEP, kernels $KERNELS, $THREADS threads, budget $MEM_GB GB"
julia -t "$THREADS" measure_counts.jl "$SWEEP" "$KERNELS"
