#!/bin/bash
# Submits the convergence study on a SLURM cluster. For every N_v:
# two stage-1 jobs (boundary tensor of phi and of psi, in parallel) and one stage-2 job (solve), the latter with
# --dependency=afterok on both. Run from the rosenbluth_convergence directory:
#   bash cluster/submit.sh <boundary tensor dir> [N_v ...]      (default N_v: 16 24 32 48 64 80)
# Stage 1 skips tensors that already exist in <boundary tensor dir>, so resubmitting is safe.
#
# Expected sizes (8 N_v^5 bytes per tensor, Tphi + Tpsi per N_v; about 74 GB for all N_v):
#   N_v      16      24      32      48      64      80
#   2 T    17 MB  127 MB  537 MB  4.1 GB   17 GB   52 GB
set -euo pipefail

export BOUNDARYTENSOR_DIR=${1:?usage: submit.sh <boundary tensor dir> [N_v ...]}
shift
NVS=${*:-16 24 32 48 64 80}
mkdir -p "$BOUNDARYTENSOR_DIR" results/logs

"${JULIA:-julia}" --project=cluster -e 'using Pkg; Pkg.instantiate(); Pkg.precompile()'

for NV in $NVS; do
    JOBS=()
    for POT in phi psi; do
        JOBS+=($(sbatch --parsable --job-name="rosbluth-bt-$POT-N$NV" \
                 --export=ALL,POTENTIALS=$POT cluster/boundarytensors.sbatch "$NV"))
    done
    J2=$(sbatch --parsable --job-name="rosbluth-poisson-N$NV" \
         --dependency=afterok:"${JOBS[0]}":"${JOBS[1]}" cluster/poisson.sbatch "$NV")
    echo "N_v = $NV: stage 1 jobs ${JOBS[*]}, stage 2 job $J2"
done
