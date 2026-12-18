#!/bin/bash
# Submits the three sweeps of the cluster case set as separate jobs (results in results/cluster/).
# Usage (from the bandedtensor_study directory): bash cluster/submit.sh [mem, default 360G]
#
# Estimated peak memory (incl. output and coefficients) and floating point operations, k = 4, r = 10:
#                N_v=16   32      64       128       256
#   (A) B-spl.   0.1 GB  0.9 GB  14 GB    219 GB    3.5 TB  (excluded)
#   (B) B-spl.   <0.1    0.2     1.6      13        101 GB
#   (A) general  0.1     0.9     14       217       3.5 TB  (excluded)
#   (B) general  0.2     5.9     180      5.6 TB (excluded)
# r sweep (N_v = 64, r = 2..32): (A), (A) general up to 141 GB, (B) general 36-288 GB (r = 32: 578 GB, excluded).
# k sweep (N_v = 64, k = 2..8):  (A), (A) general 14 GB, (B) general 180 GB.
# Cases above 300 GB are excluded from the cluster case set (MEMCAP in counts.jl). The largest remaining
# case needs 288 GB, so the jobs need a budget (85 % of --mem) of at least 288 GB, i.e. --mem >= 340G.
# The most expensive runs are (A) general at N_v = 128 (1e15 flops) and (B) general at r = 16.
set -euo pipefail
MEM=${1:-360G}
cd "$(dirname "$0")/.."
mkdir -p results/cluster
julia --project=cluster -e 'using Pkg; Pkg.instantiate(); Pkg.precompile()'
for sw in N r k; do
  sbatch --job-name="collterm-complexity-$sw" --mem="$MEM" --time=24:00:00 cluster/measure.sbatch "$sw"
done
