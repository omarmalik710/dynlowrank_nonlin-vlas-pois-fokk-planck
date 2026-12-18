# Costs for evaluating C[V,V] and C[L,L]: reproducing the complexity figure

The figure compares the computational and storage costs of procedures (A) and
(B) for contracting the collision tensors with the coefficients, both for B-splines (banded T) and for a general basis (dense T).
It shows **measured values only**. The instrumented kernels are run once per case and record the
multiply-adds executed and the Float64 entries of the intermediate tensors allocated. Each
measurement is also checked against closed-form counts (`counts.jl`), but those counts are not plotted.

There are two case sets, defined in `CASESETS` in `counts.jl` (r = s, T = (T¹⁰⁰, T⁰¹⁰, T⁰⁰⁰)):

| case set | sweep | $N_v$ | order $k$ | rank $r$ |
|---|---|---|---|---|
| `local` (24 GB of RAM) | `N` | 16:8:128 | 4 | 10 |
| | `r` | 32 | 4 | 2, 4, 8, 16, 24, 32 |
| | `k` | 32 | 2:8 | 10 |
| `cluster` | `N` | 16, 32, 64, 128, 256 | 4 | 10 |
| | `r` | 64 | 4 | 2, 4, 8, 16, 32 |
| | `k` | 64 | 2:8 | 10 |

All commands are run from this directory (`bandedtensor_study/`).

## Requirements

- Julia 1.13.
- Local: the project environment in this directory, which provides BSplineKit, TensorOperations and
  PyPlot (matplotlib). Install it once with `julia --project=. -e 'using Pkg; Pkg.instantiate()'`.
  The measurements need about 24 GB of free RAM.
- Cluster: the minimal environment in `cluster/` (BSplineKit 0.19.3 and TensorOperations 5.8.4, no
  PyPlot). `cluster/submit.sh` instantiates it.

## Local run

### Step 1: measure

```bash
rm -f results/counts_measured.csv
for sw in N r k; do
  systemd-run --user --scope -q -p MemoryMax=24G -p MemorySwapMax=0 \
    julia --project=. -t 4 measure_counts.jl $sw
done
```

- The `systemd-run` wrapper caps memory at 24 GB, so a run cannot push the machine into swap.
  Without systemd, run `julia --project=. -t 4 measure_counts.jl $sw` directly.
- A kernel subset can be selected with a second argument, e.g. `measure_counts.jl N A,B`.
- Cases whose estimated peak memory exceeds `MEM_GB` (default 20 GB) are skipped and printed as
  `skipped`. Locally these are the N sweep above $N_v = 64$ for (A) and (A) general, and above
  $N_v = 40$ for (B) general. (B) B-spline runs at every case.
- Each case prints `EXACT` if the measurement equals the closed-form count, and `MISMATCH`
  otherwise. All 85 cases print `EXACT` (A: 20, B: 28, A general: 20, B general: 17).
- The script appends to `results/counts_measured.csv` and skips cases that are already there, so an
  interrupted run can be resumed. Delete the file for a fresh measurement.
- The kernels run for about 7 minutes in total on 4 threads.

### Step 2: plot

```bash
julia --project=. plot_complexity.jl
```

This writes:

- `figs/bsplines-vs-general_complexity.{svg,pdf,png}`: the 3×2 figure. The columns are floating point
  operations (2 per multiply-add) and storage of the intermediates; the rows are the N, r and k sweeps.
- `results/bsplines-vs-general_complexity_exponents.csv`: the fitted log-log slopes and the expected
  exponents.
- `results/bsplines-vs-general_complexity_extrapolated.csv`: the least-squares fit and the expected scaling (fitted to the same values) at the cases not measured.

Markers are measured values. The solid lines are least-squares power laws through the three largest
measured values of each variant, drawn over the whole sweep; where a variant was not measured
(memory), they give the extrapolated values. The grey dotted lines at the bottom of each panel show the
expected scalings (exponents `expo` in `plot_complexity.jl`), one line per exponent, starting from a
common point below all data.

The slopes are fitted over the three largest values of each sweep; the k slopes are fitted against
the bandwidth $2k-1$. The script warns if a measured value differs from its count.

## Cluster run (SLURM)

Clone the repository on the cluster, then from this directory:

```bash
bash cluster/submit.sh 360G      # memory per job; default 360G
```

- This instantiates `cluster/` and submits one job per sweep (`cluster/measure.sbatch`: 1 node,
  32 cores, exclusive, 24 h). Adapt the partition, `module load` and core count in
  `cluster/measure.sbatch` to the cluster.
- Each job sets `CASESET=cluster` and a memory budget of 85 % of its allocation, and writes
  `results/cluster/counts_measured_<sweep>.csv` and a log `results/cluster/<job name>_<job id>.log`.
  Resubmitting a sweep resumes it.
- The memory estimates per case are listed at the top of `cluster/submit.sh`. Variants above
  300 GB are excluded from the cluster case set (`MEMCAP` in `counts.jl`): (A) and (A) general at
  $N_v = 256$ (3.5 TB), (B) general at $N_v \ge 128$, and (B) general at $r = 32$ (578 GB). The
  largest remaining runs are (B) general at $r = 16$ (288 GB), (A) and (A) general at $N_v = 128$
  (about 220 GB; (A) general needs 1e15 flops), (B) general at $N_v = 64$ (180 GB), and (B) B-spline at
  $N_v = 256$ (101 GB). With 360 GB per job every remaining case runs.

Copy `results/cluster/*.csv` back and plot them with

```bash
julia --project=. plot_complexity.jl bsplines-vs-general_complexity_cluster results/cluster/*.csv
```

which writes `figs/bsplines-vs-general_complexity_cluster.*` and
`results/bsplines-vs-general_complexity_cluster_exponents.csv`. The axis labels take the fixed
parameters from the data.

## Tests

The kernels behind the figure are checked against dense `@tensor` contractions:

```bash
julia --project=. -t 4 tests_lstep1.jl     # (A), B-spline
julia --project=. -t 4 tests_general.jl    # (A) and (B), general basis
julia --project=. -t 4 tests.jl            # (B) and the other banded kernels
```

## Files

| file | role |
|---|---|
| `../groupbandedtensors.jl` | B-spline kernels (A) `apply_tensor_kron_v_lstep1!`, (B) `apply_tensor_kron_v_banded!`, `OpCounter` |
| `generalbasis.jl` | general-basis kernels `lstep1_general!` (A) and `lstep2_general!` (B) |
| `counts.jl` | case sets and closed-form counts, used to check the measurements; `julia --project=. counts.jl` writes them to `results/counts.csv` (`CASESET=cluster`: `results/counts_cluster.csv`) |
| `measure_counts.jl` | instrumented runs → `results/counts_measured.csv` or `results/cluster/counts_measured_<sweep>.csv` |
| `plot_complexity.jl` | figure and fitted slopes from the measured values |
| `cluster/Project.toml`, `cluster/Manifest.toml` | minimal Julia environment for the cluster |
| `cluster/measure.sbatch`, `cluster/submit.sh` | SLURM job for one sweep, and submission of all three |
