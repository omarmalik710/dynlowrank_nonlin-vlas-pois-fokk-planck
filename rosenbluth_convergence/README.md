# Convergence study: 3D Rosenbluth potentials, B-splines vs Fourier

Relative $L^2$ errors of $\varphi$, $\partial_{v_x}\varphi$, $\psi$, $\partial_{v_x}^2\psi$ and
$\partial_{v_x}\partial_{v_z}\psi$ for a Gaussian $f$ ($\gamma = 1$) on $[-6,6]^3$, for

- B-splines of order 4 with inhomogeneous Dirichlet data from the **full 5D boundary tensors**, and
- Fourier: periodic (shifted to the exact value at $v = 0$), and periodic on a 3× larger box (padded, shifted),

with $N_v = 16, 24, 32, 48, 64, 80$ B-splines and Fourier points per direction. All errors are
taken on the same evaluation grid of $193^3$ points (Fourier solutions are interpolated
trigonometrically), so different $N_v$ are compared on the same points.

The study runs in two stages:

1. `../boundarytensors3D_full.jl <N_v> <dir>` computes the boundary tensors
   $T_{xy0}[\ell',\ell,k_1,k_2,k_3] = \int B_{\ell'}(x_1) B_{\ell}(y_1) K\big((x_1,y_1,v_{min}),w\big) B_{k_1}(w_1) B_{k_2}(w_2) B_{k_3}(w_3)$
   with $K = 1/|v-w|$ ($\varphi$) and $K = |v-w|$ ($\psi$) on the face $v_z = v_{min}$, and stores them
   in `<dir>` as raw Float64 files `Tphi_xy0_order4_vmax6.0_N<N_v>.bin`, `Tpsi_...bin`. The other five
   faces follow by symmetry and are never stored.
2. `../poisson3D_fourier-vs-bsplines.jl <N_v>` with `BOUNDARYTENSOR_DIR=<dir>` loads
   them (memory-mapped), solves for $\varphi$ and $\psi$ with B-splines and Fourier, and appends the
   errors to `RESULTS_CSV`.

## Storage and cost

One tensor has $N_v^5$ entries ($8 N_v^5$ bytes). The quadrature costs about 31 µs per knot-segment
5-tuple and core ($(N_v-3)^5$ tuples, 4 Gauss points per segment and direction) and scales with the
number of threads (4.0× on 4 threads locally).

| $N_v$ | one tensor | $T_\varphi + T_\psi$ on disk | stage 1 RAM | stage 2 RAM | stage 1 time per tensor on 1 core |
|---|---|---|---|---|---|
| 16 | 8.4 MB | 17 MB | < 1 GB | < 1 GB | 11 s |
| 24 | 64 MB | 127 MB | < 1 GB | < 1 GB | 2 min |
| 32 | 268 MB | 537 MB | < 1 GB | < 2 GB | 10 min |
| 48 | 2.0 GB | 4.1 GB | ~ 3 GB | ~ 4 GB | 1.5 h |
| 64 | 8.6 GB | 17 GB | ~ 10 GB | ~ 12 GB | 6.8 h |
| 80 | 26 GB | 52 GB | ~ 28 GB | ~ 32 GB | 22 h |
| total | | **≈ 74 GB** | | | |

- Stage 1 runs one job per potential ($\varphi$, $\psi$) and holds that tensor in memory.
- Stage 2 memory-maps one tensor at a time and reads it once (one matrix product for all six
  faces). The Fourier part is small: the padded grid at $N_v = 80$ has $240^3$ points.

## Running on the cluster

Placeholder: `<bt dir>` is the directory for the boundary tensors (≈ 74 GB, e.g. on scratch).

### 1. Adapt the job scripts

Clone the repository on the cluster and adapt the `#SBATCH` lines of `cluster/boundarytensors.sbatch` and
`cluster/poisson.sbatch` (partition, account, e-mail address, CPUs, memory, time limit). Stage 1 uses all
CPUs as Julia threads, stage 2 uses them as BLAS and Julia threads. Julia gets a `--heap-size-hint` of 85 %
of the job memory. Logs are written to `results/logs/<job name>-<job id>.out`.

### 2. Set up Julia (once)

Julia 1.13 must be on the PATH; another executable can be set with `JULIA=...`. In `rosenbluth_convergence/`:

```bash
julia --project=cluster -e 'using Pkg; Pkg.instantiate(); Pkg.precompile()'
```

### 3. Smoke test (a few minutes)

```bash
bash cluster/submit.sh <bt dir> 16 24
```

Check `results/logs/` and `results/convergence_N16.csv`, `results/convergence_N24.csv`.

### 4. Submit all $N_v$

```bash
bash cluster/submit.sh <bt dir>
```

For every $N_v$ this submits two stage-1 jobs ($\varphi$ and $\psi$ in parallel) and stage 2 (with
`--dependency=afterok` on both). Stage 1
skips tensors that already exist, so a job that failed or hit the time limit is simply resubmitted
with the same command (or `bash cluster/submit.sh <bt dir> 80`).

### 5. Plot

With an environment that provides PyPlot, e.g. the one in the repository root:

```bash
julia --project=.. plot_convergence.jl
```

This writes `figs/rosenbluth_convergence.{svg,pdf,png}` (one panel per quantity, errors versus
$N_v$, dotted lines with the expected B-spline orders) and `results/rosenbluth_convergence_slopes.csv`.

## Running locally

From the repository root:

```bash
for n in 16 24 32; do julia --project=. -t 4 boundarytensors3D_full.jl $n; done   # writes to saveddata/boundarytensors_full
for n in 16 24 32; do
  RESULTS_CSV=results_local/convergence_N$n.csv julia --project=. -t 4 poisson3D_fourier-vs-bsplines.jl $n
done
julia --project=. rosenbluth_convergence/plot_convergence.jl $PWD/results_local/*.csv
```

`RESULTS_CSV` is appended to, so point it to a new file to keep the CSV files in `results/`. Note that
`plot_convergence.jl` always overwrites `figs/rosenbluth_convergence.*`. With `PLOTS=1`,
`poisson3D_fourier-vs-bsplines.jl` also writes slices of the potentials to `figs/*_N<N_v>.{svg,pdf,png}`.

## Normalization

As everywhere in the code, the potentials are computed from $\Delta\varphi = f$ and $\Delta\psi = \varphi$,
i.e. they are smaller by a factor $4\pi$ than those in the paper ($\Delta\varphi = 4\pi f$). The relative
errors do not depend on this factor.

## Files

| file | role |
|---|---|
| `../boundarytensors3D_full.jl` | stage 1: full boundary tensors $T_{xy0}$ for $\varphi$ and $\psi$ |
| `../poisson3D_fourier-vs-bsplines.jl` | stage 2: B-spline and Fourier solutions and errors (`<N_v>` argument) |
| `../inhomodirichlet.jl` | `BoundaryTensors3D_Rosbluth_Face`, `load_boundarytensors_rosbluth_full`, `compute_boundcoefs!` for one face |
| `../splines.jl` | `integrate_bsplines_gaussquad2_threaded!` (multithreaded 5D quadrature) |
| `cluster/` | Julia environment, SLURM scripts for both stages, `submit.sh` |
| `plot_convergence.jl` | figure and slopes from `results/convergence_N*.csv` |
| `results/` | errors for all $N_v$ and fitted slopes |
| `figs/` | convergence figure and slices of the potentials for $N_v = 64$ |
