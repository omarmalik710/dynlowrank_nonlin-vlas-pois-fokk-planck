# dynlowrank_nonlin-vlas-pois-fokk-planck

This repository contains the code used in the paper on a dynamical low-rank approximation of the non-linear
Vlasov–Poisson–Fokker–Planck (VPFP) equation with the collision term in Rosenbluth form: a rank-adaptive BUG
integrator with a Fourier basis in position space and a B-spline finite element basis in velocity space.

## Requirements

Julia 1.13. The packages are listed in `Project.toml`; install them once with

```bash
julia --project=. -e 'using Pkg; Pkg.instantiate()'
```

The plotting scripts use PyPlot (matplotlib), and PlotlyJS for the isosurfaces. The studies in `rosenbluth_convergence/` and
`bandedtensor_study/` have their own environments with fixed package versions.

## Outline

```
├── MatrixBUG3D_gFP_script.jl                          main script: VPFP simulations
├── MatrixBUG3D_gFP_script_extract_plotdata.jl         extracts the plotted values from the simulation results
├── MatrixBUG3D_gFP_script_examine_output_*.jl         draw the figures from the extracted values
├── MatrixBUG3D_gFP_script_examine_output.jl           loads all results of a single run
├── plotdata/                                          extracted values of the simulations in the paper
├── boundarytensors3D_bsplines.jl                      boundary tensors for the simulations
├── MatrixBUG3D_gFP_script_generate_timesteps.jl, run_script_cluster.sh, submit_job.sh    SLURM jobs
├── splines.jl, fourier.jl, twoparticle3D.jl, ...      solver modules, see below
├── boundarytensors3D_full.jl, poisson3D_fourier-vs-bsplines.jl, rosenbluth_convergence/
│                                                      convergence of the Rosenbluth potentials
├── groupbandedtensors.jl, bandedtensor_study/         costs for evaluating the collision term
├── poisson1D_fourier-vs-bsplines.jl                   1D Poisson equation, B-splines vs. Fourier
└── tests/
```

The solver consists of modules that the scripts load with `include`. They build on each other from top to bottom:

| File | Content |
|---|---|
| `splines.jl` | B-spline bases and their evaluation, Galerkin matrices and tensors, Gauss quadrature, conjugate gradient solver |
| `structs.jl` | domains, low-rank representation $f = \sum_{ij} X_i S_{ij} V_j$ |
| `fourier.jl` | gradient, Hessian and Poisson solver in the Fourier basis |
| `innerproducts.jl`, `coefficients.jl` | coefficients of the $K$-, $L$- and $S$-steps |
| `helperfuncs.jl` | energy, $L^2$ errors, projections of $f$ |
| `initialize.jl` | domains, B-spline bases, initial values |
| `integrators.jl` | Runge–Kutta time integrators for the substeps |
| `inhomodirichlet.jl` | boundary tensors, Poisson solver with inhomogeneous Dirichlet boundary conditions |
| `twoparticle3D.jl` | BUG integrators (fixed and adaptive rank), Rosenbluth potentials |

`groupbandedtensors.jl` is independent of them. It contains contractions of the collision tensors that exploit the band structure.

## Workflow: from the simulation to the figures

The values shown in the figures are stored in `plotdata/`, so that **the figures can be drawn without running any simulation**
(step 4). The complete workflow is:

```
boundarytensors3D_bsplines.jl  →  MatrixBUG3D_gFP_script.jl  →  ..._extract_plotdata.jl  →  ..._examine_output_*.jl
      BOUNDARYTENSOR_DIR                SAVEDDATA_DIR                PLOTDATA_DIR               FIGURES_DIR
 (saveddata/boundarytensors)             (saveddata)                  (plotdata)                  (figs)
```

The environment variables set the directories to which the steps write and from which the next step reads; the defaults are in
brackets. The complete simulation results are too large for this repository.

**1. Boundary tensors.** The boundary values of the Rosenbluth potentials require precomputed tensors for each B-spline order
$k$ and number of B-splines $N_v$:

```bash
julia --project=. -t 8 boundarytensors3D_bsplines.jl <k> <N_v>
```

This saves four tensors with $8 N_v^5$ bytes each, i.e. 0.2 GB for $N_v = 30$ and 6.2 GB for $N_v = 60$. The main script loads
all four into memory.

**2. Simulation.** Set the test case (`testcase`) and the parameters at the top of `MatrixBUG3D_gFP_script.jl`,
including the number of BLAS threads, and run

```bash
julia --project=. MatrixBUG3D_gFP_script.jl [<Nstart> <Nend>]
```

Without arguments, all time steps are computed. The results are saved every 50 (equilibrium: 100) time steps and at the end, in
a folder whose name contains the parameters, e.g.

```
saveddata/linear-landau-damping3D_rosbluth_adaptrank_order3_vmax8.0_Nx323232_Nvknots292929_T10_dt0.005_knudsInv4.0pi_tolrank1.0e-5_tolcg1.0e-5/
```

| File (`.jld`, key `"data"`) | Content |
|---|---|
| `energy_fMu` | norm $\|\mathbf{E}\|$ of the electric field for each time step, starting with the initial value; the electric energy is half its square |
| `masses`, `ranks`, `L2errors` | mass, rank and $\|f(t_n)-f(t_{n-1})\|$ for each time step |
| `timestamps` | time steps at which the projections below were saved |
| `fMu_vprojcoefs_timestamps`, `fMu_xvprojcoefs_timestamps` | B-spline coefficients of the projections of $f$ onto $\mathbf{v}$ and onto $(x,v_x,v_y)$ |
| `PhiMu_vProjCoefs_timestamps`, `PsiMu_vProjCoefs_timestamps` | the same for the Rosenbluth potentials, projected onto $\mathbf{v}$ |
| `fMu_checkpoint`, `Ncheckpoint` | low-rank factors of $f$ at the last saved time step, and its number |

To continue an interrupted run, start the script again with `<Nstart>` = `Ncheckpoint` + 1; $f$ is then loaded from the
checkpoint.

On a SLURM cluster, a long run can be split into consecutive jobs. Adapt the `#SBATCH` lines in `submit_job.sh` and the number of
time steps in `MatrixBUG3D_gFP_script_generate_timesteps.jl`, then

```bash
julia MatrixBUG3D_gFP_script_generate_timesteps.jl   # writes the ranges of time steps to Ns.txt
./run_script_cluster.sh submit_job.sh job.sh MatrixBUG3D_gFP_script.jl Ns.txt   # one job per range
```

**3. Extraction of the plotted values.** The figures show the results only at certain time steps. The following command extracts
these values for one of the experiments `equil_Nvs`, `equil_orders`, `linlan`, `2stream`, or for all of them if none is given:

```bash
SAVEDDATA_DIR=<results> PLOTDATA_DIR=<plotdata> julia --project=. MatrixBUG3D_gFP_script_extract_plotdata.jl [<experiment>]
```

The script finds the runs by their folder names and stops with an error message if one is missing. Without `PLOTDATA_DIR`, it
overwrites the values in `plotdata/`.

**4. Figures.** Run the script of the experiment, e.g.

```bash
julia --project=. MatrixBUG3D_gFP_script_examine_output_linlan.jl
```

It reads `plotdata/linlan.jld` and saves the figures in `figs/`. The files in `plotdata/` are in the HDF5 format, which other
programs can read as well (in Python, the order of the dimensions is reversed). They contain:

| Name | Content |
|---|---|
| `Nvs`/`Nv`, `splineorders`/`splineorder`, `knudsInvs` | parameters of the runs; one column (last dimension) of the arrays below per run |
| `t`, `massdiff`, `rank` | times (every 50th time step, equilibrium: every 100th), change of the mass, and rank |
| `equilerror` | equilibrium: distance to the equilibrium state in the maximum norm, at the times `t` |
| `L2diff`, `n` | Landau damping: $\|f(t_n)-f(t_{n-1})\|$ and the time steps $n$ |
| `energy`, `t_energy` | Landau damping, two-stream: electric energy at every time step |
| `f`, `t_f`, `v` | equilibrium: projection of $f$ onto $\mathbf{v}$ for the largest $N_v$, at the times `t_f` |
| `f`, `t_f`, `x`, `Lx`, `v` | two-stream: projection of $f$ onto $(x,v_x)$; `Lx` is the length of the domain |
| `fdiff`, `t_fdiff`, `x`, `Lx`, `v` | Landau damping: projection of $f-f_0$ onto $(x,v_x)$ |

In rare cases, the image export of PlotlyJS prints the message "File failed to load: /extensions/MathZoom.js" into an isosurface
figure of `equil_Nvs`. Running the script again solves this.

To look at a single run, use `MatrixBUG3D_gFP_script_examine_output.jl` in an interactive session: it loads all results of the
run whose parameters are set at its top, but does not plot anything.

## Reproducing the results

### VPFP simulations

Each row of the table is drawn by one script from the values in `plotdata/`. To compute these values again, one run of the main
script is required per listed combination, followed by the extraction (step 3). All runs use
`v_max = 8`, $N_x = 32$ and `cg_tol = 1e-5`; the final time, time step and `truncsvd_tol` are set by the test case. Set the number
of knots in the script to $N_v - k + 2$.

| Experiment | Runs | Script (`..._examine_output_*.jl`) | Figures |
|---|---|---|---|
| 1. Equilibrium, various $N_v$ | `testcase = 0`, `knudsInv = 4*pi`, $k = 3$, $N_v = 20, 30, 60$ (19, 29, 59 knots) | `equil_Nvs` | distance to equilibrium, mass, rank; isosurfaces of $f$ for $N_v = 60$ |
| 1. Equilibrium, various $k$ | `testcase = 0`, `knudsInv = 4*pi`, $N_v = 30$, $k = 3, 4, 5, 6$ (29, 28, 27, 26 knots) | `equil_orders` | distance to equilibrium, mass, rank |
| 2. Linear Landau damping | `testcase = 1`, $k = 3$: `knudsInv = 0` with $N_v = 60$ (59 knots); `4*pi` and `8*pi` with $N_v = 30$ (29 knots) | `linlan` | electric energy, $\|f(t_n)-f(t_{n-1})\|$, mass, rank; $f-f_0$ in $(x,v_x)$ |
| 3. Two-stream instability | `testcase = 4`, $k = 3$, $N_v = 30$ (29 knots), `knudsInv = 0`, `pi`, `2*pi`, `4*pi` | `2stream` | electric energy, mass, rank; $f$ in $(x,v_x)$ |

`knudsInv` is $4\pi/\mathrm{Kn}$, see [below](#normalization-of-the-rosenbluth-potentials). The file names of the Landau damping
figures contain `Nv30`, although the run without collisions uses $N_v = 60$.

### Studies with stored results

The results and figures of these studies are part of the repository, in their `results/` and `figs/` folders.

| Study | Code | Instructions |
|---|---|---|
| Convergence of the Rosenbluth potentials, B-splines vs. Fourier | `boundarytensors3D_full.jl`, `poisson3D_fourier-vs-bsplines.jl`, `rosenbluth_convergence/` | [rosenbluth_convergence/README.md](rosenbluth_convergence/README.md) |
| Costs for evaluating $C[V,V]$ and $C[L,L]$ | `groupbandedtensors.jl`, `bandedtensor_study/` | [bandedtensor_study/REPRODUCE.md](bandedtensor_study/REPRODUCE.md) |

## Normalization of the Rosenbluth potentials

The code computes the potentials from $\Delta_v \varphi = f$ and $\Delta_v \psi = \varphi$, i.e.

$$\varphi(v) = -\frac{1}{4\pi}\int \frac{f(w)}{|v-w|}\,dw, \qquad \psi(v) = -\frac{1}{8\pi}\int |v-w| f(w)\,dw,$$

whereas the paper has $\Delta_v \varphi = 4\pi f$. The collision term is linear in $\varphi$ and $\psi$, so the missing
factor $4\pi$ is included in its prefactor instead:

$$\texttt{knudsInv} = \frac{4\pi}{\mathrm{Kn}}.$$

Multiplying by this prefactor effectively gives the collision term with the potentials of the paper. In
`MatrixBUG3D_gFP_script.jl`, the cases $\mathrm{Kn}^{-1} = 0, 1, 2$ are therefore `knudsInv = 0.0`, `4*pi` and
`8*pi`. Potentials saved by the simulations are in the normalization of the code; multiply them by $4\pi$ to
compare them with the paper.

## Tests

```bash
julia --project=. -t 4 tests/runtests.jl
```

The tests of the banded tensor contractions are described in `bandedtensor_study/REPRODUCE.md`.
