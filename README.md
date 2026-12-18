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

The variables are named after the symbols in the paper, see [Notation](#notation-paper-and-code).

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
`v_max = 8`, $N_x = 32$ and `tol_CG = 1e-5`; the final time, time step and `tol_rank` are set by the test case. Set the number
of knots in the script to $N_v - k + 2$.

| Experiment | Runs | Script (`..._examine_output_*.jl`) | Figures |
|---|---|---|---|
| 1. Equilibrium, various $N_v$ | `testcase = 0`, `knudsInv = 4*pi`, $k = 3$, $N_v = 20, 30, 60$ (19, 29, 59 knots) | `equil_Nvs` | distance to equilibrium, mass, rank; isosurfaces of $f$ for $N_v = 60$ |
| 1. Equilibrium, various $k$ | `testcase = 0`, `knudsInv = 4*pi`, $N_v = 30$, $k = 3, 4, 5, 6$ (29, 28, 27, 26 knots) | `equil_orders` | distance to equilibrium, mass, rank |
| 2. Linear Landau damping | `testcase = 1`, $k = 3$: `knudsInv = 0` with $N_v = 60$ (59 knots); `4*pi` and `8*pi` with $N_v = 30$ (29 knots) | `linlan` | electric energy, $\|f(t_n)-f(t_{n-1})\|$, mass, rank; $f-f_0$ in $(x,v_x)$ |
| 3. Two-stream instability | `testcase = 2`, $k = 3$, $N_v = 30$ (29 knots), `knudsInv = 0`, `pi`, `2*pi`, `4*pi` | `2stream` | electric energy, mass, rank; $f$ in $(x,v_x)$ |

`knudsInv` is $4\pi/\mathrm{Kn}$, see [below](#normalization-of-the-rosenbluth-potentials). The file names of the Landau damping
figures contain `Nv30`, although the run without collisions uses $N_v = 60$.

### Studies with stored results

The results and figures of these studies are part of the repository, in their `results/` and `figs/` folders.

| Study | Code | Instructions |
|---|---|---|
| Convergence of the Rosenbluth potentials, B-splines vs. Fourier | `boundarytensors3D_full.jl`, `poisson3D_fourier-vs-bsplines.jl`, `rosenbluth_convergence/` | [rosenbluth_convergence/README.md](rosenbluth_convergence/README.md) |
| Costs for evaluating $C[V,V]$ and $C[L,L]$ | `groupbandedtensors.jl`, `bandedtensor_study/` | [bandedtensor_study/REPRODUCE.md](bandedtensor_study/REPRODUCE.md) |

## Notation: paper and code

The code follows the notation of the paper as far as ASCII names allow. The comments in the code cite the formulas by their labels
in the LaTeX source of the paper, e.g. `eq:K-equations`, as do the tables below. In 3D, the suffixes `comp1`, `comp2`, `comp3` (or
`x`, `y`, `z` and `vx`, `vy`, `vz`) denote the directions: `Mcomp2` is the mass matrix $\mathsf{M}$ for $v_y$. Functions ending in
`_tenop` are the 3D versions, the others of the same name the 1D versions.

**Equation and parameters**

| Paper | Code | Where | Label |
|---|---|---|---|
| $f$ | `f` (type `fSVD3D`) | `structs.jl` | `eq:vlaspoisfokkplanck_normalized` |
| $\mathbf{E}$ | `E`, `compute_E_tenop` | `coefficients.jl` | `eq:vlaspoisfokkplanck_normalized` |
| $\int f\,d\mathbf{v}$ | `compute_rho_tenop` | `coefficients.jl` | `eq:rho_vintegral` |
| $1/\mathrm{Kn}$ | `knudsInv` $= 4\pi/\mathrm{Kn}$, see [below](#normalization-of-the-rosenbluth-potentials) | main script | `eq:vlaspoisfokkplanck_normalized` |
| $\kappa = -1$, $m = 1$ | `kappa`, `m` (field of `fSVD3D`: `kap`) | main script | |
| $L$, $N_x$ | `Lx`, `Nx` | `structs.jl` (`xDomain3D`) | `sec:discrete_x` |
| $v_{\mathrm{max}}$, $N_v$, $k$ | `v_max`, `Nvx`, `splineorder` | main script | `eq:knots` |
| $a$, $\alpha$, $\mathbf{v}_0$ | `a`, `alpha`, `(v0x,v0y,v0z)` | main script | `eq:initialvalue_experiment1`, `eq:initialvalue_linearlandau`, `eq:initialvalue_two-stream` |
| $\Delta t$, $N_t$ | `dt`, `Nt` | main script | |
| $\mathrm{tol}_{\mathrm{rank}}$, $\mathrm{tol}_{\mathrm{CG}}$ | `tol_rank`, `tol_CG` | main script | `sec:BUG_general`, `alg:conjgrad_tensorsys` |

**Low-rank factors and BUG steps** (`twoparticle3D.jl`)

| Paper | Code | Label |
|---|---|---|
| $X_{i_1}$, $S_{i_1 i_2}$ | `X` (values on the grid), `S` | `eq:f_lowrank` |
| $V_{\ell_1 \ell_2 \ell_3 i_2}$ (coefficients of $V_{i_2}$) | `Vcoefs` | `eq:bsplinesbasis3D` |
| $\varphi_{\ell_1 \ell_2 \ell_3 i_2}$, $\psi_{\ell_1 \ell_2 \ell_3 i_2}$ | `phicoefs`, `psicoefs` | `eq:Rosenbluth_lowrank` |
| $K_{i_2}$, right-hand side of the $K$-step | `K`, `Kstep` | `eq:Kstep`, `eq:K-equations` |
| $L_{\ell_1 \ell_2 \ell_3 i_1}$, right-hand side of the $L$-step | `Lcoefs`, `Lstep` | `eq:Lstep`, `eq:L-equations2` |
| right-hand side of the $S$-step | `Sstep_BUG` | `eq:Sstep`, `eq:S-equations` |
| $\hat{X}$, $\hat{V}$, $\hat{S}$ | `Xnew`, `Vcoefsnew`, `Snew` | `eq:thinQR`, `eq:Sstep` |
| $M = \langle \hat{X}, X^0 \rangle_{\mathbf{x}}$, $N = \langle \hat{V}, V^0 \rangle_{\mathbf{v}}$ | `M`, `N` | below `eq:Sstep` |
| $\hat{\Sigma}$, $\hat{P}$, $\hat{Q}$ (truncated SVD of $\hat{S}$) | `Strunc`, `Ptrunc`, `Qtrunc` | `sec:BUG_general` |

**Coefficients** (`innerproducts.jl`, `coefficients.jl`; each is computed by a function of the same name, e.g. `compute_e1_tenop`)

| Paper | Code | Label |
|---|---|---|
| $\mathbf{e}^1 = \langle V, \mathbf{v} V \rangle_{\mathbf{v}}$ | `e1` | `eq:K-equations`, `eq:integral_vfuncs1` |
| $\mathbf{e}^2 = \langle V, \nabla_{\mathbf{v}} V \rangle_{\mathbf{v}}$ | `e2` | `eq:K-equations`, `eq:integral_vfuncs1` |
| $\mathbf{e}^3 = \langle X, \nabla_{\mathbf{x}} X \rangle_{\mathbf{x}}$ | `e3` | `eq:L-equations` |
| $\mathbf{e}^4 = \langle X, \mathbf{E} X \rangle_{\mathbf{x}}$ | `e4` | `eq:L-equations` |
| $g^1$, $g^2$, $g^3$ | `g1`, `g2`, `g3` | `eq:K-equations`, `eq:L-equations`, `eq:S-equations` |
| $C[V,V]$ (projected onto the B-splines) | `CVV` (opposite sign, see below) | `eq:colltermL` |
| $\langle u_{i'}, u_i \rangle$ | `compute_e0`, `compute_e0_tenop` | `eq:integral_vfuncs2` |
| $\langle V, C[V,V] \rangle_{\mathbf{v}}$ | `e5` | `eq:K-equations`, `eq:S-equations`, `eq:integral_vfuncs1` |
| $\langle X, XX \rangle_{\mathbf{x}}$ | `e6` | `eq:L-equations`, `eq:S-equations` |

The paper has symbols only for $\mathbf{e}^1,\dots,\mathbf{e}^4$. The names `e0`, `e5` and `e6` continue this numbering in the code
for the terms in the last three rows.

**B-splines and Galerkin matrices** (`splines.jl`)

| Paper | Code | Label |
|---|---|---|
| $B_\ell(v)$ at given points | `EvaluationMatrices3D`: `Bcomp1`, ... | `eq:bsplinesbasis3D` |
| $\mathsf{M}$, $\mathsf{S}$ | `GalerkinMatrices3D`: `Mcomp1`, `Scomp1`, ... | `eq:mass_surface`, `eq:inhomopoisson_tensorsys` |
| $\mathsf{L}$ with $\mathsf{M} = \mathsf{L}\mathsf{L}^\top$ | `GalerkinMatrices3D`: `Lcomp1`, ... | `alg:U-orthonormal_basis` |
| $\bar{\mathsf{M}}$, $\tilde{\mathsf{M}}$ | `DynamicalLowRankIntegrals3D`: `Mbarcomp1`, `Mtildecomp1`, ... | `eq:galerkinmatrices` |
| $\int B_\ell\,dv$ | `DynamicalLowRankIntegrals3D`: `intBcomp1`, ... | `eq:rho_vintegral` |
| $\mathsf{T}^{000}$, $\mathsf{T}^{101}$, $\mathsf{T}^{011}$, $\mathsf{T}^{112}$ | `GalerkinTensors3D`: `Tcomp1_000`, `Tcomp1_101`, ... | `eq:colltermL` |

**Poisson equations for the Rosenbluth potentials** (`inhomodirichlet.jl`)

| Paper | Code | Label |
|---|---|---|
| $T_{\ell' \ell k_1 k_2 k_3}$ | `T_xy0`, `T_xyN` (faces $v_z = \mp v_{\mathrm{max}}$) and, for the other faces, `T_x0z`, `T_xNz`, `T_0yz`, `T_Nyz` | `eq:mass_surface2` |
| $A(\lvert\mathbf{v}-\mathbf{v}'\rvert)$ | `phi_kernel`, `psi_kernel` (`twoparticle3D.jl`) | `eq:mass_surface2` |
| $c$, $d_{\ell' \ell}$ | `c`, `d_xy0`, ... | `eq:poisson_vspace`, `eq:mass_surface2` |
| $u_{1 \ell_2 \ell_3}$ etc. (boundary coefficients) | `compute_boundcoefs!` | `eq:mass_surface` |
| $b_{\ell'_1 \ell'_2 \ell'_3}$ | `compute_boundterm_poisson` | `eq:inhomopoisson_tensorsys` |
| $u_{\ell_1 \ell_2 \ell_3}$ (inner coefficients) | `solve_inhomogenous_poisson!` | `eq:inhomopoisson_tensorsys` |

**Algorithms** (`splines.jl`)

| Paper | Code | Label |
|---|---|---|
| $\mathcal{X} \times_1 U_1 \times_2 U_2 \times_3 U_3$ | `spttm` | `eq:tensor_system` |
| Solution of a tensor linear system | `sptdm` | `alg:multilinear_system` |
| Conjugate gradient method: $\mathcal{X}$, $\mathcal{R}$, $\mathcal{P}$, $\alpha$, $\beta$ | `conjugate_gradient!`: `X`, `R`, `P`, `alpha`, `beta` | `alg:conjgrad_tensorsys` |
| $U$-orthonormal basis | `mySplines.qr` | `alg:U-orthonormal_basis` |

**Contraction study** (`groupbandedtensors.jl`, `bandedtensor_study/`)

| Paper | Code | Label |
|---|---|---|
| $\tilde{d}$, $\bar{d}$, $d$ | `dtilde`, `dbar`, `out` | `eq:colltermLstep1`, `eq:colltermLstep2` |
| Procedure `eq:colltermLstep1` | kernel (A), `apply_tensor_kron_v_lstep1!` | `eq:colltermLstep1` |
| Procedure `eq:colltermLstep2` | kernel (B), `apply_tensor_kron_v_banded!` | `eq:colltermLstep2` |

**Indices**

| Paper | Code |
|---|---|
| $\ell'_1, \ell'_2, \ell'_3$ (test functions) | `lp1`, `lp2`, `lp3` |
| $\ell_1, \ell_2, \ell_3$ | `l1`, `l2`, `l3` |
| $k_1, k_2, k_3$ (B-splines of the potentials) | `k1`, `k2`, `k3` |
| $i_1, i_2, j_1, j_2$ and $i'_1, i'_2$ (rank) | `i1`, `i2`, `j1`, `j2` and `ip1`, `ip2` |
| grid points in $\mathbf{x}$ and evaluation points in $\mathbf{v}$ (no symbols in the paper) | `m1`, `m2`, `m3` and `n1`, `n2`, `n3` |

**Differences between the formulas in the paper and the code**

- The potentials in the code are smaller by the factor $4\pi$, which is included in `knudsInv` instead, see
  [below](#normalization-of-the-rosenbluth-potentials). Accordingly, $c = -1/(4\pi)$ for $\varphi$ and $c = -1/(8\pi)$ for $\psi$
  instead of $-1$ and $-1/2$.
- The stored boundary tensors do not contain $c$; `compute_boundcoefs!` multiplies by it.
- `CVV` contains the minus sign from the integration by parts, i.e. it is $-1$ times $C[V,V]$ as defined in `eq:colltermL`. The
  collision term therefore enters the $L$-step with a plus sign.
- The code keeps $\kappa$ and $m$ as parameters. The collision term has the prefactor $\kappa^2/m$, which is 1 in the paper.
- Inner products over $\mathbf{x}$ are sums over the grid points without the weight $\Delta x\,\Delta y\,\Delta z$. `X` is orthonormal
  with respect to this sum, and `S` contains the remaining factor.
- `E`, `e4`, `g1`, `g2` and `g3` are evaluated once with the initial value of each $K$-, $L$- or $S$-step and stay fixed during the
  Runge–Kutta stages, whereas the paper writes them as functions of the current $K$, $L$ or $S$.

**Names that do not follow the paper.** The fields of `Structs.fSVD3D` (e.g. `kap`) are part of the saved checkpoints, which could not
be loaded anymore if the fields were renamed. For the same reason, the names of the result folders and files (`energy_fMu`,
`..._tolrank1.0e-5`, ...), the keys in `plotdata/`, the columns of the CSV files and the environment variables are unchanged.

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
