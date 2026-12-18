# Loads the results of one run of MatrixBUG3D_gFP_script.jl for inspection in the REPL. The parameters below must match that run. Evaluates the
# saved averages of f over x (f_vproj_timestamps) and the projections of f onto (x,v_x,v_y) (f_xvproj_timestamps) on a grid in v
using OpenSSL_jll
using PyPlot
using BSplineKit
using LinearAlgebra
using TensorToolbox
using TensorOperations
using Polynomials
using SpecialPolynomials
using Trapz
using SpecialFunctions
using FastGaussQuadrature
using SparseArrays
using FFTW
using BenchmarkTools
using CPUTime
using JLD
include("./splines.jl")
include("./structs.jl")
include("./fourier.jl")
include("./innerproducts.jl")
include("./coefficients.jl")
include("./helperfuncs.jl")
include("./initialize.jl")
include("./integrators.jl")
include("./inhomodirichlet.jl")
include("./twoparticle3D.jl")

# B-spline coefficients of the averages over x of f, φ and ψ, as HelperFuncs.compute_vprojection
function compute_vprojection(f::Structs.fSVD3D,xdomain::Structs.xDomain3D)
    X = f.X; Vcoefs = f.Vcoefs; S = f.S; phicoefs = f.phicoefs; psicoefs = f.psicoefs
    dx = xdomain.dcomp1; dy = xdomain.dcomp2; dz = xdomain.dcomp3
    Lx = xdomain.Lcomp1; Ly = xdomain.Lcomp2; Lz = xdomain.Lcomp3

    TensorOperations.@tensor begin
        f_vprojcoefs[l1,l2,l3] := (dropdims(sum(X,dims=(1,2,3))*(dx*dy*dz)/(Lx*Ly*Lz))[i1] * S[i1,i2]) * Vcoefs[l1,l2,l3,i2]
        phi_vprojcoefs[l1,l2,l3] := (dropdims(sum(X,dims=(1,2,3))*(dx*dy*dz)/(Lx*Ly*Lz))[i1] * S[i1,i2]) * phicoefs[l1,l2,l3,i2]
        psi_vprojcoefs[l1,l2,l3] := (dropdims(sum(X,dims=(1,2,3))*(dx*dy*dz)/(Lx*Ly*Lz))[i1] * S[i1,i2]) * psicoefs[l1,l2,l3,i2]
    end
    return (f_vprojcoefs,phi_vprojcoefs,psi_vprojcoefs)
end

# Projection of f onto (x,v_x,v_y): average over y and z, integral over v_z, as HelperFuncs.compute_xvprojection
function compute_xvprojection(f::Structs.fSVD3D,xdomain::Structs.xDomain3D,SplinesDLRintegs_v::mySplines.DynamicalLowRankIntegrals3D)
    X = f.X; Vcoefs = f.Vcoefs; S = f.S
    dy = xdomain.dcomp2; dz = xdomain.dcomp3
    Ly = xdomain.Lcomp2; Lz = xdomain.Lcomp3
    intBvz = SplinesDLRintegs_v.intBcomp3

    TensorOperations.@tensor f_xvprojcoefs[m1,l1,l2,q3] := (dropdims(sum(X,dims=(2,3))*(dy*dz)/(Ly*Lz))[m1,i1] * S[i1,i2]) * (Vcoefs[l1,l2,l3,i2] * intBvz[q3,l3])
    f_xvprojcoefs = dropdims(f_xvprojcoefs)
    return f_xvprojcoefs
end

v_max = 8.0; v_min = -v_max
vx_min = v_min; vx_max = v_max
vy_min = v_min; vy_max = v_max
vz_min = v_min; vz_max = v_max

#N = 16
Nx = 32
Ny = 32
Nz = 32
#Nv_knots = 30
Nvx_knots = 19
Nvy_knots = 19
Nvz_knots = 19
splineorder = 3 # order k of the B-splines
splineorder_vx = splineorder
splineorder_vy = splineorder
splineorder_vz = splineorder
r = 2
tol_CG = 1e-5
knudsInv = 0.0 # 4π/Kn, as in MatrixBUG3D_gFP_script.jl (must match the run to be examined)

### Test cases ###
# 0: relaxation of a sum of two gaussians to equilibrium (Experiment 1, eq:initialvalue_experiment1)
# 1: linear Landau damping (Experiment 2, eq:initialvalue_linearlandau)
# 2: two-stream instability in v_x and v_y (Experiment 3, eq:initialvalue_two-stream)
# Parameters of the initial value: wave number a = b = c, amplitudes alpha, beta, gamma in x, y, z, velocity v_0 = (v0x,v0y,v0z),
# particle mass m and charge kappa (m = 1 and κ = -1 in the paper)
testcase = 0
if testcase == 0
    testname = "equilibrium"
    tol_rank = 1e-6
    time_final = 250
    dt_approx = 0.02
    Nt = Int64(ceil(time_final/dt_approx))
    dt = time_final/Nt

    m = 2.0; kappa = -1; a = 0.5; b = a; c = a; alpha = 0.00; beta = alpha; gamma = alpha;

    x_min = 0.0; x_max = 2*pi/a
    y_min = 0.0; y_max = 2*pi/b
    z_min = 0.0; z_max = 2*pi/c

    xdomain = Initialize.init_domain_period(x_min,x_max,Nx,y_min,y_max,Ny,z_min,z_max,Nz)

    v0 = 1.25
    v0x = v0; v0y = v0; v0z = v0
    v0x_neg = -v0x; v0y_neg = -v0y; v0z_neg = -v0z
    # Factors of the initial value f_0(x,v) = funcx(x) funcv(v)
    funcx(x::Vector{Float64},y::Vector{Float64},z::Vector{Float64}) = reshape(kron( ones(size(z)), kron( ones(size(y)),ones(size(x))) ), (Nx,Ny,Nz))
    funcv(vx::Vector{Float64},vy::Vector{Float64},vz::Vector{Float64}) = 0.5*(Initialize.compute_fv1(vx.-v0x,vy.-v0y,vz.-v0z,m) .+ Initialize.compute_fv1(vx.-v0x_neg,vy.-v0y_neg,vz.-v0z_neg,m))

elseif testcase == 1
    testname = "linear-landau-damping3D"
    tol_rank = 1e-5
    time_final = 10
    dt_approx = 0.005
    Nt = Int64(ceil(time_final/dt_approx))
    dt = time_final/Nt

    m = 1.0; kappa = -1; a = 1.0; b = a; c = a; alpha = 0.01; beta = alpha; gamma = alpha;

    x_min = 0.0; x_max = 2*pi/a
    y_min = 0.0; y_max = 2*pi/b
    z_min = 0.0; z_max = 2*pi/c

    xdomain = Initialize.init_domain_period(x_min,x_max,Nx,y_min,y_max,Ny,z_min,z_max,Nz)

    # Factors of the initial value f_0(x,v) = funcx(x) funcv(v)
    funcx(x::Vector{Float64},y::Vector{Float64},z::Vector{Float64}) = Initialize.compute_fx(x,y,z,alpha,beta,gamma,a,b,c)
    funcv(vx::Vector{Float64},vy::Vector{Float64},vz::Vector{Float64}) = Initialize.compute_fv1(vx,vy,vz,m)

elseif testcase == 2
    testname = "two-stream-instability_einkemmer2D"
    tol_rank = 1e-5
    time_final = 40
    dt_approx = 0.01
    Nt = Int64(ceil(time_final/dt_approx))
    dt = time_final/Nt

    m = 1.0; kappa = -1; a = 0.2; b = a; c = a; alpha = 0.001; beta = alpha; gamma = 0.0;

    x_min = 0.0; x_max = 2*pi/a
    y_min = 0.0; y_max = 2*pi/b
    z_min = 0.0; z_max = 2*pi/c

    xdomain = Initialize.init_domain_period(x_min,x_max,Nx,y_min,y_max,Ny,z_min,z_max,Nz)

    v0x = 2.4; v0y = v0x; v0z = 0.0
    # Factors of the initial value f_0(x,v) = funcx(x) funcv(v)
    funcx(x::Vector{Float64},y::Vector{Float64},z::Vector{Float64}) = Initialize.compute_fx(x,y,z,alpha,beta,gamma,a,b,c)
    funcv(vx::Vector{Float64},vy::Vector{Float64},vz::Vector{Float64}) = Initialize.compute_fv3(vx,vy,vz,v0x,v0y,v0z,m)

else
    println("Please choose a test case from 0 to 2. Current value = $(testcase)") 
    exit()
end

boundcondsvx = Nothing()
boundcondsvy = Nothing()
boundcondsvz = Nothing()
BSplines_v = Initialize.init_bsplines(vx_min,vx_max,Nvx_knots,splineorder_vx,
                                      vy_min,vy_max,Nvy_knots,splineorder_vy,
                                      vz_min,vz_max,Nvz_knots,splineorder_vz,
                                      boundcondsvx,boundcondsvy,boundcondsvz)
bsplinesvx = BSplines_v.bsplines_comp1
bsplinesvy = BSplines_v.bsplines_comp2
bsplinesvz = BSplines_v.bsplines_comp3
vdomain = Initialize.init_domain_nonperiod(v_min,v_max,v_min,v_max,v_min,v_max,BSplines_v)

# Gaussian quadrature parameters
Nvx_quad = cld(2*splineorder_vx-1,2)
Nvy_quad = cld(2*splineorder_vy-1,2)
Nvz_quad = cld(2*splineorder_vz-1,2)
(vx_quad,vx_weights) = gausslegendre(Nvx_quad)
(vy_quad,vy_weights) = gausslegendre(Nvy_quad)
(vz_quad,vz_weights) = gausslegendre(Nvz_quad)
bsplines3 = (bsplinesvx,bsplinesvy,bsplinesvz)
quadpoints3 = (vx_quad,vy_quad,vz_quad)
quadweights3 = (vx_weights,vy_weights,vz_weights)

x = xdomain.comp1
y = xdomain.comp2
z = xdomain.comp3
Nx = xdomain.Ncomp1
Ny = xdomain.Ncomp2
Nz = xdomain.Ncomp3
NxDom = xdomain.NDom
Lx = xdomain.Lcomp1
Ly = xdomain.Lcomp2
Lz = xdomain.Lcomp3
dx = xdomain.dcomp1
dy = xdomain.dcomp2
dz = xdomain.dcomp3
dxDom = xdomain.dDom
vx = vdomain.comp1
vy = vdomain.comp2
vz = vdomain.comp3
Nvx = vdomain.Ncomp1
Nvy = vdomain.Ncomp2
Nvz = vdomain.Ncomp3
NvDom = vdomain.NDom
dvx = vdomain.dcomp1
dvy = vdomain.dcomp2
dvz = vdomain.dcomp3

Nvx_eval = 121
Nvy_eval = 121
Nvz_eval = 121
dvx_eval = (v_max-v_min)/(Nvx_eval-1)
dvy_eval = (v_max-v_min)/(Nvy_eval-1)
dvz_eval = (v_max-v_min)/(Nvz_eval-1)
vx_eval = collect(v_min:dvx_eval:v_max)
vy_eval = collect(v_min:dvy_eval:v_max)
vz_eval = collect(v_min:dvz_eval:v_max)
vs_eval = (vx_eval,vy_eval,vz_eval)

EvaluationMatrices_v = mySplines.compute_evaluation_matrices(vx_eval,vy_eval,vz_eval,BSplines_v)
Bvx = EvaluationMatrices_v.Bcomp1
Bvy = EvaluationMatrices_v.Bcomp2
Bvz = EvaluationMatrices_v.Bcomp3

SplinesDLRintegs_v = mySplines.compute_dynlowrank_integrals(BSplines_v)
intBvx = SplinesDLRintegs_v.intBcomp1
intBvy = SplinesDLRintegs_v.intBcomp2
intBvz = SplinesDLRintegs_v.intBcomp3

GalerkinMatrices_v = mySplines.compute_galerkin_matrices(BSplines_v)

# Directory of the data saved by MatrixBUG3D_gFP_script.jl; adapt the name to the run to be examined
# (fixed-rank runs: "rank$(r)" instead of "adaptrank")
saveddata_path = get(ENV,"SAVEDDATA_DIR",joinpath(@__DIR__,"saveddata"))
loadpath = "$(saveddata_path)/$(testname)_rosbluth_adaptrank_order$(splineorder)_vmax$(v_max)_Nx$(Nx)$(Ny)$(Nz)_Nvknots$(Nvx_knots)$(Nvy_knots)$(Nvz_knots)_T$(time_final)_dt$(dt)_knudsInv$(knudsInv/pi)pi_tolrank$(tol_rank)_tolcg$(tol_CG)"
isdir(loadpath) || error("No saved data in $(loadpath). The parameters and the test case above must match the run to be examined")
timestamps_pathtext = "timestamps"
energy_pathtext = "energy_fMu"
energy_Esq_pathtext = "energy_fMu_Esq"
f_checkpoint_pathtext = "fMu_checkpoint"
f_vprojcoefs_timestamps_pathtext = "fMu_vprojcoefs_timestamps"
f_xvprojcoefs_timestamps_pathtext = "fMu_xvprojcoefs_timestamps"
phi_vprojcoefs_timestamps_pathtext = "PhiMu_vProjCoefs_timestamps"
psi_vprojcoefs_timestamps_pathtext = "PsiMu_vProjCoefs_timestamps"
L2errors_pathtext = "L2errors"
masses_pathtext = "masses"
ranks_pathtext = "ranks"
Nt_pathtext = "Nt"
Nstart_pathtext = "Nstart"
Nend_pathtext = "Nend"
Ncheckpoint_pathtext = "Ncheckpoint"

# Load whatever has been saved; a quantity without a file stays undefined
try
    global timestamps = load("$(loadpath)/$(timestamps_pathtext).jld")["data"]
catch
end

try
    global f = load("$(loadpath)/$(f_checkpoint_pathtext).jld")["data"]
catch
end

try
    global f_vprojcoefs_timestamps = load("$(loadpath)/$(f_vprojcoefs_timestamps_pathtext).jld")["data"]
catch
end

try
    global f_xvprojcoefs_timestamps = load("$(loadpath)/$(f_xvprojcoefs_timestamps_pathtext).jld")["data"]
catch
end

try
    global phi_vprojcoefs_timestamps = load("$(loadpath)/$(phi_vprojcoefs_timestamps_pathtext).jld")["data"]
catch
end

try
    global psi_vprojcoefs_timestamps = load("$(loadpath)/$(psi_vprojcoefs_timestamps_pathtext).jld")["data"]
catch
end

try
    global energy = load("$(loadpath)/$(energy_pathtext).jld")["data"]
catch
end

try
    global energy_Esq = load("$(loadpath)/$(energy_Esq_pathtext).jld")["data"]
catch
end

try
    global L2errors = load("$(loadpath)/$(L2errors_pathtext).jld")["data"]
catch
end

try
    global masses = load("$(loadpath)/$(masses_pathtext).jld")["data"]
catch
end

try
    global ranks = load("$(loadpath)/$(ranks_pathtext).jld")["data"]
catch
end

try
    global Nt = load("$(loadpath)/$(Nt_pathtext).jld")["data"]
catch
end

try
    global Nstart = load("$(loadpath)/$(Nstart_pathtext).jld")["data"]
catch
end

try
    global Nend = load("$(loadpath)/$(Nend_pathtext).jld")["data"]
catch
end

try
    global Ncheckpoint = load("$(loadpath)/$(Ncheckpoint_pathtext).jld")["data"]
catch
end

# Values at the points vx_eval, vy_eval, vz_eval at all saved time steps
TensorOperations.@tensor f_vproj_timestamps[n1,n2,n3,t] := f_vprojcoefs_timestamps[l1,l2,l3,t] * Bvx[n1,l1] * Bvy[n2,l2] * Bvz[n3,l3]
TensorOperations.@tensor f_xvproj_timestamps[m1,n1,n2,t] := f_xvprojcoefs_timestamps[m1,l1,l2,t] * Bvx[n1,l1] * Bvy[n2,l2]