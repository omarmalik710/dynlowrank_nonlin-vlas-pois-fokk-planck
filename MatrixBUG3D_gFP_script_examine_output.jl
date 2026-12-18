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

function compute_vprojection(fMu::Structs.fSVD3D,xdomain::Structs.xDomain3D)
    XMu = fMu.X; VMucoefs = fMu.Vcoefs; SMu = fMu.S; phiMucoefs = fMu.phicoefs; psiMucoefs = fMu.psicoefs
    dx = xdomain.dcomp1; dy = xdomain.dcomp2; dz = xdomain.dcomp3
    Lx = xdomain.Lcomp1; Ly = xdomain.Lcomp2; Lz = xdomain.Lcomp3

    TensorOperations.@tensor begin
        fMu_vprojcoefs[n1,n2,n3] := (dropdims(sum(XMu,dims=(1,2,3))*(dx*dy*dz)/(Lx*Ly*Lz))[i1] * SMu[i1,i2]) * VMucoefs[n1,n2,n3,i2]
        phiMu_vprojcoefs[n1,n2,n3] := (dropdims(sum(XMu,dims=(1,2,3))*(dx*dy*dz)/(Lx*Ly*Lz))[i1] * SMu[i1,i2]) * phiMucoefs[n1,n2,n3,i2]
        psiMu_vprojcoefs[n1,n2,n3] := (dropdims(sum(XMu,dims=(1,2,3))*(dx*dy*dz)/(Lx*Ly*Lz))[i1] * SMu[i1,i2]) * psiMucoefs[n1,n2,n3,i2]
    end
    return (fMu_vprojcoefs,phiMu_vprojcoefs,psiMu_vprojcoefs)
end

function compute_xvprojection(fMu::Structs.fSVD3D,xdomain::Structs.xDomain3D,SplinesDLRintegs_v::mySplines.DynamicalLowRankIntegrals3D)
    XMu = fMu.X; VMucoefs = fMu.Vcoefs; SMu = fMu.S
    dy = xdomain.dcomp2; dz = xdomain.dcomp3
    Ly = xdomain.Lcomp2; Lz = xdomain.Lcomp3
    b0vz = SplinesDLRintegs_v.b0comp3

    TensorOperations.@tensor fMu_xvprojcoefs[m1,n1,n2,n3] := (dropdims(sum(XMu,dims=(2,3))*(dy*dz)/(Ly*Lz))[m1,i1] * SMu[i1,i2]) * (VMucoefs[n1,n2,l3,i2] * b0vz[n3,l3])
    fMu_xvprojcoefs = dropdims(fMu_xvprojcoefs)
    return fMu_xvprojcoefs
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
splineorder = 3
splineorder_vx = splineorder
splineorder_vy = splineorder
splineorder_vz = splineorder
rMu = 2
cg_tol = 1e-5
knudsInv = 0.0 # 4π/Kn, as in MatrixBUG3D_gFP_script.jl (must match the run to be examined)

### Test cases ###
# 0: relaxation of a sum of two gaussians to equilibrium (Experiment 1)
# 1: linear Landau damping (Experiment 2)
# 2: non-linear Landau damping
# 3: two-stream instability
# 4: two-stream instability in v_x and v_y (Experiment 3)
testcase = 0
if testcase == 0
    testname = "equilibrium"
    truncsvd_tol = 1e-6
    time_final = 250
    dt_approx = 0.02
    Nt = Int64(ceil(time_final/dt_approx))
    dt = time_final/Nt

    mMu = 2.0; kapMu = -1; aMu = 0.5; bMu = aMu; cMu = aMu; alphaMu = 0.00; betaMu = alphaMu; gammaMu = alphaMu;

    x_min = 0.0; x_max = 2*pi/aMu
    y_min = 0.0; y_max = 2*pi/bMu
    z_min = 0.0; z_max = 2*pi/cMu

    xdomain = Initialize.init_domain_period(x_min,x_max,Nx,y_min,y_max,Ny,z_min,z_max,Nz)

    u0 = 1.25
    u1x = u0; u1y = u0; u1z = u0
    u2x = -u1x; u2y = -u1y; u2z = -u1z
    funcx(x::Vector{Float64},y::Vector{Float64},z::Vector{Float64}) = reshape(kron( ones(size(z)), kron( ones(size(y)),ones(size(x))) ), (Nx,Ny,Nz))
    funcv(vx::Vector{Float64},vy::Vector{Float64},vz::Vector{Float64}) = 0.5*(Initialize.compute_fv1(vx.-u1x,vy.-u1y,vz.-u1z,mMu) .+ Initialize.compute_fv1(vx.-u2x,vy.-u2y,vz.-u2z,mMu))

elseif testcase == 1
    testname = "linear-landau-damping3D"
    truncsvd_tol = 1e-5
    time_final = 10
    dt_approx = 0.005
    Nt = Int64(ceil(time_final/dt_approx))
    dt = time_final/Nt

    mMu = 1.0; kapMu = -1; aMu = 1.0; bMu = aMu; cMu = aMu; alphaMu = 0.01; betaMu = alphaMu; gammaMu = alphaMu;

    x_min = 0.0; x_max = 2*pi/aMu
    y_min = 0.0; y_max = 2*pi/bMu
    z_min = 0.0; z_max = 2*pi/cMu

    xdomain = Initialize.init_domain_period(x_min,x_max,Nx,y_min,y_max,Ny,z_min,z_max,Nz)

    funcx(x::Vector{Float64},y::Vector{Float64},z::Vector{Float64}) = Initialize.compute_fx(x,y,z,alphaMu,betaMu,gammaMu,aMu,bMu,cMu)
    funcv(vx::Vector{Float64},vy::Vector{Float64},vz::Vector{Float64}) = Initialize.compute_fv1(vx,vy,vz,mMu)

elseif testcase == 2
    testname = "nonlinear-landau-damping"
    truncsvd_tol = 1e-6
    time_final = 20
    dt_approx = 0.001
    Nt = Int64(ceil(time_final/dt_approx))
    dt = time_final/Nt

    mMu = 1.0; kapMu = -1; aMu = 0.5; bMu = aMu; cMu = aMu; alphaMu = 0.5; betaMu = 0.0; gammaMu = 0.0;

    x_min = 0.0; x_max = 2*pi/aMu
    y_min = 0.0; y_max = 2*pi/bMu
    z_min = 0.0; z_max = 2*pi/cMu

    xdomain = Initialize.init_domain_period(x_min,x_max,Nx,y_min,y_max,Ny,z_min,z_max,Nz)

    funcx(x::Vector{Float64},y::Vector{Float64},z::Vector{Float64}) = Initialize.compute_fx(x,y,z,alphaMu,betaMu,gammaMu,aMu,bMu,cMu)
    funcv(vx::Vector{Float64},vy::Vector{Float64},vz::Vector{Float64}) = Initialize.compute_fv1(vx,vy,vz,mMu)

elseif testcase == 3
    testname = "two-stream-instability"
    truncsvd_tol = 1e-6
    time_final = 40
    dt_approx = 0.01
    Nt = Int64(ceil(time_final/dt_approx))
    dt = time_final/Nt

    mMu = 1.0; kapMu = -1; aMu = 0.5; bMu = aMu; cMu = aMu; alphaMu = 0.05; betaMu = 0.0; gammaMu = 0.0;

    x_min = 0.0; x_max = 2*pi/aMu
    y_min = 0.0; y_max = 2*pi/bMu
    z_min = 0.0; z_max = 2*pi/cMu

    xdomain = Initialize.init_domain_period(x_min,x_max,Nx,y_min,y_max,Ny,z_min,z_max,Nz)

    funcx(x::Vector{Float64},y::Vector{Float64},z::Vector{Float64}) = Initialize.compute_fx(x,y,z,alphaMu,betaMu,gammaMu,aMu,bMu,cMu)
    funcv(vx::Vector{Float64},vy::Vector{Float64},vz::Vector{Float64}) = Initialize.compute_fv2(vx,vy,vz,mMu)

elseif testcase == 4
    testname = "two-stream-instability_einkemmer2D"
    truncsvd_tol = 1e-5
    time_final = 40
    dt_approx = 0.01
    Nt = Int64(ceil(time_final/dt_approx))
    dt = time_final/Nt

    mMu = 1.0; kapMu = -1; aMu = 0.2; bMu = aMu; cMu = aMu; alphaMu = 0.001; betaMu = alphaMu; gammaMu = 0.0;

    x_min = 0.0; x_max = 2*pi/aMu
    y_min = 0.0; y_max = 2*pi/bMu
    z_min = 0.0; z_max = 2*pi/cMu

    xdomain = Initialize.init_domain_period(x_min,x_max,Nx,y_min,y_max,Ny,z_min,z_max,Nz)

    ux = 2.4; uy = ux; uz = 0.0
    funcx(x::Vector{Float64},y::Vector{Float64},z::Vector{Float64}) = Initialize.compute_fx(x,y,z,alphaMu,betaMu,gammaMu,aMu,bMu,cMu)
    funcv(vx::Vector{Float64},vy::Vector{Float64},vz::Vector{Float64}) = Initialize.compute_fv3(vx,vy,vz,ux,uy,uz,mMu)

else
    println("Please choose a test case from 0 to 4. Current value = $(testcase)") 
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
b0vx = SplinesDLRintegs_v.b0comp1
b0vy = SplinesDLRintegs_v.b0comp2
b0vz = SplinesDLRintegs_v.b0comp3

GalerkinMatrices_v = mySplines.compute_galerkin_matrices(BSplines_v)

# Directory of the data saved by MatrixBUG3D_gFP_script.jl; adapt the name to the run to be examined
# (fixed-rank runs: "rank$(rMu)" instead of "adaptrank")
saveddata_path = get(ENV,"SAVEDDATA_DIR",joinpath(@__DIR__,"saveddata"))
loadpath = "$(saveddata_path)/$(testname)_rosbluth_adaptrank_order$(splineorder)_vmax$(v_max)_Nx$(Nx)$(Ny)$(Nz)_Nvknots$(Nvx_knots)$(Nvy_knots)$(Nvz_knots)_T$(time_final)_dt$(dt)_knudsInv$(knudsInv/pi)pi_tolrank$(truncsvd_tol)_tolcg$(cg_tol)"
isdir(loadpath) || error("No saved data in $(loadpath). The parameters and the test case above must match the run to be examined")
timestamps_pathtext = "timestamps"
energy_fMu_pathtext = "energy_fMu"
energy_fMu_Esq_pathtext = "energy_fMu_Esq"
fMu_checkpoint_pathtext = "fMu_checkpoint"
fMu_vprojcoefs_timestamps_pathtext = "fMu_vprojcoefs_timestamps"
fMu_xvprojcoefs_timestamps_pathtext = "fMu_xvprojcoefs_timestamps"
phiMu_vprojcoefs_timestamps_pathtext = "PhiMu_vProjCoefs_timestamps"
psiMu_vprojcoefs_timestamps_pathtext = "PsiMu_vProjCoefs_timestamps"
L2errors_pathtext = "L2errors"
masses_pathtext = "masses"
ranks_pathtext = "ranks"
Nt_pathtext = "Nt"
Nstart_pathtext = "Nstart"
Nend_pathtext = "Nend"
Ncheckpoint_pathtext = "Ncheckpoint"

try
    global timestamps = load("$(loadpath)/$(timestamps_pathtext).jld")["data"]
catch
end

try
    global fMu = load("$(loadpath)/$(fMu_checkpoint_pathtext).jld")["data"]
catch
end

try
    global fMu_vprojcoefs_timestamps = load("$(loadpath)/$(fMu_vprojcoefs_timestamps_pathtext).jld")["data"]
catch
end

try
    global fMu_xvprojcoefs_timestamps = load("$(loadpath)/$(fMu_xvprojcoefs_timestamps_pathtext).jld")["data"]
catch
end

try
    global phiMu_vprojcoefs_timestamps = load("$(loadpath)/$(phiMu_vprojcoefs_timestamps_pathtext).jld")["data"]
catch
end

try
    global psiMu_vprojcoefs_timestamps = load("$(loadpath)/$(psiMu_vprojcoefs_timestamps_pathtext).jld")["data"]
catch
end

try
    global energy_fMu = load("$(loadpath)/$(energy_fMu_pathtext).jld")["data"]
catch
end

try
    global energy_fMu_Esq = load("$(loadpath)/$(energy_fMu_Esq_pathtext).jld")["data"]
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

TensorOperations.@tensor fMu_vproj_timestamps[n1,n2,n3,t] := fMu_vprojcoefs_timestamps[k1,k2,k3,t] * Bvx[n1,k1] * Bvy[n2,k2] * Bvz[n3,k3]
TensorOperations.@tensor fMu_xvproj_timestamps[m1,n1,n2,t] := fMu_xvprojcoefs_timestamps[m1,k1,k2,t] * Bvx[n1,k1] * Bvy[n2,k2]