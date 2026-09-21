#using OpenSSL_jll
#using Plot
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

function run_simulation_FokkPlank_3DBUG!(fMunew::Structs.fSVD3D,fMu::Structs.fSVD3D,rhs_step!::Function,xdomain::Structs.xDomain3D,SplinesDLRintegs_v::mySplines.DynamicalLowRankIntegrals3D,GalerkinMatrices_v::mySplines.GalerkinMatrices3D,FourierCoefsPoisson_x::Fourier.FourierCoefsPoiss3D,
                                         Nt::Int64,Nstart::Int64,Nend::Int64,dt::Float64,timeInteg::Function,timestamps::Vector{Int64},energy_fMu::Vector{Float64},energy_fMu_Esq::Matrix{Float64},fMu_vprojcoefs_timestamps::Array{Float64,4},fMu_xvprojcoefs_timestamps::Array{Float64,4},
                                         PhiMu_vProjCoefs_timestamps::Array,PsiMu_vProjCoefs_timestamps::Array,L2errors::Vector{Float64},masses::Vector{Float64},ranks::Vector{Int64})
    b0vx = SplinesDLRintegs_v.b0comp1; b0vy = SplinesDLRintegs_v.b0comp2; b0vz = SplinesDLRintegs_v.b0comp3

    global savepath
    global energy_fMu_pathtext
    global energy_fMu_Esq_pathtext
    global fMu_checkpoint_pathtext
    global fMu_vprojcoefs_timestamps_pathtext
    global fMu_xvprojcoefs_timestamps_pathtext
    global PhiMu_vProjCoefs_timestamps_pathtext
    global PsiMu_vProjCoefs_timestamps_pathtext
    global L2errors_pathtext
    global masses_pathtext
    global ranks_pathtext
    global Nt_pathtext
    global Nstart_pathtext
    global Nend_pathtext
    global Ncheckpoint_pathtext

    fMu_ptr = fMu
    for nt = Nstart:Nend
        println("[INFO] $(nt)/$(Nend) (Nt = $(Nt))")
        rhs_step!(fMunew,fMu,timeInteg,dt)
        energy_fMu_Esq[:,nt+1] = HelperFuncs.computeEnergy(fMunew,xdomain,SplinesDLRintegs_v,FourierCoefsPoisson_x)
        energy_fMu[nt+1] = sqrt(sum(energy_fMu_Esq[:,nt+1]))
        L2errors[nt] = HelperFuncs.computeL2Error_v2(fMunew,fMu,xdomain,GalerkinMatrices_v)
        (fMunew_vprojcoefs,PhiMunew_vProjCoefs,PsiMunew_vProjCoefs) = HelperFuncs.compute_vprojection(fMunew,xdomain)
        fMunew_xvprojcoefs = HelperFuncs.compute_xvprojection(fMunew,xdomain,SplinesDLRintegs_v)
        if fMunew.r == 1
            mass_vyvz = dropdims(sum(fMunew_vprojcoefs.*b0vx',dims=1), dims=1)
            mass_vz = dropdims(sum(mass_vyvz.*b0vy',dims=1), dims=1)
            mass = sum(mass_vz.*b0vz',dims=1)
        else
            TensorOperations.@tensor mass[i1,i2,i3] := fMunew_vprojcoefs[k1,k2,k3] * b0vx[i1,k1] * b0vy[i2,k2] * b0vz[i3,k3]
        end
        masses[nt] = mass[1]
        ranks[nt] = fMunew.r
        fMu = fMunew
        fMunew = fMu_ptr
        fMu_ptr = fMu
        println("rank = $(ranks[nt])")

        timestamp_index = indexin(nt,timestamps)[1]
        if timestamp_index !== nothing
            println("[SAVING] Timestamp $(nt) reached, saving intermediate data.")
            fMu_vprojcoefs_timestamps[:,:,:,timestamp_index] = fMunew_vprojcoefs
            fMu_xvprojcoefs_timestamps[:,:,:,timestamp_index] = fMunew_xvprojcoefs
            PhiMu_vProjCoefs_timestamps[timestamp_index] = PhiMunew_vProjCoefs
            PsiMu_vProjCoefs_timestamps[timestamp_index] = PsiMunew_vProjCoefs
            save("$(savepath)/$(energy_fMu_pathtext).jld","data",energy_fMu)
            save("$(savepath)/$(energy_fMu_Esq_pathtext).jld","data",energy_fMu_Esq)
            save("$(savepath)/$(fMu_checkpoint_pathtext).jld","data",fMu)
            save("$(savepath)/$(fMu_vprojcoefs_timestamps_pathtext).jld","data",fMu_vprojcoefs_timestamps)
            save("$(savepath)/$(fMu_xvprojcoefs_timestamps_pathtext).jld","data",fMu_xvprojcoefs_timestamps)
            save("$(savepath)/$(PhiMu_vProjCoefs_timestamps_pathtext).jld","data",PhiMu_vProjCoefs_timestamps)
            save("$(savepath)/$(PsiMu_vProjCoefs_timestamps_pathtext).jld","data",PsiMu_vProjCoefs_timestamps)
            save("$(savepath)/$(L2errors_pathtext).jld","data",L2errors)
            save("$(savepath)/$(masses_pathtext).jld","data",masses)
            save("$(savepath)/$(ranks_pathtext).jld","data",ranks)
            save("$(savepath)/$(Nt_pathtext).jld","data",Nt)
            save("$(savepath)/$(Nstart_pathtext).jld","data",Nstart)
            save("$(savepath)/$(Nend_pathtext).jld","data",Nend)
            save("$(savepath)/$(Ncheckpoint_pathtext).jld","data",nt)
        end
    end

    return fMu
end

numThreadsBLAS = 24
numThreadsFFTW = 4
BLAS.set_num_threads(numThreadsBLAS)
FFTW.set_num_threads(numThreadsFFTW)

truncsvd_tol = 1e-6
cg_tol = 1e-5
cg_maxiters = 500
apply_sylvester_nobconds = mySplines.apply_poisson1_tenop_nobconds
integrator = Integrators.rungekutta_ssp
rosbluth_derivs = false
hess_symm = true
adaptive_rank = true

v_max = 8.0; v_min = -v_max
vx_min = v_min; vx_max = v_max
vy_min = v_min; vy_max = v_max
vz_min = v_min; vz_max = v_max

#N = 16
Nx = 32
Ny = 32
Nz = 32
#Nv_knots = 30
Nvx_knots = 59
Nvy_knots = 59
Nvz_knots = 59
splineorder = 3
splineorder_vx = splineorder
splineorder_vy = splineorder
splineorder_vz = splineorder
rMu = 2
knudsInv = 4*pi

### Test cases ###
# 0: Sum of two gaussians
# 1: linear Landau damping
# 2: non-linear Landau damping
# 3: two-stream instability
testcase = 1
if testcase == 0
    testname = "equilibrium"
    time_final = 80
    dt_approx = 0.02
    Nt = Int64(ceil(time_final/dt_approx))
    dt = time_final/Nt

    mMu = 2.0; kapMu = -1; aMu = 0.5; bMu = aMu; cMu = aMu; alphaMu = 0.00; betaMu = alphaMu; gammaMu = alphaMu;

    x_min = 0.0; x_max = 2*pi/aMu
    y_min = 0.0; y_max = 2*pi/bMu
    z_min = 0.0; z_max = 2*pi/cMu

    xdomain = Initialize.init_domain_period(x_min,x_max,Nx,y_min,y_max,Ny,z_min,z_max,Nz)

    u1x = 1.25; u1y = 1.25; u1z = 1.25
    u2x = -u1x; u2y = -u1y; u2z = -u1z
    funcx(x::Vector{Float64},y::Vector{Float64},z::Vector{Float64}) = reshape(kron( ones(size(z)), kron( ones(size(y)),ones(size(x))) ), (Nx,Ny,Nz))
    funcv(vx::Vector{Float64},vy::Vector{Float64},vz::Vector{Float64}) = 0.5*(Initialize.compute_fv1(vx.-u1x,vy.-u1y,vz.-u1z,mMu) .+ Initialize.compute_fv1(vx.-u2x,vy.-u2y,vz.-u2z,mMu))

elseif testcase == 1
    testname = "linear-landau-damping"
    time_final = 10
    dt_approx = 0.005
    Nt = Int64(ceil(time_final/dt_approx))
    dt = time_final/Nt

    mMu = 1.0; kapMu = -1; aMu = 1.0; bMu = aMu; cMu = aMu; alphaMu = 0.01; betaMu = 0.0; gammaMu = 0.0;

    x_min = 0.0; x_max = 2*pi/aMu
    y_min = 0.0; y_max = 2*pi/bMu
    z_min = 0.0; z_max = 2*pi/cMu

    xdomain = Initialize.init_domain_period(x_min,x_max,Nx,y_min,y_max,Ny,z_min,z_max,Nz)

    funcx(x::Vector{Float64},y::Vector{Float64},z::Vector{Float64}) = Initialize.compute_fx(x,y,z,alphaMu,betaMu,gammaMu,aMu,bMu,cMu)
    funcv(vx::Vector{Float64},vy::Vector{Float64},vz::Vector{Float64}) = Initialize.compute_fv1(vx,vy,vz,mMu)

elseif testcase == 2
    testname = "nonlinear-landau-damping"
    time_final = 40
    dt_approx = 0.005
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
    testname = "two-stream-instability_einkemmer"
    time_final = 40
    dt_approx = 0.01
    Nt = Int64(ceil(time_final/dt_approx))
    dt = time_final/Nt

    mMu = 1.0; kapMu = -1; aMu = 0.2; bMu = aMu; cMu = aMu; alphaMu = 0.001; betaMu = 0.0; gammaMu = 0.0;

    x_min = 0.0; x_max = 2*pi/aMu
    y_min = 0.0; y_max = 2*pi/bMu
    z_min = 0.0; z_max = 2*pi/cMu

    xdomain = Initialize.init_domain_period(x_min,x_max,Nx,y_min,y_max,Ny,z_min,z_max,Nz)

    ux = 2.4; uy = 0.0; uz = 0.0
    funcx(x::Vector{Float64},y::Vector{Float64},z::Vector{Float64}) = Initialize.compute_fx(x,y,z,alphaMu,betaMu,gammaMu,aMu,bMu,cMu)
    funcv(vx::Vector{Float64},vy::Vector{Float64},vz::Vector{Float64}) = Initialize.compute_fv3(vx,vy,vz,ux,uy,uz,mMu)

else
    println("Please choose a test case from 0 to 3. Current value = $(testcase)") 
    exit()
end

#Nt = 1
try
    global Nstart = parse(Int64,ARGS[1])
    global Nend = parse(Int64,ARGS[2])
catch
    global Nstart = 1
    global Nend = Nt
end
@assert Nend <= Nt
println("Nstart = $(Nstart), Nend = $(Nend)")

(FourierCoefsGradient_x,FourierCoefsHessian_x,FourierCoefsPoisson_x) = Fourier.init_fouriercoefs(xdomain)

boundconds = Nothing()
boundcondsvx = boundconds
boundcondsvy = boundconds
boundcondsvz = boundconds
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

Nvx_eval = 2*Nvx + 1
Nvy_eval = 2*Nvy + 1
Nvz_eval = 2*Nvz + 1
dvx_eval = (v_max-v_min)/(Nvx_eval-1)
dvy_eval = (v_max-v_min)/(Nvy_eval-1)
dvz_eval = (v_max-v_min)/(Nvz_eval-1)
vx_eval = collect(v_min:dvx_eval:v_max)
vy_eval = collect(v_min:dvy_eval:v_max)
vz_eval = collect(v_min:dvz_eval:v_max)
vs_eval = (vx_eval,vy_eval,vz_eval)

boundtensors_loadpath = "saveddata/boundarytensors_oldgaussquadpts"
rosbluth_text = ""
if !rosbluth_derivs
    rosbluth_text = "rosbluth"
    #(BoundaryTensorsPhi,BoundaryTensorsPsi) = InhomoDirichlet.load_boundarytensors_rosbluth(BSplines_v,boundtensors_loadpath,splineorder,v_max)
    (BoundaryTensorsPhi,BoundaryTensorsPsi) = InhomoDirichlet.load_boundarytensors_rosbluth_symm(BSplines_v,boundtensors_loadpath,splineorder,v_max)
elseif hess_symm
    rosbluth_text = "rosbluthderivs_symm"
    BoundaryTensorsPhi = InhomoDirichlet.load_boundarytensors_gradphi_symm(BSplines_v,boundtensors_loadpath,splineorder,v_max)
    BoundaryTensorsPsi = InhomoDirichlet.load_boundarytensors_hesspsi_symm(BSplines_v,boundtensors_loadpath,splineorder,v_max)
else
    rosbluth_text = "rosbluthderivs_nosymm"
    BoundaryTensorsPhi = InhomoDirichlet.load_boundarytensors_gradphi(BSplines_v,boundtensors_loadpath,splineorder,v_max)
    BoundaryTensorsPsi = InhomoDirichlet.load_boundarytensors_hesspsi(BSplines_v,boundtensors_loadpath,splineorder,v_max)
end
#BoundaryTensorsPhi = Nothing()
#BoundaryTensorsPsi = Nothing()
#BoundaryTensorsGradPhi = Nothing()
#BoundaryTensorsHessPsi = Nothing()

EvaluationMatrices_v = mySplines.compute_evaluation_matrices(vx_eval,vy_eval,vz_eval,BSplines_v)
GalerkinMatrices_v = mySplines.compute_galerkin_matrices(BSplines_v)
GalerkinTensors_v = mySplines.compute_galerkin_tensors(BSplines_v)
SplinesDLRintegs_v = mySplines.compute_dynlowrank_integrals(BSplines_v)

Bvx = EvaluationMatrices_v.Bcomp1
Bvy = EvaluationMatrices_v.Bcomp2
Bvz = EvaluationMatrices_v.Bcomp3
Mvx = GalerkinMatrices_v.Mcomp1_00
Mvy = GalerkinMatrices_v.Mcomp2_00
Mvz = GalerkinMatrices_v.Mcomp3_00
b0vx = SplinesDLRintegs_v.b0comp1
b0vy = SplinesDLRintegs_v.b0comp2
b0vz = SplinesDLRintegs_v.b0comp3

if adaptive_rank
    global savepath = "saveddata/$(testname)_$(rosbluth_text)_adaptrank_order$(splineorder)_vmax$(v_max)_Nx$(Nx)$(Ny)$(Nz)_Nvknots$(Nvx_knots)$(Nvy_knots)$(Nvz_knots)_T$(time_final)_dt$(dt)_knudsInv$(knudsInv/pi)pi"
    loadpath = "saveddata/$(testname)_$(rosbluth_text)_adaptrank_order$(splineorder)_vmax$(v_max)_Nx$(Nx)$(Ny)$(Nz)_Nvknots$(Nvx_knots)$(Nvy_knots)$(Nvz_knots)_T$(time_final)_dt$(dt)_knudsInv$(knudsInv/pi)pi"
else
    global savepath = "saveddata/$(testname)_$(rosbluth_text)_rank$(rMu)_order$(splineorder)_vmax$(v_max)_Nx$(Nx)$(Ny)$(Nz)_Nvknots$(Nvx_knots)$(Nvy_knots)$(Nvz_knots)_T$(time_final)_dt$(dt)_knudsInv$(knudsInv/pi)pi"
    loadpath = "saveddata/$(testname)_$(rosbluth_text)_rank$(rMu)_order$(splineorder)_vmax$(v_max)_Nx$(Nx)$(Ny)$(Nz)_Nvknots$(Nvx_knots)$(Nvy_knots)$(Nvz_knots)_T$(time_final)_dt$(dt)_knudsInv$(knudsInv/pi)pi"
end
timestamps_pathtext = "timestamps"
energy_fMu_pathtext = "energy_fMu"
energy_fMu_Esq_pathtext = "energy_fMu_Esq"
fMu_checkpoint_pathtext = "fMu_checkpoint"
fMu_vprojcoefs_timestamps_pathtext = "fMu_vprojcoefs_timestamps"
fMu_xvprojcoefs_timestamps_pathtext = "fMu_xvprojcoefs_timestamps"
PhiMu_vProjCoefs_timestamps_pathtext = "PhiMu_vProjCoefs_timestamps"
PsiMu_vProjCoefs_timestamps_pathtext = "PsiMu_vProjCoefs_timestamps"
L2errors_pathtext = "L2errors"
masses_pathtext = "masses"
ranks_pathtext = "ranks"
Nt_pathtext = "Nt"
Nstart_pathtext = "Nstart"
Nend_pathtext = "Nend"
Ncheckpoint_pathtext = "Ncheckpoint"

try
    global timestamps = load("$(loadpath)/$(timestamps_pathtext).jld")["data"]
    global fMu = load("$(loadpath)/$(fMu_checkpoint_pathtext).jld")["data"]
    global fMu_vprojcoefs_timestamps = load("$(loadpath)/$(fMu_vprojcoefs_timestamps_pathtext).jld")["data"]
    global fMu_xvprojcoefs_timestamps = load("$(loadpath)/$(fMu_xvprojcoefs_timestamps_pathtext).jld")["data"]
    global PhiMu_vProjCoefs_timestamps = load("$(loadpath)/$(PhiMu_vProjCoefs_timestamps_pathtext).jld")["data"]
    global PsiMu_vProjCoefs_timestamps = load("$(loadpath)/$(PsiMu_vProjCoefs_timestamps_pathtext).jld")["data"]
    global energy_fMu = load("$(loadpath)/$(energy_fMu_pathtext).jld")["data"]
    global energy_fMu_Esq = load("$(loadpath)/$(energy_fMu_Esq_pathtext).jld")["data"]
    global L2errors = load("$(loadpath)/$(L2errors_pathtext).jld")["data"]
    global masses = load("$(loadpath)/$(masses_pathtext).jld")["data"]
    global ranks = load("$(loadpath)/$(ranks_pathtext).jld")["data"]
    global Ncheckpoint = load("$(loadpath)/$(Ncheckpoint_pathtext).jld")["data"]
catch
    global timestamps = collect(0:50:Nt)
    timestamps[1] = 1
    global num_timestamps = length(timestamps)
    save("$(savepath)/$(timestamps_pathtext).jld","data",timestamps)
    global Nstart = 1
    global Ncheckpoint = 1

    global fMuInit_svd = Initialize.compute_fInit_svd(xdomain,vdomain,rMu,funcx,funcv,bsplines3,quadpoints3,quadweights3,GalerkinMatrices_v,kapMu,mMu;rosbluth_derivs=rosbluth_derivs,hess_symm=hess_symm)
    global fMu = deepcopy(fMuInit_svd)
    global fMu_vprojcoefs_timestamps = zeros((Nvx,Nvy,Nvz,num_timestamps))
    global fMu_xvprojcoefs_timestamps = zeros((Nx,Nvx,Nvy,num_timestamps))
    if !rosbluth_derivs
        global PhiMu_vProjCoefs_timestamps = Array{AbstractArray{Float64,3}}(undef,num_timestamps)
        global PsiMu_vProjCoefs_timestamps = Array{AbstractArray{Float64,3}}(undef,num_timestamps)
    elseif hess_symm
        global PhiMu_vProjCoefs_timestamps = Array{Structs.GradPhiCoefs}(undef,num_timestamps)
        global PsiMu_vProjCoefs_timestamps = Array{Structs.HessPsiCoefs_Symm}(undef,num_timestamps)
    else
        global PhiMu_vProjCoefs_timestamps = Array{Structs.GradPhiCoefs}(undef,num_timestamps)
        global PsiMu_vProjCoefs_timestamps = Array{Structs.HessPsiCoefs_NoSymm}(undef,num_timestamps)
    end
    global energy_fMu_Esq = zeros((3,Nt+1))
    energy_fMu_Esq[:,1] = HelperFuncs.computeEnergy(fMu,xdomain,SplinesDLRintegs_v,FourierCoefsPoisson_x)
    global energy_fMu = zeros((Nt+1,))
    energy_fMu[1] = sqrt(sum(energy_fMu_Esq[:,1]))
    global L2errors = zeros((Nt,))
    global masses = zeros((Nt,))
    global ranks = zeros(Int64,(Nt,))
end

checkpoint_rank = ranks[Ncheckpoint]
if checkpoint_rank > 0 && rMu != checkpoint_rank
    rMu = checkpoint_rank
end

ConjGradParams_XVupdate = mySplines.initialize_cg_parameters((Nvx-2,Nvy-2,Nvz-2),rMu,apply_sylvester_nobconds,apply_sylvester_nobconds,cg_tol,cg_maxiters)
ConjGradParams_Supdate = mySplines.initialize_cg_parameters((Nvx-2,Nvy-2,Nvz-2),rMu,apply_sylvester_nobconds,apply_sylvester_nobconds,cg_tol,cg_maxiters)

fMu_fin = deepcopy(fMu)
println("[INFO] Nstart = $(Nstart)")
if adaptive_rank
    updatefMu_step!(fMu_out::Structs.fSVD3D,fMu_in::Structs.fSVD3D,timeInteg_in::Function,dt_in::Float64) = TwoParticle.updatef_BUG_adaptrank!(fMu_out,fMu_in,FourierCoefsGradient_x,FourierCoefsPoisson_x,GalerkinMatrices_v,BoundaryTensorsPhi,BoundaryTensorsPsi,GalerkinTensors_v,SplinesDLRintegs_v,ConjGradParams_XVupdate,ConjGradParams_Supdate,timeInteg_in,dt_in,knudsInv,truncsvd_tol)
else
    updatefMu_step!(fMu_out::Structs.fSVD3D,fMu_in::Structs.fSVD3D,timeInteg_in::Function,dt_in::Float64) = TwoParticle.updatef_BUG_fixedrank!(fMu_out,fMu_in,FourierCoefsGradient_x,FourierCoefsPoisson_x,GalerkinMatrices_v,BoundaryTensorsPhi,BoundaryTensorsPsi,GalerkinTensors_v,SplinesDLRintegs_v,ConjGradParams_XVupdate,ConjGradParams_Supdate,timeInteg_in,dt_in,knudsInv)
end
@time run_simulation_FokkPlank_3DBUG!(fMu_fin,fMu,updatefMu_step!,xdomain,SplinesDLRintegs_v,GalerkinMatrices_v,FourierCoefsPoisson_x,Nt,Nstart,Nend,dt,integrator,timestamps,energy_fMu,energy_fMu_Esq,fMu_vprojcoefs_timestamps,fMu_xvprojcoefs_timestamps,PhiMu_vProjCoefs_timestamps,PsiMu_vProjCoefs_timestamps,L2errors,masses,ranks)
println("[INFO] Nend = $(Nend)")
save("$(savepath)/$(timestamps_pathtext).jld","data",timestamps)
save("$(savepath)/$(energy_fMu_pathtext).jld","data",energy_fMu)
save("$(savepath)/$(energy_fMu_Esq_pathtext).jld","data",energy_fMu_Esq)
save("$(savepath)/$(fMu_checkpoint_pathtext).jld","data",fMu_fin)
save("$(savepath)/$(fMu_vprojcoefs_timestamps_pathtext).jld","data",fMu_vprojcoefs_timestamps)
save("$(savepath)/$(fMu_xvprojcoefs_timestamps_pathtext).jld","data",fMu_xvprojcoefs_timestamps)
save("$(savepath)/$(PhiMu_vProjCoefs_timestamps_pathtext).jld","data",PhiMu_vProjCoefs_timestamps)
save("$(savepath)/$(PsiMu_vProjCoefs_timestamps_pathtext).jld","data",PsiMu_vProjCoefs_timestamps)
save("$(savepath)/$(L2errors_pathtext).jld","data",L2errors)
save("$(savepath)/$(masses_pathtext).jld","data",masses)
save("$(savepath)/$(ranks_pathtext).jld","data",ranks)
save("$(savepath)/$(Nt_pathtext).jld","data",Nt)
save("$(savepath)/$(Nstart_pathtext).jld","data",Nstart)
save("$(savepath)/$(Nend_pathtext).jld","data",Nend)
save("$(savepath)/$(Ncheckpoint_pathtext).jld","data",Nend)
