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

# Time steps Nstart,...,Nend (of Nt) of size dt, where rhs_step!(fnew,f,timeInteg,dt) performs one step of the BUG integrator. f is the solution after
# step Nstart-1 and fnew a second variable of the same type; both are overwritten. Returns the solution after step Nend.
# After each step nt, the following quantities are computed and stored in the given arrays:
#   energy_Esq[:,nt+1]  ∫E_d² dx for d = x, y, z, and energy[nt+1] = (∫|E|² dx)^(1/2) (the first entry belongs to the initial value)
#   L2errors[nt]        L²-norm of the difference to the previous time step
#   masses[nt]          mass 1/|Ω_x| ∫∫f dv dx
#   ranks[nt]           rank of f
# At the time steps in timestamps, the averages of f, φ, ψ over x and the projection of f onto (x,v_x,v_y) are also stored, and all arrays and f
# itself (as checkpoint for a restart) are saved to the global directory savepath
function run_simulation_FokkPlank_3DBUG!(fnew::Structs.fSVD3D,f::Structs.fSVD3D,rhs_step!::Function,xdomain::Structs.xDomain3D,SplinesDLRintegs_v::mySplines.DynamicalLowRankIntegrals3D,GalerkinMatrices_v::mySplines.GalerkinMatrices3D,FourierCoefsPoisson_x::Fourier.FourierCoefsPoiss3D,
                                         Nt::Int64,Nstart::Int64,Nend::Int64,dt::Float64,timeInteg::Function,timestamps::Vector{Int64},energy::Vector{Float64},energy_Esq::Matrix{Float64},f_vprojcoefs_timestamps::Array{Float64,4},f_xvprojcoefs_timestamps::Array{Float64,4},
                                         phi_vprojcoefs_timestamps::Array,psi_vprojcoefs_timestamps::Array,L2errors::Vector{Float64},masses::Vector{Float64},ranks::Vector{Int64})
    intBvx = SplinesDLRintegs_v.intBcomp1; intBvy = SplinesDLRintegs_v.intBcomp2; intBvz = SplinesDLRintegs_v.intBcomp3

    global savepath
    global energy_pathtext
    global energy_Esq_pathtext
    global f_checkpoint_pathtext
    global f_vprojcoefs_timestamps_pathtext
    global f_xvprojcoefs_timestamps_pathtext
    global phi_vprojcoefs_timestamps_pathtext
    global psi_vprojcoefs_timestamps_pathtext
    global L2errors_pathtext
    global masses_pathtext
    global ranks_pathtext
    global Nt_pathtext
    global Nstart_pathtext
    global Nend_pathtext
    global Ncheckpoint_pathtext

    f_ptr = f
    for nt = Nstart:Nend
        println("[INFO] $(nt)/$(Nend) (Nt = $(Nt))")
        rhs_step!(fnew,f,timeInteg,dt)
        energy_Esq[:,nt+1] = HelperFuncs.computeEnergy(fnew,xdomain,SplinesDLRintegs_v,FourierCoefsPoisson_x)
        energy[nt+1] = sqrt(sum(energy_Esq[:,nt+1]))
        L2errors[nt] = HelperFuncs.computeL2Error_v2(fnew,f,xdomain,GalerkinMatrices_v)
        (fnew_vprojcoefs,phinew_vprojcoefs,psinew_vprojcoefs) = HelperFuncs.compute_vprojection(fnew,xdomain)
        fnew_xvprojcoefs = HelperFuncs.compute_xvprojection(fnew,xdomain,SplinesDLRintegs_v)
        if fnew.r == 1
            mass_vyvz = dropdims(sum(fnew_vprojcoefs.*intBvx',dims=1), dims=1)
            mass_vz = dropdims(sum(mass_vyvz.*intBvy',dims=1), dims=1)
            mass = sum(mass_vz.*intBvz',dims=1)
        else
            TensorOperations.@tensor mass[q1,q2,q3] := fnew_vprojcoefs[l1,l2,l3] * intBvx[q1,l1] * intBvy[q2,l2] * intBvz[q3,l3]
        end
        masses[nt] = mass[1]
        ranks[nt] = fnew.r
        f = fnew
        fnew = f_ptr
        f_ptr = f
        println("rank = $(ranks[nt])")

        timestamp_index = indexin(nt,timestamps)[1]
        if timestamp_index !== nothing
            println("[SAVING] Timestamp $(nt) reached, saving intermediate data.")
            f_vprojcoefs_timestamps[:,:,:,timestamp_index] = fnew_vprojcoefs
            f_xvprojcoefs_timestamps[:,:,:,timestamp_index] = fnew_xvprojcoefs
            phi_vprojcoefs_timestamps[timestamp_index] = phinew_vprojcoefs
            psi_vprojcoefs_timestamps[timestamp_index] = psinew_vprojcoefs
            save("$(savepath)/$(energy_pathtext).jld","data",energy)
            save("$(savepath)/$(energy_Esq_pathtext).jld","data",energy_Esq)
            save("$(savepath)/$(f_checkpoint_pathtext).jld","data",f)
            save("$(savepath)/$(f_vprojcoefs_timestamps_pathtext).jld","data",f_vprojcoefs_timestamps)
            save("$(savepath)/$(f_xvprojcoefs_timestamps_pathtext).jld","data",f_xvprojcoefs_timestamps)
            save("$(savepath)/$(phi_vprojcoefs_timestamps_pathtext).jld","data",phi_vprojcoefs_timestamps)
            save("$(savepath)/$(psi_vprojcoefs_timestamps_pathtext).jld","data",psi_vprojcoefs_timestamps)
            save("$(savepath)/$(L2errors_pathtext).jld","data",L2errors)
            save("$(savepath)/$(masses_pathtext).jld","data",masses)
            save("$(savepath)/$(ranks_pathtext).jld","data",ranks)
            save("$(savepath)/$(Nt_pathtext).jld","data",Nt)
            save("$(savepath)/$(Nstart_pathtext).jld","data",Nstart)
            save("$(savepath)/$(Nend_pathtext).jld","data",Nend)
            save("$(savepath)/$(Ncheckpoint_pathtext).jld","data",nt)
        end
    end

    return f
end

### Parameters ###
numThreadsBLAS = 24
numThreadsFFTW = 4
BLAS.set_num_threads(numThreadsBLAS)
FFTW.set_num_threads(numThreadsFFTW)

tol_CG = 1e-5 # tolerance of the conjugate gradient method; the tolerance tol_rank of the rank truncation is set for each test case below
cg_maxiters = 500
apply_poisson = mySplines.apply_poisson1_tenop_nobconds
integrator = Integrators.rungekutta_ssp
adaptive_rank = true

v_max = 8.0; v_min = -v_max
vx_min = v_min; vx_max = v_max
vy_min = v_min; vy_max = v_max
vz_min = v_min; vz_max = v_max

Nx = 32
Ny = 32
Nz = 32
Nvx_knots = 29
Nvy_knots = 29
Nvz_knots = 29
splineorder = 3 # order k of the B-splines
splineorder_vx = splineorder
splineorder_vy = splineorder
splineorder_vz = splineorder
r = 2 # rank (with adaptive_rank: initial rank)
# Prefactor of the collision term, knudsInv = 4π/Kn, i.e. 4*pi corresponds to Kn = 1 and 0.0 to the collisionless case.
# The solver computes the Rosenbluth potentials from Δφ = f and Δψ = φ, whereas the paper has Δφ = 4πf. The collision
# term is linear in φ and ψ, so that the factor 4π included here effectively gives the potentials of the paper
knudsInv = 4*pi
save_interval = 50 # number of time steps after which the results are saved

### Test cases ###
# 0: relaxation of a sum of two gaussians to equilibrium (Experiment 1, eq:initialvalue_experiment1)
# 1: linear Landau damping (Experiment 2, eq:initialvalue_linearlandau)
# 2: two-stream instability in v_x and v_y (Experiment 3, eq:initialvalue_two-stream)
# Parameters of the initial value: wave number a = b = c, amplitudes alpha, beta, gamma in x, y, z, velocity v_0 = (v0x,v0y,v0z),
# particle mass m and charge kappa (m = 1 and κ = -1 in the paper)
testcase = 1
if testcase == 0
    testname = "equilibrium"
    tol_rank = 1e-6
    time_final = 250
    save_interval = 100
    dt_approx = 0.02
    Nt = Int64(ceil(time_final/dt_approx))
    dt = time_final/Nt

    m = 2.0; kappa = -1; a = 0.5; b = a; c = a; alpha = 0.00; beta = alpha; gamma = alpha;

    x_min = 0.0; x_max = 2*pi/a
    y_min = 0.0; y_max = 2*pi/b
    z_min = 0.0; z_max = 2*pi/c

    xdomain = Initialize.init_domain_period(x_min,x_max,Nx,y_min,y_max,Ny,z_min,z_max,Nz)

    v0x = 1.25; v0y = 1.25; v0z = 1.25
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

# First and last time step of this run, given as command-line arguments (default: all Nt time steps)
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

# Points in v at which f can be evaluated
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

# Directories of the precomputed boundary tensors and of the saved data (adapt, or set the environment variables)
boundtensors_loadpath = get(ENV,"BOUNDARYTENSOR_DIR",joinpath(@__DIR__,"saveddata","boundarytensors"))
saveddata_path = get(ENV,"SAVEDDATA_DIR",joinpath(@__DIR__,"saveddata"))
(BoundaryTensorsPhi,BoundaryTensorsPsi) = InhomoDirichlet.load_boundarytensors_rosbluth_symm(BSplines_v,boundtensors_loadpath,splineorder,v_max)

# Matrices and tensors of the B-splines: values at the evaluation points, mass/Cholesky/stiffness matrices M, L, S, tensors T^{s1,s2,s3}, and M̄, M̃, ∫B dv
EvaluationMatrices_v = mySplines.compute_evaluation_matrices(vx_eval,vy_eval,vz_eval,BSplines_v)
GalerkinMatrices_v = mySplines.compute_galerkin_matrices(BSplines_v)
GalerkinTensors_v = mySplines.compute_galerkin_tensors(BSplines_v)
SplinesDLRintegs_v = mySplines.compute_dynlowrank_integrals(BSplines_v)

Bvx = EvaluationMatrices_v.Bcomp1
Bvy = EvaluationMatrices_v.Bcomp2
Bvz = EvaluationMatrices_v.Bcomp3
Mvx = GalerkinMatrices_v.Mcomp1
Mvy = GalerkinMatrices_v.Mcomp2
Mvz = GalerkinMatrices_v.Mcomp3
intBvx = SplinesDLRintegs_v.intBcomp1
intBvy = SplinesDLRintegs_v.intBcomp2
intBvz = SplinesDLRintegs_v.intBcomp3

# Directory of the results, named after the parameters
if adaptive_rank
    global savepath = "$(saveddata_path)/$(testname)_rosbluth_adaptrank_order$(splineorder)_vmax$(v_max)_Nx$(Nx)$(Ny)$(Nz)_Nvknots$(Nvx_knots)$(Nvy_knots)$(Nvz_knots)_T$(time_final)_dt$(dt)_knudsInv$(knudsInv/pi)pi_tolrank$(tol_rank)_tolcg$(tol_CG)"
    loadpath = "$(saveddata_path)/$(testname)_rosbluth_adaptrank_order$(splineorder)_vmax$(v_max)_Nx$(Nx)$(Ny)$(Nz)_Nvknots$(Nvx_knots)$(Nvy_knots)$(Nvz_knots)_T$(time_final)_dt$(dt)_knudsInv$(knudsInv/pi)pi_tolrank$(tol_rank)_tolcg$(tol_CG)"
else
    global savepath = "$(saveddata_path)/$(testname)_rosbluth_rank$(r)_order$(splineorder)_vmax$(v_max)_Nx$(Nx)$(Ny)$(Nz)_Nvknots$(Nvx_knots)$(Nvy_knots)$(Nvz_knots)_T$(time_final)_dt$(dt)_knudsInv$(knudsInv/pi)pi_tolrank$(tol_rank)_tolcg$(tol_CG)"
    loadpath = "$(saveddata_path)/$(testname)_rosbluth_rank$(r)_order$(splineorder)_vmax$(v_max)_Nx$(Nx)$(Ny)$(Nz)_Nvknots$(Nvx_knots)$(Nvy_knots)$(Nvz_knots)_T$(time_final)_dt$(dt)_knudsInv$(knudsInv/pi)pi_tolrank$(tol_rank)_tolcg$(tol_CG)"
end
# Names of the saved files. They are not adapted to the notation of the paper, so that existing results can still be read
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

# Restart from the last checkpoint in loadpath; if there is none, start from the initial value
try
    global timestamps = load("$(loadpath)/$(timestamps_pathtext).jld")["data"]
    global f = load("$(loadpath)/$(f_checkpoint_pathtext).jld")["data"]
    global f_vprojcoefs_timestamps = load("$(loadpath)/$(f_vprojcoefs_timestamps_pathtext).jld")["data"]
    global f_xvprojcoefs_timestamps = load("$(loadpath)/$(f_xvprojcoefs_timestamps_pathtext).jld")["data"]
    global phi_vprojcoefs_timestamps = load("$(loadpath)/$(phi_vprojcoefs_timestamps_pathtext).jld")["data"]
    global psi_vprojcoefs_timestamps = load("$(loadpath)/$(psi_vprojcoefs_timestamps_pathtext).jld")["data"]
    global energy = load("$(loadpath)/$(energy_pathtext).jld")["data"]
    global energy_Esq = load("$(loadpath)/$(energy_Esq_pathtext).jld")["data"]
    global L2errors = load("$(loadpath)/$(L2errors_pathtext).jld")["data"]
    global masses = load("$(loadpath)/$(masses_pathtext).jld")["data"]
    global ranks = load("$(loadpath)/$(ranks_pathtext).jld")["data"]
    global Ncheckpoint = load("$(loadpath)/$(Ncheckpoint_pathtext).jld")["data"]
catch
    global timestamps = collect(0:save_interval:Nt)
    timestamps[1] = 1
    global num_timestamps = length(timestamps)
    save("$(savepath)/$(timestamps_pathtext).jld","data",timestamps)
    global Nstart = 1
    global Ncheckpoint = 1

    global f_init = Initialize.compute_fInit_svd(xdomain,vdomain,r,funcx,funcv,bsplines3,quadpoints3,quadweights3,GalerkinMatrices_v,kappa,m)
    global f = deepcopy(f_init)
    global f_vprojcoefs_timestamps = zeros((Nvx,Nvy,Nvz,num_timestamps))
    global f_xvprojcoefs_timestamps = zeros((Nx,Nvx,Nvy,num_timestamps))
    global phi_vprojcoefs_timestamps = Array{AbstractArray{Float64,3}}(undef,num_timestamps)
    global psi_vprojcoefs_timestamps = Array{AbstractArray{Float64,3}}(undef,num_timestamps)
    global energy_Esq = zeros((3,Nt+1))
    energy_Esq[:,1] = HelperFuncs.computeEnergy(f,xdomain,SplinesDLRintegs_v,FourierCoefsPoisson_x)
    global energy = zeros((Nt+1,))
    energy[1] = sqrt(sum(energy_Esq[:,1]))
    global L2errors = zeros((Nt,))
    global masses = zeros((Nt,))
    global ranks = zeros(Int64,(Nt,))
end

# The variables of the conjugate gradient method have the size of the current rank
checkpoint_rank = ranks[Ncheckpoint]
if checkpoint_rank > 0 && r != checkpoint_rank
    r = checkpoint_rank
end

ConjGradParams_XVupdate = mySplines.initialize_cg_parameters((Nvx-2,Nvy-2,Nvz-2),r,apply_poisson,apply_poisson,tol_CG,cg_maxiters)
ConjGradParams_Supdate = mySplines.initialize_cg_parameters((Nvx-2,Nvy-2,Nvz-2),r,apply_poisson,apply_poisson,tol_CG,cg_maxiters)

f_final = deepcopy(f)
println("[INFO] Nstart = $(Nstart)")
# One step of the rank-adaptive or the fixed-rank BUG integrator with the precomputed matrices and tensors
if adaptive_rank
    update_f_step!(f_out::Structs.fSVD3D,f_in::Structs.fSVD3D,timeInteg_in::Function,dt_in::Float64) = TwoParticle.updatef_BUG_adaptrank!(f_out,f_in,FourierCoefsGradient_x,FourierCoefsPoisson_x,GalerkinMatrices_v,BoundaryTensorsPhi,BoundaryTensorsPsi,GalerkinTensors_v,SplinesDLRintegs_v,ConjGradParams_XVupdate,ConjGradParams_Supdate,timeInteg_in,dt_in,knudsInv,tol_rank)
else
    update_f_step!(f_out::Structs.fSVD3D,f_in::Structs.fSVD3D,timeInteg_in::Function,dt_in::Float64) = TwoParticle.updatef_BUG_fixedrank!(f_out,f_in,FourierCoefsGradient_x,FourierCoefsPoisson_x,GalerkinMatrices_v,BoundaryTensorsPhi,BoundaryTensorsPsi,GalerkinTensors_v,SplinesDLRintegs_v,ConjGradParams_XVupdate,ConjGradParams_Supdate,timeInteg_in,dt_in,knudsInv)
end
f_final = @time run_simulation_FokkPlank_3DBUG!(f_final,f,update_f_step!,xdomain,SplinesDLRintegs_v,GalerkinMatrices_v,FourierCoefsPoisson_x,Nt,Nstart,Nend,dt,integrator,timestamps,energy,energy_Esq,f_vprojcoefs_timestamps,f_xvprojcoefs_timestamps,phi_vprojcoefs_timestamps,psi_vprojcoefs_timestamps,L2errors,masses,ranks)
println("[INFO] Nend = $(Nend)")
save("$(savepath)/$(timestamps_pathtext).jld","data",timestamps)
save("$(savepath)/$(energy_pathtext).jld","data",energy)
save("$(savepath)/$(energy_Esq_pathtext).jld","data",energy_Esq)
save("$(savepath)/$(f_checkpoint_pathtext).jld","data",f_final)
save("$(savepath)/$(f_vprojcoefs_timestamps_pathtext).jld","data",f_vprojcoefs_timestamps)
save("$(savepath)/$(f_xvprojcoefs_timestamps_pathtext).jld","data",f_xvprojcoefs_timestamps)
save("$(savepath)/$(phi_vprojcoefs_timestamps_pathtext).jld","data",phi_vprojcoefs_timestamps)
save("$(savepath)/$(psi_vprojcoefs_timestamps_pathtext).jld","data",psi_vprojcoefs_timestamps)
save("$(savepath)/$(L2errors_pathtext).jld","data",L2errors)
save("$(savepath)/$(masses_pathtext).jld","data",masses)
save("$(savepath)/$(ranks_pathtext).jld","data",ranks)
save("$(savepath)/$(Nt_pathtext).jld","data",Nt)
save("$(savepath)/$(Nstart_pathtext).jld","data",Nstart)
save("$(savepath)/$(Nend_pathtext).jld","data",Nend)
save("$(savepath)/$(Ncheckpoint_pathtext).jld","data",Nend)
