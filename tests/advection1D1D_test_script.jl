# Linear advection with constant coefficients in one dimension of x and v: compares the numerical solution of the fixed-rank BUG integrator
# with the exact solution, which is the shifted initial value. Change advection_x and advection_v for advection in x or v only
using PyPlot
using LinearAlgebra
using SparseArrays
using TensorToolbox
using TensorOperations
using FFTW
using BSplineKit
using Polynomials
using SpecialPolynomials
using Trapz
using Test
using JLD
include("./../structs.jl")
include("./../fourier.jl")
include("./../splines.jl")
include("./../innerproducts.jl")
include("./../coefficients.jl")
include("./../helperfuncs.jl")
include("./../initialize.jl")
include("./../inhomodirichlet.jl")
include("./../twoparticle3D.jl")
include("./../integrators.jl")

# Nt time steps of size dt, starting from f; rhs_step performs a single step with the time integrator timeInteg
function run_simulation(f::Structs.fSVD,rhs_step::Function,Nt::Int64,dt::Float64,timeInteg::Function)

    for nt = 0:Nt-1
        #println("$(nt+1)/$(Nt)")
        fnew = rhs_step(f,timeInteg,dt)
        #println("rank = $(size(f.S)[1])")
        f = fnew
    end

    return f
end

kappa = -1; a = 0.5; alpha = 1.0
x_min = 0.0; x_max = 2*pi/a
Nx = 128

# We want to test with simulation times that check for periodicity
# in x: if the v-domain is too small, advection in v-direction results
# in the gaussian peak approaching the boundary. Since we are considering
# Dirichlet boundary conditions in the original problem, the numerical solution
# in the advection tests deviates further from the analytical solution the
# closer the gaussian peak is to the boundaries. Conclusion: set v-domain twice
# as large as x-domain to allow for longer time simulations for advection in v-direction.
# (Also adjust the mass, i.e: gaussian width, accordingly.)
v_max = x_max + pi/2; v_min = -v_max;
m = (a*v_max/(2*pi))^2

Nv_knots = 256
Nv_coll = Nv_knots
splineorder_v = 4
r = 10

time_final = 2*pi/a
dt_approx = 0.005
Nt = Int64(ceil(time_final/dt_approx))
dt = time_final/Nt
Nt = 2000
t = Nt*dt

# Initial value f(x,v) = funcx(x)*funcv(v)
funcx(x_in::Float64) = Initialize.compute_fx(x_in,alpha,a)
#funcx(x_in::Float64) = 1
funcv(v_in::Float64) = Initialize.compute_fv1(v_in,m)
#funcv(v_in::Float64) = 1
# One of the boundaries must be specified so that a linear advection problem
# is well-posed, so we use homogeneous Dirichlet BCs for the linear advection tests
# (Note: as of this time, the BSplineKit library only supports same BCs on both boundaries.)
boundconds = Derivative(0)
        
xdomain = Initialize.init_domain_period(x_min,x_max,Nx)
(FourierCoefsGradient_x,FourierCoefsHessian_x,FourierCoefsPoisson_x) = Fourier.init_fouriercoefs(xdomain)
x = xdomain.x
Nx = xdomain.N
dx = xdomain.dx
Lx = xdomain.L
        
BSplines_v = Initialize.init_bsplines(v_min,v_max,Nv_knots,splineorder_v,boundconds)
vdomain = Initialize.init_domain_nonperiod(v_min,v_max,BSplines_v)
v = vdomain.v
Nv = vdomain.N
dv = vdomain.dv
Lv = vdomain.L
dvcoll = Lv/(Nv_coll-1)
vcoll = collect(v_min:dvcoll:v_max)
        
EvaluationMatrices_v = mySplines.compute_evaluation_matrices(vcoll,BSplines_v)
GalerkinMatrices_v = mySplines.compute_galerkin_matrices(BSplines_v)
Bv = EvaluationMatrices_v.B
        
(X,Vcoefs,S) = Initialize.compute_fInit_svd(x,v,r,funcx,funcv,BSplines_v,GalerkinMatrices_v)
f = Structs.fSVD1D(S,X,Vcoefs,r,Nx,Nv,kappa,m)
f_full = X*S*(Bv*Vcoefs)'

advection_x = "zeros"
advection_v = "ones"
if advection_x == "zeros"
    sv = 0.0
elseif advection_x == "ones"
    sv = 1.0
else
    error("[Error] Invalid advection flag: advection_x = $(advection_x). \nAccepted values are 'zeros' and 'ones'.")
end
if advection_v == "zeros"
    sx = 0.0
elseif advection_v == "ones"
    sx = 1.0
else
    error("[Error] Invalid advection flag: advection_v = $(advection_v). \nAccepted values are 'zeros' and 'ones'.")
end

timeInteg = Integrators.rungekutta
        
#advections = ["zeros","ones"]
#@assert length(dts) == length(advections)
#@testset verbose = true "dt = $(dts[n]), advection = $(advections[n])" for n = eachindex(dts)
    SplinesDLRintegs_v = mySplines.compute_dynlowrank_integrals(BSplines_v;advection=advection_x)
    # Single time step with the settings from above
    update_f_step_fixedrank(f_in::Structs.fSVD1D,timeInteg_in::Function,dt_in::Float64) = TwoParticle.updatef_BUG_fixedrank(f_in,FourierCoefsGradient_x,FourierCoefsPoisson_x,GalerkinMatrices_v,SplinesDLRintegs_v,timeInteg_in,dt_in;advection_v=advection_v)
    f_fin = run_simulation(f,update_f_step_fixedrank,Nt,dt,timeInteg)
    X_fin = f_fin.X
    Vcoefs_fin = f_fin.Vcoefs
    S_fin = f_fin.S
    f_fin_full = X_fin*S_fin*(Bv*Vcoefs_fin)'
    f_fin_full_true = Initialize.compute_fInit(x.-sv*t,vcoll.-(kappa/m)*sx*t,funcx,funcv)
    error_f_fin = sqrt(trapz(vcoll,sum((f_fin_full_true.-f_fin_full).^2*dx,dims=1))[1])/sqrt(trapz(vcoll,sum(f_fin_full_true.^2*dx,dims=1))[1])
    error_f_init = sqrt(trapz(vcoll,sum((f_full.-f_fin_full).^2*dx,dims=1))[1])/sqrt(trapz(vcoll,sum(f_full.^2*dx,dims=1))[1])
    println("error_f_fin = ",error_f_fin)
    println("error_f_init = ",error_f_init)
#end