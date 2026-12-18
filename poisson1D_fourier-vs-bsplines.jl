# Compares Fourier and B-spline solutions of the 1D Poisson equation Δφ = ρ for a sinusoidal ρ in x and a Gaussian ρ in v. The results are plotted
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
include("./inhomodirichlet.jl")
include("./twoparticle3D.jl")

# Right-hand side ρ(x) = -α sin(a x)
function funcx(x::Float64,alpha::Float64,a::Float64)
    #fx = -alpha*cos(a*x)
    fx = -alpha*sin(a*x)
    return fx
end

# Exact solution φ(x) = α/a² sin(a x) of φ'' = ρ for ρ = funcx
function phi1D_true(x::Float64,alpha::Float64,a::Float64)
    #phi = alpha/(a^2)*cos(a*x)
    phi = alpha/(a^2)*sin(a*x)
    return phi
end

# Electric field E = -φ' for phi1D_true
function E1D_true(x::Float64,alpha::Float64,a::Float64)
    #E = alpha/a*sin(a*x)
    E = -alpha/a*cos(a*x)
    return E
end

# Gaussian (γ/π)^(1/2) exp(-γ v²)
function funcv(v::Float64,gamm::Float64)
    fv = sqrt(gamm/pi)*exp(-gamm*v^2)
    return fv
end

gamm = 4.0; alpha = 0.01
a = 0.5
x_min = 0.0; x_max = 2*pi/a
v_min = -6.0; v_max = 6.0

Nx_per = 256
Nx_knots = Nx_per
Nx_eval_nonper = Nx_knots
splineorder_x = 5

Nv_per = 256
Nv_knots = Nv_per
Nv_eval_nonper = Nv_knots
splineorder_v = 5

xdomain_per = Initialize.init_domain_period(x_min,x_max,Nx_per)
(FourierCoefsGrad_x,FourierCoefsHess_x,FourierCoefsPoisson_x) = Fourier.init_fouriercoefs(xdomain_per)
x_per = reshape(xdomain_per.x,(Nx_per,1))
dx_per = xdomain_per.dx
Lx_per = xdomain_per.L

boundconds = Derivative(0)
#boundconds = Nothing()
BSplines_x = Initialize.init_bsplines(x_min,x_max,Nx_knots,splineorder_x,boundconds)
xdomain_nonper = Initialize.init_domain_nonperiod(x_min,x_max,BSplines_x)
x_nonper = xdomain_nonper.v
Nx_nonper = xdomain_nonper.N
dx_nonper = xdomain_nonper.dv
Lx_nonper = xdomain_nonper.L
dx_eval_nonper = Lx_nonper/(Nx_eval_nonper-1)
x_eval_nonper = collect(x_min:dx_eval_nonper:x_max)
EvaluationMatrices_x = mySplines.compute_evaluation_matrices(x_eval_nonper,BSplines_x)
GalerkinMatrices_x = mySplines.compute_galerkin_matrices(BSplines_x)

vdomain_per = Initialize.init_domain_period(v_min,v_max,Nv_per)
(FourierCoefsGrad_v,FourierCoefsHess_v,FourierCoefsPoisson_v) = Fourier.init_fouriercoefs(vdomain_per)
v_per = reshape(vdomain_per.x,(Nv_per,1))
dv_per = vdomain_per.dx
Lv_per = vdomain_per.L

boundconds = Derivative(0)
#boundconds = Nothing()
BSplines_v = Initialize.init_bsplines(v_min,v_max,Nv_knots,splineorder_v,boundconds)
vdomain_nonper = Initialize.init_domain_nonperiod(v_min,v_max,BSplines_v)
v_nonper = vdomain_nonper.v
Nv_nonper = vdomain_nonper.N
dv_nonper = vdomain_nonper.dv
Lv_nonper = vdomain_nonper.L
dv_eval_nonper = Lv_nonper/(Nv_eval_nonper-1)
v_eval_nonper = collect(v_min:dv_eval_nonper:v_max)
EvaluationMatrices_v = mySplines.compute_evaluation_matrices(v_eval_nonper,BSplines_v)
GalerkinMatrices_v = mySplines.compute_galerkin_matrices(BSplines_v)

rhox_per = funcx.(x_per,alpha,a)
phix_per_true = phi1D_true.(x_per,alpha,a)
Ex_per_true = E1D_true.(x_per,alpha,a)
phix_per = -Fourier.solve_poisson_phi(rhox_per,FourierCoefsPoisson_x)
dphix_per = Fourier.compute_grad(phix_per,FourierCoefsGrad_x)
d2phix_per = Fourier.compute_hess(phix_per,FourierCoefsHess_x)
Ex_per = Fourier.solve_poisson(rhox_per,FourierCoefsPoisson_x)
#error_phix_per = norm(phix_per_true.-phix_per)*sqrt(dx_per)/norm(phix_per_true)
#error_Ex_per = norm(Ex_per_true.-Ex_per)*sqrt(dx_per)/norm(Ex_per_true)

rhox_nonper_coefs = galerkin_projection(x_in->funcx(x_in,alpha,a),BSplines_x.bsplines)
Sx = GalerkinMatrices_x.S
phix_nonper_coefs = -Sx\rhox_nonper_coefs
Bx_eval = EvaluationMatrices_x.B
Bx_deriv1_eval = EvaluationMatrices_x.B_deriv1
Bx_deriv2_eval = EvaluationMatrices_x.B_deriv2
phix_eval_nonper = Bx_eval*phix_nonper_coefs
dphix_eval_nonper = Bx_deriv1_eval*phix_nonper_coefs
d2phix_eval_nonper = Bx_deriv2_eval*phix_nonper_coefs
rhox_eval_nonper = funcx.(x_eval_nonper,alpha,a)
error_phix_nonper = sqrt.(trapz(x_eval_nonper,(rhox_eval_nonper.-(d2phix_eval_nonper))'.^2)[1])/sqrt.(trapz(x_eval_nonper,rhox_eval_nonper'.^2)[1])

pygui(true)
(fig1,ax1) = subplots(1,2)
lowlim = -0.05; upplim = 0.05
textsize = 20
legendtext = ["\$f = \\rho\$","\$f = \\varphi\$","\$f = \\nabla \\varphi\$","\$f = \\Delta \\varphi\$"]
fig1.suptitle("1D Poisson system \$\\Delta \\varphi = \\rho \$ with sin right-hand side",size=textsize)
ax1[1].plot(x_per,[rhox_per phix_per dphix_per d2phix_per])
ax1[1].legend(legendtext,fontsize=textsize)
ax1[1].set_xlabel("\$x\$",size=textsize)
ax1[1].set_ylabel("\$f(x)\$",size=textsize)
ax1[1].set_ylim([lowlim,upplim])
ax1[1].set_title("Fourier basis",size=textsize)
ax1[2].plot(x_eval_nonper,[rhox_eval_nonper phix_eval_nonper dphix_eval_nonper d2phix_eval_nonper])
ax1[2].legend(legendtext,fontsize=textsize)
ax1[2].set_xlabel("\$x\$",size=textsize)
ax1[2].set_ylabel("\$f(x)\$",size=textsize)
ax1[2].set_ylim([lowlim,upplim])
ax1[2].set_title("B-splines basis",size=textsize)

rhov_per = funcv.(v_per,gamm)
shift = (sum(rhov_per)*dv_per)/Lv_per
rhov_per_shift = rhov_per .- shift
Ev_per = -Fourier.solve_poisson(rhov_per,FourierCoefsPoisson_v)
phiv_per = -Fourier.solve_poisson_phi(rhov_per,FourierCoefsPoisson_v)
dphiv_per = Fourier.compute_grad(phiv_per,FourierCoefsGrad_v)
d2phiv_per = Fourier.compute_hess(phiv_per,FourierCoefsHess_v)
d2phiv_per_shift = d2phiv_per .+ shift

rhov_nonper_coefs = galerkin_projection(v_in->funcv(v_in,gamm),BSplines_v.bsplines)
Sv = GalerkinMatrices_v.S
phiv_nonper_coefs = -Sv\rhov_nonper_coefs
Bv_eval = EvaluationMatrices_v.B
Bv_deriv1_eval = EvaluationMatrices_v.B_deriv1
Bv_deriv2_eval = EvaluationMatrices_v.B_deriv2
phiv_eval_nonper = Bv_eval*phiv_nonper_coefs
dphiv_eval_nonper = Bv_deriv1_eval*phiv_nonper_coefs
d2phiv_eval_nonper = Bv_deriv2_eval*phiv_nonper_coefs
rhov_eval_nonper = funcv.(v_eval_nonper,gamm)
error_phiv_nonper = sqrt.(trapz(v_eval_nonper,(rhov_eval_nonper.-(d2phiv_eval_nonper))'.^2)[1])/sqrt.(trapz(v_eval_nonper,rhov_eval_nonper'.^2)[1])

pygui(true)
(fig2,ax2) = subplots(1,2)
lowlim = -1.0; upplim = v_max/2
fig2.suptitle("1D Poisson system \$\\Delta \\varphi = \\rho \$ with gaussian right-hand side",size=textsize)
ax2[1].plot(v_per,[rhov_per phiv_per dphiv_per d2phiv_per_shift])
ax2[1].legend(legendtext,fontsize=textsize)
ax2[1].set_xlabel("\$v\$",size=textsize)
ax2[1].set_ylabel("\$f(v)\$",size=textsize)
ax2[1].set_ylim([lowlim,upplim])
ax2[1].set_title("Fourier basis",size=textsize)
ax2[2].plot(v_eval_nonper,[rhov_eval_nonper phiv_eval_nonper.+v_max/2 dphiv_eval_nonper d2phiv_eval_nonper])
ax2[2].legend(legendtext,fontsize=textsize)
ax2[2].set_xlabel("\$v\$",size=textsize)
ax2[2].set_ylabel("\$f(v)\$",size=textsize)
ax2[2].set_ylim([lowlim,upplim])
ax2[2].set_title("B-splines basis",size=textsize)