# Linear advection with constant coefficients in three dimensions of x and v: compares the numerical solution of the fixed-rank BUG integrator
# with the exact solution, which is the shifted initial value. Change advection_x and advection_v for advection in x or v only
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
using Printf
include("./../splines.jl")
include("./../structs.jl")
include("./../fourier.jl")
include("./../innerproducts.jl")
include("./../coefficients.jl")
include("./../helperfuncs.jl")
include("./../initialize.jl")
include("./../integrators.jl")
include("./../inhomodirichlet.jl")
include("./../twoparticle3D.jl")

# Nt time steps of size dt, starting from f; rhs_step performs a single step with the time integrator timeInteg
function run_simulation(f::Structs.fSVD,rhs_step::Function,Nt::Int64,dt::Float64,timeInteg::Function)

    for nt = 0:Nt-1
        println("$(nt+1)/$(Nt)")
        fnew = rhs_step(f,timeInteg,dt)
        #println("rank = $(size(f.S)[1])")
        f = fnew
    end

    return f
end

numThreads = 4
BLAS.set_num_threads(numThreads)
FFTW.set_num_threads(numThreads)

tol_CG = 1e-8
cg_maxiters = 200
apply_poisson = mySplines.apply_poisson1_tenop_nobconds
timeInteg = Integrators.rungekutta

m = 1.0; kappa = -1; a = 0.5; alpha = 0.01
x_min = 0.0; x_max = 2*pi/a
y_min = 0.0; y_max = 2*pi/a
z_min = 0.0; z_max = 2*pi/a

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
vx_min = v_min; vx_max = v_max
vy_min = v_min; vy_max = v_max
vz_min = v_min; vz_max = v_max

N = 16
Nx = N
Ny = N
Nz = N
Nv_knots = 32
Nvx_knots = 32
Nvy_knots = 32
Nvz_knots = 32
splineorder = 4
splineorder_vx = 4
splineorder_vy = 4
splineorder_vz = 4
r = 4

time_final = 2*pi/a
dt_approx = 0.1
Nt = Int64(ceil(time_final/dt_approx))
dt = time_final/Nt
Nt = 10
t = Nt*dt

advection_x = ("ones","ones","ones")
#funcx(x::Vector{Float64}) = ones(size(x))
#funcy(y::Vector{Float64}) = ones(size(y))
#funcz(z::Vector{Float64}) = ones(size(z))
#funcxx(x::Vector{Float64},y::Vector{Float64},z::Vector{Float64}) = reshape(kron(funcz(z), kron(funcy(y), funcx(x))), (length(x),length(y),length(z)))
# Initial value f(x,v) = funcxx(x)*funcv(v)
funcxx(x::Vector{Float64},y::Vector{Float64},z::Vector{Float64}) = Initialize.compute_fx(x,y,z,alpha,alpha,alpha,a,a,a)
sv = zeros(length(advection_x))
for i = eachindex(advection_x)
    if advection_x[i] == "zeros"
        sv[i] = 0.0
    elseif advection_x[i] == "ones"
        sv[i] = 1.0
    else
        error("[Error] Invalid advection flag: advection_x[$(i)] = $(advection_x[i]). \nAccepted values are 'zeros' and 'ones'.")
    end
end

advection_v = ("ones","ones","ones")
#funcvx(vx::Vector{Float64}) = Initialize.compute_fv1.(vx,m)
#funcvy(vy::Vector{Float64}) = Initialize.compute_fv1.(vy,m)
#funcvz(vz::Vector{Float64}) = Initialize.compute_fv1.(vz,m)
#funcv(vx::Vector{Float64},vy::Vector{Float64},vz::Vector{Float64}) = reshape(kron(funcvz(vz), kron(funcvy(vy), funcvx(vx))), (length(vx),length(vy),length(vz)))
funcv(vx::Vector{Float64},vy::Vector{Float64},vz::Vector{Float64}) = Initialize.compute_fv1(vx,vy,vz,m)
sx = zeros(length(advection_v))
for i = eachindex(advection_v)
    if advection_v[i] == "zeros"
        sx[i] = 0.0
    elseif advection_v[i] == "ones"
        sx[i] = 1.0
    else
        error("[Error] Invalid advection flag: advection_v[$(i)] = $(advection_v[i]). \nAccepted values are 'zeros' and 'ones'.")
    end
end
# One of the boundaries must be specified so that a linear advection problem
# is well-posed, so we use homogeneous Dirichlet BCs for the linear advection tests
# (Note: as of this time, the BSplineKit library only supports same BCs on both boundaries.)
boundcondsvx = Derivative(0)
boundcondsvy = Derivative(0)
boundcondsvz = Derivative(0)
        
xdomain = Initialize.init_domain_period(x_min,x_max,Nx,y_min,y_max,Ny,z_min,z_max,Nz)
(FourierCoefsGradient_x,FourierCoefsHessian_x,FourierCoefsPoisson_x) = Fourier.init_fouriercoefs(xdomain)

BSplines_v = Initialize.init_bsplines(vx_min,vx_max,Nvx_knots,splineorder_vx,
                                      vy_min,vy_max,Nvy_knots,splineorder_vy,
                                      vz_min,vz_max,Nvz_knots,splineorder_vz,
                                      boundcondsvx,boundcondsvy,boundcondsvz)
bsplinesvx = BSplines_v.bsplines_comp1; bsplinesvy = BSplines_v.bsplines_comp2; bsplinesvz = BSplines_v.bsplines_comp3
vdomain = Initialize.init_domain_nonperiod(v_min,v_max,v_min,v_max,v_min,v_max,BSplines_v)

# Gaussian quadrature parameters
Nvx_quad = cld(2*splineorder_vx-1,2); Nvy_quad = cld(2*splineorder_vy-1,2); Nvz_quad = cld(2*splineorder_vz-1,2)
(vx_quad,vx_weights) = gausslegendre(Nvx_quad); (vy_quad,vy_weights) = gausslegendre(Nvy_quad); (vz_quad,vz_weights) = gausslegendre(Nvz_quad)
bsplines3 = (bsplinesvx,bsplinesvy,bsplinesvz)
quadpoints3 = (vx_quad,vy_quad,vz_quad)
quadweights3 = (vx_weights,vy_weights,vz_weights)

x = xdomain.comp1; y = xdomain.comp2; z = xdomain.comp3
Nx = xdomain.Ncomp1; Ny = xdomain.Ncomp2; Nz = xdomain.Ncomp3
NxDom = xdomain.NDom
Lx = xdomain.Lcomp1; Ly = xdomain.Lcomp2; Lz = xdomain.Lcomp3
dx = xdomain.dcomp1; dy = xdomain.dcomp2; dz = xdomain.dcomp3
dxDom = xdomain.dDom
vx = vdomain.comp1; vy = vdomain.comp2; vz = vdomain.comp3
Nvx = vdomain.Ncomp1; Nvy = vdomain.Ncomp2; Nvz = vdomain.Ncomp3
NvDom = vdomain.NDom
dvx = vdomain.dcomp1; dvy = vdomain.dcomp2; dvz = vdomain.dcomp3

Nvx_eval = Nvx; Nvy_eval = Nvy; Nvz_eval = Nvz
dvx_eval = (v_max-v_min)/(Nvx_eval-1); dvy_eval = (v_max-v_min)/(Nvy_eval-1); dvz_eval = (v_max-v_min)/(Nvz_eval-1)
vx_eval = collect(v_min:dvx_eval:v_max); vy_eval = collect(v_min:dvy_eval:v_max); vz_eval = collect(v_min:dvz_eval:v_max)
vs_eval = (vx_eval,vy_eval,vz_eval)

# The collision term is switched off below (knudsInv = 0), so the boundary tensors are set to zero
BoundaryTensorsPhi = InhomoDirichlet.BoundaryTensors3D_Rosbluth_Symm(zeros(Nvx,Nvy,Nvx,Nvy,Nvz),zeros(Nvx,Nvy,Nvx,Nvy,Nvz))
BoundaryTensorsPsi = InhomoDirichlet.BoundaryTensors3D_Rosbluth_Symm(zeros(Nvx,Nvy,Nvx,Nvy,Nvz),zeros(Nvx,Nvy,Nvx,Nvy,Nvz))
        
EvaluationMatrices_v = mySplines.compute_evaluation_matrices(vx_eval,vy_eval,vz_eval,BSplines_v)
GalerkinMatrices_v = mySplines.compute_galerkin_matrices(BSplines_v)
GalerkinTensors_v = mySplines.compute_galerkin_tensors(BSplines_v)
ConjGradParams_XVupdate = mySplines.initialize_cg_parameters((Nvx-2,Nvy-2,Nvz-2),r,apply_poisson,apply_poisson,tol_CG,cg_maxiters)
ConjGradParams_Supdate = mySplines.initialize_cg_parameters((Nvx-2,Nvy-2,Nvz-2),r,apply_poisson,apply_poisson,tol_CG,cg_maxiters)
Bvx = EvaluationMatrices_v.Bcomp1; Bvy = EvaluationMatrices_v.Bcomp2; Bvz = EvaluationMatrices_v.Bcomp3
        
(X,Vcoefs,phicoefs,psicoefs,S) = Initialize.compute_fInit_svd(xdomain,vdomain,r,funcxx,funcv,bsplines3,quadpoints3,quadweights3,GalerkinMatrices_v)
f_init_svd = Structs.fSVD3D(S,X,Vcoefs,phicoefs,psicoefs,r,Nx,Ny,Nz,NxDom,Nvx,Nvy,Nvz,NvDom,kappa,m)

#advections = ["zeros","ones"]
#@assert length(dts) == length(advections)
#@testset verbose = true "dt = $(dts[n]), advection = $(advections[n])" for n = eachindex(dts)
    SplinesDLRintegs_v = mySplines.compute_dynlowrank_integrals(BSplines_v;advection=advection_x)
    knudsInv = 0.0
    # Single time step with the settings from above, without changing f_in
    function update_f_step_fixedrank(f_in::Structs.fSVD3D,timeInteg_in::Function,dt_in::Float64)
        f_out = deepcopy(f_in)
        TwoParticle.updatef_BUG_fixedrank!(f_out,f_in,FourierCoefsGradient_x,FourierCoefsPoisson_x,GalerkinMatrices_v,BoundaryTensorsPhi,BoundaryTensorsPsi,GalerkinTensors_v,SplinesDLRintegs_v,ConjGradParams_XVupdate,ConjGradParams_Supdate,timeInteg_in,dt_in,knudsInv;advection_v=advection_v)
        return f_out
    end

    fxx_init = dropdims(Coefficients.compute_rho_tenop(f_init_svd,SplinesDLRintegs_v))
    fx_init = dropdims(sum(fxx_init,dims=(2,3))*dy*dz)/(Ly*Lz)
    fy_init = dropdims(sum(fxx_init,dims=(1,3))*dx*dz)/(Lx*Lz)
    fz_init = dropdims(sum(fxx_init,dims=(1,2))*dx*dy)/(Lx*Ly)
    fxx_fin_true = funcxx(x.-sv[1]*t,y.-sv[2]*t,z.-sv[3]*t)
    fx_fin_true = dropdims(sum(fxx_fin_true,dims=(2,3))*dy*dz)/(Ly*Lz)
    fy_fin_true = dropdims(sum(fxx_fin_true,dims=(1,3))*dx*dz)/(Lx*Lz)
    fz_fin_true = dropdims(sum(fxx_fin_true,dims=(1,2))*dx*dy)/(Lx*Ly)

    TensorOperations.@tensor V[n1,n2,n3,i2] := Vcoefs[l1,l2,l3,i2] * Bvx[n1,l1] * Bvy[n2,l2] * Bvz[n3,l3]
    TensorOperations.@tensor fv_init[n1,n2,n3] := (dropdims(sum(X,dims=(1,2,3))*(dx*dy*dz)/(Lx*Ly*Lz))[i1] * S[i1,i2]) * V[n1,n2,n3,i2]
    fvx_init = trapz((:,vy_eval,vz_eval),fv_init)
    fvy_init = trapz((vx_eval,:,vz_eval),fv_init)
    fvz_init = trapz((vx_eval,vy_eval,:),fv_init)
    fv_fin_true = funcv(vx_eval.-(kappa/m)*sx[1]*t,vy_eval.-(kappa/m)*sx[2]*t,vz_eval.-(kappa/m)*sx[3]*t)
    fvx_fin_true = trapz((:,vy_eval,vz_eval),fv_fin_true)
    fvy_fin_true = trapz((vx_eval,:,vz_eval),fv_fin_true)
    fvz_fin_true = trapz((vx_eval,vy_eval,:),fv_fin_true)

    f_fin = run_simulation(f_init_svd,update_f_step_fixedrank,Nt,dt,timeInteg)
    X_fin = f_fin.X
    Vcoefs_fin = f_fin.Vcoefs
    S_fin = f_fin.S

    fxx_fin = dropdims(Coefficients.compute_rho_tenop(f_fin,SplinesDLRintegs_v))
    fx_fin = dropdims(sum(fxx_fin,dims=(2,3))*dy*dz)/(Ly*Lz)
    fy_fin = dropdims(sum(fxx_fin,dims=(1,3))*dx*dz)/(Lx*Lz)
    fz_fin = dropdims(sum(fxx_fin,dims=(1,2))*dx*dy)/(Lx*Ly)

    error_fxx_init = sqrt(sum((fxx_init.-fxx_fin).^2*dx*dy*dz))/sqrt(sum(fxx_init.^2*dx*dy*dz))
    error_fx_init = sqrt(sum((fx_init.-fx_fin).^2*dx))/sqrt(sum(fx_init.^2*dx))
    error_fy_init = sqrt(sum((fy_init.-fy_fin).^2*dy))/sqrt(sum(fy_init.^2*dy))
    error_fz_init = sqrt(sum((fz_init.-fz_fin).^2*dz))/sqrt(sum(fz_init.^2*dz))
    println("error_fxx_init = ",error_fxx_init)
    println("error_fx_init = ",error_fx_init)
    println("error_fy_init = ",error_fy_init)
    println("error_fz_init = ",error_fz_init)
    error_fxx_fin = sqrt(sum((fxx_fin_true.-fxx_fin).^2*dx*dy*dz))/sqrt(sum(fxx_fin_true.^2*dx*dy*dz))
    error_fx_fin = sqrt(sum((fx_fin_true.-fx_fin).^2*dx))/sqrt(sum(fx_fin_true.^2*dx))
    error_fy_fin = sqrt(sum((fy_fin_true.-fy_fin).^2*dy))/sqrt(sum(fy_fin_true.^2*dy))
    error_fz_fin = sqrt(sum((fz_fin_true.-fz_fin).^2*dz))/sqrt(sum(fz_fin_true.^2*dz))
    println("error_fxx_fin = ",error_fxx_fin)
    println("error_fx_fin = ",error_fx_fin)
    println("error_fy_fin = ",error_fy_fin)
    println("error_fz_fin = ",error_fz_fin)

    TensorOperations.@tensor V_fin[n1,n2,n3,i2] := Vcoefs_fin[l1,l2,l3,i2] * Bvx[n1,l1] * Bvy[n2,l2] * Bvz[n3,l3]
    TensorOperations.@tensor fv_fin[n1,n2,n3] := (dropdims(sum(X_fin,dims=(1,2,3))*(dx*dy*dz)/(Lx*Ly*Lz))[i1] * S_fin[i1,i2]) * V_fin[n1,n2,n3,i2]
    fvx_fin = trapz((:,vy_eval,vz_eval),fv_fin)
    fvy_fin = trapz((vx_eval,:,vz_eval),fv_fin)
    fvz_fin = trapz((vx_eval,vy_eval,:),fv_fin)

    error_fv_init = sqrt(trapz((vx_eval,vy_eval,vz_eval),(fv_init.-fv_fin).^2))/sqrt(trapz((vx_eval,vy_eval,vz_eval),fv_init.^2))
    error_fvx_init = sqrt(trapz(vx_eval,(fvx_init.-fvx_fin).^2))/sqrt(trapz(vx_eval,fvx_init.^2))
    error_fvy_init = sqrt(trapz(vy_eval,(fvy_init.-fvy_fin).^2))/sqrt(trapz(vy_eval,fvy_init.^2))
    error_fvz_init = sqrt(trapz(vz_eval,(fvz_init.-fvz_fin).^2))/sqrt(trapz(vz_eval,fvz_init.^2))
    println("error_fv_init = ",error_fv_init)
    println("error_fvx_init = ",error_fvx_init)
    println("error_fvy_init = ",error_fvy_init)
    println("error_fvz_init = ",error_fvz_init)
    error_fv_fin = sqrt(trapz((vx_eval,vy_eval,vz_eval),(fv_fin_true.-fv_fin).^2))/sqrt(trapz((vx_eval,vy_eval,vz_eval),fv_fin_true.^2))
    error_fvx_fin = sqrt(trapz(vx_eval,(fvx_fin_true.-fvx_fin).^2))/sqrt(trapz(vx_eval,fvx_fin_true.^2))
    error_fvy_fin = sqrt(trapz(vy_eval,(fvy_fin_true.-fvy_fin).^2))/sqrt(trapz(vy_eval,fvy_fin_true.^2))
    error_fvz_fin = sqrt(trapz(vz_eval,(fvz_fin_true.-fvz_fin).^2))/sqrt(trapz(vz_eval,fvz_fin_true.^2))
    println("error_fv_fin = ",error_fv_fin)
    println("error_fvx_fin = ",error_fvx_fin)
    println("error_fvy_fin = ",error_fvy_fin)
    println("error_fvz_fin = ",error_fvz_fin)
#end

pygui(true)
(fig1,ax1) = subplots(1,3)
#lowlim = -0.05; upplim = 0.05
textsize = 20
legendsize = 15
fig1.suptitle("3D3D advection, \$(x,y,z)\$-projection",size=textsize)
legendtext = ["\$f_x (x,t=0)\$"; @sprintf "\$f_x (x,t=%0.4f)\$" t; @sprintf "\$f_{x;\\mathrm{true}} (x,t=%0.4f)\$" t]
ax1[1].plot(x,[fx_init fx_fin fx_fin_true])
ax1[1].legend(legendtext,fontsize=legendsize)
ax1[1].set_xlabel("\$x\$",size=textsize)
ax1[1].set_ylabel("\$f_x\$",size=textsize)
#ax1[1].set_ylim([lowlim,upplim])
ax1[1].set_title("\$x\$-projection",size=textsize)
legendtext = ["\$f_y (y,t=0)\$"; @sprintf "\$f_y (y,t=%0.4f)\$" t; @sprintf "\$f_{y;\\mathrm{true}} (y,t=%0.4f)\$" t]
ax1[2].plot(y,[fy_init fy_fin fy_fin_true])
ax1[2].legend(legendtext,fontsize=legendsize)
ax1[2].set_xlabel("\$y\$",size=textsize)
ax1[2].set_ylabel("\$f_y\$",size=textsize)
#ax1[2].set_ylim([lowlim,upplim])
ax1[2].set_title("\$y\$-projection",size=textsize)
legendtext = ["\$f_z (z,t=0)\$"; @sprintf "\$f_z (z,t=%0.4f)\$" t; @sprintf "\$f_{z;\\mathrm{true}} (z,t=%0.4f)\$" t]
ax1[3].plot(z,[fz_init fz_fin fz_fin_true])
ax1[3].legend(legendtext,fontsize=legendsize)
ax1[3].set_xlabel("\$z\$",size=textsize)
ax1[3].set_ylabel("\$f_z\$",size=textsize)
#ax1[3].set_zlim([lowlim,upplim])
ax1[3].set_title("\$z\$-projection",size=textsize)

(fig2,ax2) = subplots(1,3)
#lowlim = -0.05; upplim = 0.05
textsize = 20
legendsize = 15
fig2.suptitle("3D3D advection, \$(v_x,v_y,v_z)\$-projection",size=textsize)
legendtext = ["\$f_{v_x} (v_x,t=0)\$"; @sprintf "\$f_{v_x} (v_x,t=%0.4f) = \$" t; @sprintf "\$f_{v_x;\\mathrm{true}} (v_x,t=%0.4f)\$" t]
ax2[1].plot(vx,[fvx_init fvx_fin fvx_fin_true])
ax2[1].legend(legendtext,fontsize=legendsize)
ax2[1].set_xlabel("\$v_x\$",size=textsize)
ax2[1].set_ylabel("\$f_{v_x}\$",size=textsize)
#ax2[1].set_vylim([lowlim,upplim])
ax2[1].set_title("\$v_x\$-projection",size=textsize)
legendtext = ["\$f_{v_y} (v_y,t=0)\$"; @sprintf "\$f_{v_y} (v_y,t=%0.4f) = \$" t; @sprintf "\$f_{v_y;\\mathrm{true}} (v_y,t=%0.4f)\$" t]
ax2[2].plot(vy,[fvy_init fvy_fin fvy_fin_true])
ax2[2].legend(legendtext,fontsize=legendsize)
ax2[2].set_xlabel("\$v_y\$",size=textsize)
ax2[2].set_ylabel("\$f_{v_y}\$",size=textsize)
#ax2[2].set_vylim([lowlim,upplim])
ax2[2].set_title("\$v_y\$-projection",size=textsize)
legendtext = ["\$f_{v_z} (v_z,t=0)\$"; @sprintf "\$f_{v_z} (v_z,t=%0.4f) = \$" t; @sprintf "\$f_{v_z;\\mathrm{true}} (v_z,t=%0.4f)\$" t]
ax2[3].plot(vz,[fvz_init fvz_fin fvz_fin_true])
ax2[3].legend(legendtext,fontsize=legendsize)
ax2[3].set_xlabel("\$v_z\$",size=textsize)
ax2[3].set_ylabel("\$f_{vz}\$",size=textsize)
#ax2[3].set_vzlim([lowlim,upplim])
ax2[3].set_title("\$v_z\$-projection",size=textsize)