# Compares B-spline and Fourier solutions of the 3D Poisson equations: a sinusoidal right-hand side (part A) and the
# Rosenbluth potentials of a Gaussian (part B), with errors against the exact solutions.
#
# Usage: julia poisson3D_fourier-vs-bsplines.jl <N_v>
#   N_v: number of B-splines and of Fourier points per direction in part B (even). Needs the full 5D boundary
#        tensors for this N_v, computed by boundarytensors3D_full.jl
# Environment variables (defaults in brackets):
#   BOUNDARYTENSOR_DIR  directory of the boundary tensors [saveddata/boundarytensors_full]
#   N_EVAL              evaluation grid intervals per direction [192]; errors are taken on N_EVAL+1 points per direction
#   PLOTS               1/0: make the figures rosenbluth_convergence/figs/*_N<N_v>.{png,pdf,svg} [0]
#   RESULTS_CSV         append the relative L2 errors to this CSV file [none]
#   CG_TOL              tolerance of the conjugate gradient solver [1e-10]
length(ARGS) >= 1 || error("Usage: julia poisson3D_fourier-vs-bsplines.jl <N_v>")
const PLOTS = get(ENV,"PLOTS","0") == "1"
if PLOTS
    get!(ENV,"MPLBACKEND","Agg") # the figures are only written to files
    using PyPlot
end
using FFTW
using LinearAlgebra
using TensorToolbox
using TensorOperations
using Polynomials
using SpecialPolynomials
using SpecialFunctions
using SparseArrays
using BSplineKit
using Trapz
using JLD
using Printf
include("./splines.jl")
include("./structs.jl")
include("./fourier.jl")
include("./innerproducts.jl")
include("./coefficients.jl")
include("./helperfuncs.jl")
include("./initialize.jl")
include("./inhomodirichlet.jl")
include("./integrators.jl")
include("./twoparticle3D.jl")

# Relative L²-error of the values A with respect to Aref on the tensor grid xs (trapezoidal rule)
function relL2_3D(A::AbstractArray{Float64,3},Aref::AbstractArray{Float64,3},xs::NTuple{3,Vector{Float64}})
    return sqrt(trapz(xs,(A.-Aref).^2)[1])/sqrt(trapz(xs,Aref.^2)[1])
end

apply_poisson = mySplines.apply_poisson1_tenop_nobconds # Poisson operator on the interior B-splines

########################################################################################
### Part A: Poisson equation -Δφ = ρ with sinusoidal ρ (homogeneous Dirichlet / periodic)
########################################################################################

# Factor sin(a x) of the right-hand side ρ
function funcx(x::Float64,a::Float64)
    fx = sin(a*x)
    return fx
end

# Right-hand side ρ = sin(a x) sin(a y) sin(a z) on the tensor grid of the given points
function funcx(x::Vector{Float64},y::Vector{Float64},z::Vector{Float64},a::Float64)
    Nx = length(x); Ny = length(y); Nz = length(z)
    x = reshape(x,(Nx,1,1))
    y = reshape(y,(1,Ny,1))
    z = reshape(z,(1,1,Nz))
    f = sin.(a*x).*sin.(a*y).*sin.(a*z)
    return f
end

# Exact solution φ = ρ/(3a²) of -Δφ = ρ
function phi_true(x::Vector{Float64},y::Vector{Float64},z::Vector{Float64},a::Float64)
    Nx = length(x); Ny = length(y); Nz = length(z)
    x = reshape(x,(Nx,1,1))
    y = reshape(y,(1,Ny,1))
    z = reshape(z,(1,1,Nz))
    phi = (sin.(a*x).*sin.(a*y).*sin.(a*z))/(3*a^2)
    return phi
end

a = 0.5 # wave number
x_min = 0.0; x_max = 2*pi/a

Nx_per = 64
Nx_knots = 32
splineorder_x = 4
tol_CG_x = 1e-10
cg_maxiters_x = 2000

xdomain_per = Initialize.init_domain_period(x_min,x_max,Nx_per,x_min,x_max,Nx_per,x_min,x_max,Nx_per)
FourierCoefsPoisson_x = Fourier.init_poisson(xdomain_per)
x_per = xdomain_per.comp1

rho_per = reshape(funcx(x_per,x_per,x_per,a),(Nx_per,Nx_per,Nx_per,1))
phi_per_true = phi_true(x_per,x_per,x_per,a)
phi_per = Fourier.solve_poisson_phi(rho_per,FourierCoefsPoisson_x)[:,:,:,1] # solves -Δφ = ρ
error_phi_per = norm(phi_per_true.-phi_per)/norm(phi_per_true)

# B-splines without recombination; φ = 0 on the boundary, so the boundary coefficients are zero
boundconds = Nothing()
BSplines_x = Initialize.init_bsplines(x_min,x_max,Nx_knots,splineorder_x,x_min,x_max,Nx_knots,splineorder_x,
                                      x_min,x_max,Nx_knots,splineorder_x,boundconds,boundconds,boundconds)
Nx_nonper = BSplines_x.Nbsplines_comp1
GalerkinMatrices_x = mySplines.compute_galerkin_matrices(BSplines_x)
x_eval_nonper = x_per # evaluate on the Fourier grid
EvaluationMatrices_x = mySplines.compute_evaluation_matrices(x_eval_nonper,x_eval_nonper,x_eval_nonper,BSplines_x)
Bx_eval = EvaluationMatrices_x.Bcomp1

# Weak form of -Δφ = ρ tested with the interior B-splines: rhs = ∫ρ B_i (separable ρ)
rho1D_proj = galerkin_projection(x_in->funcx(x_in,a),BSplines_x.bsplines_comp1)
rho_proj = reshape(kron(rho1D_proj,kron(rho1D_proj,rho1D_proj)),(Nx_nonper,Nx_nonper,Nx_nonper,1))
xinds = 2:Nx_nonper-1
phi_nonper_coefs = zeros(Nx_nonper,Nx_nonper,Nx_nonper,1)
InhomoDirichlet.solve_inhomogenous_poisson!(phi_nonper_coefs,rho_proj[xinds,xinds,xinds,:],GalerkinMatrices_x,
                                            zeros(Nx_nonper-2,Nx_nonper-2,Nx_nonper-2,1),apply_poisson,tol_CG_x,cg_maxiters_x)
phi_eval_nonper = mySplines.spttm(phi_nonper_coefs,Bx_eval,Bx_eval,Bx_eval)[:,:,:,1]
xs_eval = (x_eval_nonper,x_eval_nonper,x_eval_nonper)
error_phi_nonper = relL2_3D(phi_eval_nonper,phi_per_true,xs_eval)
error_phi_per_nonper = relL2_3D(phi_eval_nonper,phi_per,xs_eval)
println("Part A (sinusoidal ρ), relative L2 errors:")
println("  Fourier   vs exact: $(error_phi_per)")
println("  B-splines vs exact: $(error_phi_nonper)")

########################################################################################
### Part B: Rosenbluth potentials Δφ = f, Δψ = φ of a 3D Gaussian f
########################################################################################

gamm = 1.0
v_max = 6.0; v_min = -v_max

# Must match the parameters used in boundarytensors3D_full.jl
splineorder_v = 4
Nv_bsplines = parse(Int,ARGS[1]) # B-splines per direction
Nv_knots = Nv_bsplines - splineorder_v + 2
loadpath_full = get(ENV,"BOUNDARYTENSOR_DIR",joinpath(@__DIR__,"saveddata","boundarytensors_full"))

tol_CG = parse(Float64,get(ENV,"CG_TOL","1e-10"))
cg_maxiters = 4000

Nv_per = Nv_bsplines # Fourier grid points per direction
Nalias = 2  # padded Fourier domain has (Nalias+1)*Nv_per points per direction
Nv_evalgrid = parse(Int,get(ENV,"N_EVAL","192")) # evaluation grid: Nv_evalgrid+1 points incl. v_max
@assert iseven(Nv_per) && iseven(Nv_evalgrid) && Nv_evalgrid >= Nv_per
println("Part B: $(Nv_bsplines) B-splines (order $(splineorder_v), full boundary tensors), $(Nv_per) Fourier points, evaluation grid $(Nv_evalgrid+1) points per direction")

# Trigonometric interpolation of a periodic field U (N1 x N2 x N3, N_d even) from its grid of N_d points to a
# grid of M_d >= N_d points on the same period, keeping the indices keep_d (taken periodically, so that
# index M_d+1 is the value at the right end of the period). The Nyquist mode is split evenly
function trig_interp(U::AbstractArray{Float64,3},Ms::NTuple{3,Int},keeps::NTuple{3,AbstractVector{Int}})
    V = Array{Float64,3}(U)
    for d = 1:3
        N = size(V,d); M = Ms[d]
        @assert iseven(N) && M >= N
        Vhat = fft(V,d)
        shp = collect(size(V)); shp[d] = M
        What = zeros(ComplexF64,shp...)
        sel(A,inds) = selectdim(A,d,inds)
        h = N÷2
        if M == N
            What .= Vhat
        else
            sel(What,1:h) .= sel(Vhat,1:h)                # k = 0..N/2-1
            sel(What,M-h+2:M) .= sel(Vhat,h+2:N)          # k = -N/2+1..-1
            sel(What,h+1:h+1) .= 0.5 .* sel(Vhat,h+1:h+1) # Nyquist mode, split onto k = ±N/2
            sel(What,M-h+1:M-h+1) .= 0.5 .* sel(Vhat,h+1:h+1)
        end
        W = real(ifft(What,d)).*(M/N)
        V = collect(sel(W,mod1.(keeps[d],M)))
    end
    return V
end

# Gaussian f(v) = (γ/π)^(3/2) exp(-γ|v|²) with mass 1: factor for one direction (fv1D) and values on a tensor grid (fgauss3D)
fv1D(v::Float64,gamm::Float64) = sqrt(gamm/pi)*exp(-gamm*v^2)

function fgauss3D(vx::Vector{Float64},vy::Vector{Float64},vz::Vector{Float64},gamm::Float64)
    return reshape(fv1D.(vx,gamm),(:,1,1)).*reshape(fv1D.(vy,gamm),(1,:,1)).*reshape(fv1D.(vz,gamm),(1,1,:))
end

# |v| on the tensor grid of the given points
function radius3D(vx::Vector{Float64},vy::Vector{Float64},vz::Vector{Float64})
    return sqrt.(reshape(vx,(:,1,1)).^2 .+ reshape(vy,(1,:,1)).^2 .+ reshape(vz,(1,1,:)).^2)
end

# Exact potentials φ(r) and ψ(r), r = |v|, of the Gaussian, with phi = -1/(4pi) int f(w)/|v-w| dw and psi = -1/(8pi) int |v-w| f(w) dw, i.e. for
# Δφ = f as in the solver. The potentials in eq:rosenbluths_convols (Δφ = 4πf) are 4π times larger
function phi_gauss_true(r::Float64,gamm::Float64)
    r == 0.0 && return -sqrt(gamm)/(2*pi^1.5)
    return -erf(sqrt(gamm)*r)/(4*pi*r)
end

# φ'(r)
function dphidr_gauss_true(r::Float64,gamm::Float64)
    r == 0.0 && return 0.0
    return erf(sqrt(gamm)*r)/(4*pi*r^2) - sqrt(gamm)*exp(-gamm*r^2)/(2*pi^1.5*r)
end

function psi_gauss_true(r::Float64,gamm::Float64)
    r == 0.0 && return -1/(4*pi*sqrt(pi*gamm))
    return -((r + 1/(2*gamm*r))*erf(sqrt(gamm)*r) + exp(-gamm*r^2)/sqrt(pi*gamm))/(8*pi)
end

# ψ'(r); ψ''(r) follows from Δψ = ψ'' + 2ψ'/r = φ
function dpsidr_gauss_true(r::Float64,gamm::Float64)
    r == 0.0 && return 0.0
    return -((1 - 1/(2*gamm*r^2))*erf(sqrt(gamm)*r) + exp(-gamm*r^2)/(sqrt(pi*gamm)*r))/(8*pi)
end

# ∂²ψ/∂vx² = ψ'' x²/r² + ψ'/r (1 - x²/r²) and ∂²ψ/∂vx∂vz = (ψ'' - ψ'/r) x z/r², with ψ''(0) = φ(0)/3
function d2psi_gauss_true(vx::Float64,vy::Float64,vz::Float64,gamm::Float64)
    r = sqrt(vx^2 + vy^2 + vz^2)
    r == 0.0 && return (phi_gauss_true(0.0,gamm)/3, 0.0)
    dpsi_r = dpsidr_gauss_true(r,gamm)/r
    d2psi = phi_gauss_true(r,gamm) - 2*dpsi_r
    return (d2psi*vx^2/r^2 + dpsi_r*(1 - vx^2/r^2), (d2psi - dpsi_r)*vx*vz/r^2)
end

### B-splines: inhomogeneous Dirichlet solver, boundary values from the full boundary tensors ###
BSplines_v = Initialize.init_bsplines(v_min,v_max,Nv_knots,splineorder_v,v_min,v_max,Nv_knots,splineorder_v,
                                      v_min,v_max,Nv_knots,splineorder_v,boundconds,boundconds,boundconds)
bsplinesv = BSplines_v.bsplines_comp1
Nv = BSplines_v.Nbsplines_comp1
GalerkinMatrices_v = mySplines.compute_galerkin_matrices(BSplines_v)

# B-spline coefficients of the (separable) Gaussian
Mv1D = GalerkinMatrices_v.Mcomp1
fcoefs1D = Mv1D\galerkin_projection(v_in->fv1D(v_in,gamm),bsplinesv)
fcoefs = reshape(kron(fcoefs1D,kron(fcoefs1D,fcoefs1D)),(Nv,Nv,Nv,1))

(BoundaryTensorsPhi,BoundaryTensorsPsi) = InhomoDirichlet.load_boundarytensors_rosbluth_full(BSplines_v,loadpath_full,splineorder_v,v_max)
@printf("Full 5D boundary tensors T_xy0 (%d^5 entries, %.3g GB each), memory-mapped from %s\n",Nv,8*Nv^5/1e9,loadpath_full)

ConjGradParams = mySplines.initialize_cg_parameters((Nv-2,Nv-2,Nv-2),1,apply_poisson,apply_poisson,tol_CG,cg_maxiters)
phicoefs = zeros(Nv,Nv,Nv,1)
psicoefs = zeros(Nv,Nv,Nv,1)
time_B = @elapsed TwoParticle.compute_rosenbluth_potentials_poiss_zeroinit!(phicoefs,psicoefs,fcoefs,BoundaryTensorsPhi,BoundaryTensorsPsi,GalerkinMatrices_v,ConjGradParams)
BoundaryTensorsPhi = nothing; BoundaryTensorsPsi = nothing

### Fourier: periodic grid on [v_min,v_max)^3 ###
vdomain_per = Initialize.init_domain_period(v_min,v_max,Nv_per,v_min,v_max,Nv_per,v_min,v_max,Nv_per)
FourierCoefsPoisson_v = Fourier.init_poisson(vdomain_per)
FourierCoefsGrad_v = Fourier.init_gradient(vdomain_per)
v_per = vdomain_per.comp1
Lv = v_max - v_min
i0 = Nv_per÷2 + 1 # index of v = 0
@assert v_per[i0] == 0.0

# Fourier.solve_poisson_phi solves -Δφ = ρ with the k = 0 mode set to zero, i.e. the Fourier
# solutions below satisfy Δφ = f - mean(f) with periodic boundary conditions and zero mean
time_F = @elapsed begin
f_per = reshape(fgauss3D(v_per,v_per,v_per,gamm),(Nv_per,Nv_per,Nv_per,1))
phi_F = -Fourier.solve_poisson_phi(f_per,FourierCoefsPoisson_v)
psi_F = -Fourier.solve_poisson_phi(phi_F,FourierCoefsPoisson_v)
dphi_F = Fourier.compute_grad(phi_F,FourierCoefsGrad_v)[1,:,:,:,:]
hesspsi_F = Fourier.compute_hess(psi_F,Fourier.init_hessian(vdomain_per))
dxxpsi_F = hesspsi_F[1,1,:,:,:,:]; dxzpsi_F = hesspsi_F[1,3,:,:,:,:]; hesspsi_F = nothing
end

# Padded Fourier domain: f is embedded in a box that is (Nalias+1) times larger in each direction
@assert iseven(Nalias)
Nv_pad = (Nalias+1)*Nv_per
vdomain_pad = Initialize.init_domain_period(v_min-(Nalias÷2)*Lv,v_max+(Nalias÷2)*Lv,Nv_pad,v_min-(Nalias÷2)*Lv,v_max+(Nalias÷2)*Lv,Nv_pad,
                                            v_min-(Nalias÷2)*Lv,v_max+(Nalias÷2)*Lv,Nv_pad)
FourierCoefsPoisson_pad = Fourier.init_poisson(vdomain_pad)
FourierCoefsGrad_pad = Fourier.init_gradient(vdomain_pad)
startInd = (Nalias÷2)*Nv_per + 1
vinds = startInd:startInd+Nv_per-1 # original box [v_min,v_max)
@assert vdomain_pad.comp1[startInd] ≈ v_min
# fields on the padded grid; they are interpolated to the evaluation grid inside the original box below
time_Fpad = @elapsed begin
f_pad = zeros(Nv_pad,Nv_pad,Nv_pad,1)
f_pad[vinds,vinds,vinds,:] .= f_per
phi_pad = -Fourier.solve_poisson_phi(f_pad,FourierCoefsPoisson_pad)
psi_pad = -Fourier.solve_poisson_phi(phi_pad,FourierCoefsPoisson_pad)
dphi_pad = Fourier.compute_grad(phi_pad,FourierCoefsGrad_pad)[1,:,:,:,:]
hesspsi_pad = Fourier.compute_hess(psi_pad,Fourier.init_hessian(vdomain_pad))
dxxpsi_pad = hesspsi_pad[1,1,:,:,:,:]; dxzpsi_pad = hesspsi_pad[1,3,:,:,:,:]
hesspsi_pad = nothing
end
f_pad = nothing; FourierCoefsPoisson_pad = nothing

### Evaluate everything on the evaluation grid v_min:Lv/Nv_evalgrid:v_max ###
v_eval = collect(range(v_min,v_max,length=Nv_evalgrid+1))
v_eval[Nv_evalgrid÷2+1] = 0.0
Nv_eval = length(v_eval)
vs_eval = (v_eval,v_eval,v_eval)
# Fourier fields: trigonometric interpolation (the identity, with the periodic value at v_max, if Nv_evalgrid = Nv_per)
# Solution on the original periodic box, interpolated to the evaluation grid
interp_per(A::AbstractArray{Float64,4}) = trig_interp(view(A,:,:,:,1),ntuple(_->Nv_evalgrid,3),ntuple(_->1:Nv_evalgrid+1,3))
Nv_evalpad = (Nalias+1)*Nv_evalgrid
evalinds_pad = (Nalias÷2)*Nv_evalgrid+1:(Nalias÷2)*Nv_evalgrid+Nv_evalgrid+1 # original box including v_max
# The same for the padded box, restricted to the original box
interp_pad(A::AbstractArray{Float64,4}) = trig_interp(view(A,:,:,:,1),ntuple(_->Nv_evalpad,3),ntuple(_->evalinds_pad,3))

phi_Fraw = interp_per(phi_F)
psi_Fraw = interp_per(psi_F)
dphi_Fraw = interp_per(dphi_F)
dxxpsi_Fraw = interp_per(dxxpsi_F)
dxzpsi_Fraw = interp_per(dxzpsi_F)
phi_Fpad = interp_pad(phi_pad)
psi_Fpad = interp_pad(psi_pad)
dphi_Fpad = interp_pad(dphi_pad)
dxxpsi_Fpad = interp_pad(dxxpsi_pad)
dxzpsi_Fpad = interp_pad(dxzpsi_pad)
phi_pad = nothing; psi_pad = nothing; dphi_pad = nothing; dxxpsi_pad = nothing; dxzpsi_pad = nothing
GC.gc()
i0 = Nv_evalgrid÷2 + 1 # index of v = 0 on the evaluation grid

EvaluationMatrices_v = mySplines.compute_evaluation_matrices(v_eval,v_eval,v_eval,BSplines_v)
Bv = EvaluationMatrices_v.Bcomp1
Bv_deriv1 = EvaluationMatrices_v.Bcomp1_deriv1
phi_B = mySplines.spttm(phicoefs,Bv,Bv,Bv)[:,:,:,1]
psi_B = mySplines.spttm(psicoefs,Bv,Bv,Bv)[:,:,:,1]
dphi_B = mySplines.spttm(phicoefs,Bv_deriv1,Bv,Bv)[:,:,:,1]
dxxpsi_B = mySplines.spttm(psicoefs,EvaluationMatrices_v.Bcomp1_deriv2,Bv,Bv)[:,:,:,1]
dxzpsi_B = mySplines.spttm(psicoefs,Bv_deriv1,Bv,EvaluationMatrices_v.Bcomp3_deriv1)[:,:,:,1]

r_eval = radius3D(v_eval,v_eval,v_eval)
vx_eval = reshape(v_eval,(:,1,1))
phi_exact = phi_gauss_true.(r_eval,gamm)
psi_exact = psi_gauss_true.(r_eval,gamm)
dphi_exact = ifelse.(r_eval .== 0.0, 0.0, vx_eval./r_eval).*dphidr_gauss_true.(r_eval,gamm)
d2psi_exact = d2psi_gauss_true.(reshape(v_eval,(:,1,1)),reshape(v_eval,(1,:,1)),reshape(v_eval,(1,1,:)),gamm)
dxxpsi_exact = first.(d2psi_exact); dxzpsi_exact = last.(d2psi_exact)

# The Fourier solutions are only determined up to a constant: shift them to match the exact value at v = 0
phi_Fshift = phi_Fraw .+ (phi_exact[i0,i0,i0] - phi_Fraw[i0,i0,i0])
psi_Fshift = psi_Fraw .+ (psi_exact[i0,i0,i0] - psi_Fraw[i0,i0,i0])
phi_Fpadshift = phi_Fpad .+ (phi_exact[i0,i0,i0] - phi_Fpad[i0,i0,i0])
psi_Fpadshift = psi_Fpad .+ (psi_exact[i0,i0,i0] - psi_Fpad[i0,i0,i0])
# Δψ = φ - mean(φ) misses the term mean(φ)|v|²/6 of ψ, i.e. a constant in ∂²ψ/∂vx²: shift it the same way
dxxpsi_Fshift = dxxpsi_Fraw .+ (dxxpsi_exact[i0,i0,i0] - dxxpsi_Fraw[i0,i0,i0])
dxxpsi_Fpadshift = dxxpsi_Fpad .+ (dxxpsi_exact[i0,i0,i0] - dxxpsi_Fpad[i0,i0,i0])

### Diagnostics ###
solutions = [("Fourier (raw)",phi_Fraw,dphi_Fraw,psi_Fraw,dxxpsi_Fraw,dxzpsi_Fraw),
           ("Fourier (shifted)",phi_Fshift,dphi_Fraw,psi_Fshift,dxxpsi_Fshift,dxzpsi_Fraw),
           ("Fourier (padded, shifted)",phi_Fpadshift,dphi_Fpad,psi_Fpadshift,dxxpsi_Fpadshift,dxzpsi_Fpad),
           ("B-splines",phi_B,dphi_B,psi_B,dxxpsi_B,dxzpsi_B)]
println("Part B (Gaussian), relative L2 errors on [$(v_min),$(v_max)]^3:")
solvetimes = Dict("Fourier (raw)"=>time_F,"Fourier (shifted)"=>time_F,"Fourier (padded, shifted)"=>time_Fpad,"B-splines"=>time_B)
errors = []
for (name,phi_m,dphi_m,psi_m,dxxpsi_m,dxzpsi_m) in solutions
    errs = (relL2_3D(phi_m,phi_exact,vs_eval),relL2_3D(dphi_m,dphi_exact,vs_eval),relL2_3D(psi_m,psi_exact,vs_eval),
            relL2_3D(dxxpsi_m,dxxpsi_exact,vs_eval),relL2_3D(dxzpsi_m,dxzpsi_exact,vs_eval))
    push!(errors,(name,errs))
    println("  $(rpad(name,26)) phi: $(errs[1]),  dphi/dvx: $(errs[2]),  psi: $(errs[3]),  d2psi/dvx2: $(errs[4]),  d2psi/dvxdvz: $(errs[5])")
end
@printf("Solve times: B-splines %.2f s (boundary + CG), Fourier %.2f s, padded Fourier %.2f s\n",time_B,time_F,time_Fpad)
if haskey(ENV,"RESULTS_CSV")
    csvfile = ENV["RESULTS_CSV"]
    mkpath(dirname(abspath(csvfile)))
    newfile = !isfile(csvfile)
    open(csvfile,"a") do io
        newfile && println(io,"Nv_bsplines,Nv_fourier,N_eval,boundary,method,err_phi,err_dphi_dvx,err_psi,err_d2psi_dvx2,err_d2psi_dvxdvz,time_s")
        for (name,errs) in errors
            println(io,join([Nv_bsplines,Nv_per,Nv_evalgrid,"full","\"$(name)\"",errs...,solvetimes[name]],","))
        end
    end
    println("Appended the errors to $(csvfile)")
end
println("Boundary values (exact first):")
println("  phi at face centre (0,0,v_max):  exact $(phi_exact[i0,i0,end])")
println("  phi at corner (v_max,v_max,v_max): exact $(phi_exact[end,end,end])")
println("  dphi/dvx at face centre (v_max,0,0): exact $(dphi_exact[end,i0,i0])")
println("  psi at face centre (0,0,v_max):  exact $(psi_exact[i0,i0,end])")
for (name,phi_m,dphi_m,psi_m,_,_) in solutions
    println("  $(rpad(name,26)) phi(face) $(phi_m[i0,i0,end]),  phi(corner) $(phi_m[end,end,end]),  dphi/dvx(face) $(dphi_m[end,i0,i0]),  psi(face) $(psi_m[i0,i0,end])")
end

### Plots ###
if PLOTS
figdir = joinpath(@__DIR__,"rosenbluth_convergence","figs"); mkpath(figdir)
figsuffix = "_N$(Nv_bsplines)"
# Saves a figure in all formats, with N_v in the file name
savefigs(fig,name) = for ext in ("png","pdf","svg") fig.savefig(joinpath(figdir,"$name$figsuffix.$ext"),dpi=150,bbox_inches="tight") end
textsize = 20   # titles and axis labels, legend and tick label sizes as in the MatrixBUG3D_gFP_script_examine_output scripts
legendsize = 14
rc("xtick",labelsize=legendsize); rc("ytick",labelsize=legendsize)
legendtexts = ["exact","Fourier (shifted)","Fourier (padded $(Nalias+1)x, shifted)","B-splines"]
quantities = [("\$\\varphi\$",phi_exact,[phi_Fshift,phi_Fpadshift,phi_B]),
              ("\$\\partial_{v_x} \\varphi\$",dphi_exact,[dphi_Fraw,dphi_Fpad,dphi_B]),
              ("\$\\psi\$",psi_exact,[psi_Fshift,psi_Fpadshift,psi_B]),
              ("\$\\partial_{v_x}^2 \\psi\$",dxxpsi_exact,[dxxpsi_Fshift,dxxpsi_Fpadshift,dxxpsi_B]),
              ("\$\\partial_{v_x} \\partial_{v_z} \\psi\$",dxzpsi_exact,[dxzpsi_Fraw,dxzpsi_Fpad,dxzpsi_B])]
panels = [(1,1),(1,2),(1,3),(2,1),(2,2)]

for (slicetitle,jy,jz,fname) in (("\$v_y = v_z = 0\$",i0,i0,"poisson3D_gaussian_slice_centre"),("\$v_y = 0\$, \$v_z = v_{min}\$ (boundary face)",i0,1,"poisson3D_gaussian_slice_boundary"))
    (fig,ax) = subplots(2,3,figsize=(18,10))
    fig.suptitle("3D Rosenbluth potentials of a Gaussian (\$\\Delta \\varphi = f\$, \$\\Delta \\psi = \\varphi\$), slice along \$v_x\$ at $(slicetitle)",fontsize=textsize)
    for ((qname,qexact,qmethods),(i,j)) in zip(quantities,panels)
        ax[i,j].plot(v_eval,qexact[:,jy,jz],"k--",linewidth=2)
        # plots only: the Fourier curves (all but the last method) are shifted to the exact value at the
        # middle of the slice (v_x = 0), so that they overlap there also on slices away from v = 0
        for (m,qm) in enumerate(qmethods)
            shift = m < length(qmethods) ? qexact[i0,jy,jz] - qm[i0,jy,jz] : 0.0
            ax[i,j].plot(v_eval,qm[:,jy,jz] .+ shift)
        end
        ax[i,j].set_xlabel("\$v_x\$",fontsize=textsize)
        ax[i,j].set_title(qname,fontsize=textsize)
    end
    ax[2,3].axis("off") # the sixth panel holds the legend
    ax[2,3].legend(ax[1,1].get_lines(),legendtexts,fontsize=legendsize,loc="center")
    fig.tight_layout(rect=(0,0,1,0.96))
    savefigs(fig,fname)
end

# Same slices, absolute values on a logarithmic axis (exact zeros, e.g. ∂²ψ/∂vx∂vz on the centre slice, are not drawn).
# The Fourier curves are shifted as in the linear plots (no change on the centre slice).
for (slicetitle,jy,jz,fname) in (("\$v_y = v_z = 0\$",i0,i0,"poisson3D_gaussian_slice_centre_logabs"),("\$v_y = 0\$, \$v_z = v_{min}\$ (boundary face)",i0,1,"poisson3D_gaussian_slice_boundary_logabs"))
    (fig,ax) = subplots(2,3,figsize=(18,10))
    fig.suptitle("3D Rosenbluth potentials of a Gaussian (\$\\Delta \\varphi = f\$, \$\\Delta \\psi = \\varphi\$), absolute values along \$v_x\$ at $(slicetitle)",fontsize=textsize)
    for ((qname,qexact,qmethods),(i,j)) in zip(quantities,panels)
        ax[i,j].semilogy(v_eval,abs.(qexact[:,jy,jz]),"k--",linewidth=2)
        for (m,qm) in enumerate(qmethods)
            shift = m < length(qmethods) ? qexact[i0,jy,jz] - qm[i0,jy,jz] : 0.0
            ax[i,j].semilogy(v_eval,abs.(qm[:,jy,jz] .+ shift))
        end
        ax[i,j].set_xlabel("\$v_x\$",fontsize=textsize)
        ax[i,j].set_title("|"*qname*"|",fontsize=textsize)
    end
    ax[2,3].axis("off")
    ax[2,3].legend(ax[1,1].get_lines(),legendtexts,fontsize=legendsize,loc="center")
    fig.tight_layout(rect=(0,0,1,0.96))
    savefigs(fig,fname)
end

let (fig,ax) = subplots(1,2,figsize=(13,5)) # let: no global fig/ax, which would make the slice loop above warn about soft scope
fig.suptitle("\$\\log_{10} |\\varphi - \\varphi_{exact}|\$ on the plane \$v_z = 0\$",fontsize=textsize)
for (m,(name,phi_m)) in enumerate((("Fourier (padded $(Nalias+1)x, shifted)",phi_Fpadshift),("B-splines",phi_B)))
    pcm = ax[m].pcolormesh(v_eval,v_eval,log10.(abs.(phi_m[:,:,i0].-phi_exact[:,:,i0]).+1e-16)',shading="auto")
    colorbar(pcm,ax=ax[m]).ax.tick_params(labelsize=legendsize)
    ax[m].set_xlabel("\$v_x\$",fontsize=textsize)
    ax[m].set_ylabel("\$v_y\$",fontsize=textsize)
    ax[m].set_title(name,fontsize=textsize)
end
savefigs(fig,"poisson3D_gaussian_phierror_vz0")
end
end
