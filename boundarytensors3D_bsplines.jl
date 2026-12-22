# Computes the boundary tensors of the 3D Rosenbluth potentials
#   phi(v) = -1/(4pi) int f(w)/|v-w| dw,   psi(v) = -1/(8pi) int |v-w| f(w) dw
# on the faces v_z = v_min (xy0) and v_z = v_max (xyN),
#   T[lp,l,k1,k2,k3] = int B_lp(x1) B_l(y1) K((x1,y1,v_z),(x2,y2,z2)) B_k1(x2) B_k2(y2) B_k3(z2),
# with K = 1/|v1-v2| (phi) or K = |v1-v2| (psi), i.e. the boundary tensors of the paper with lp = l1', l = l2',
# for the simulations with MatrixBUG3D_gFP_script.jl. The other four faces follow by symmetry, see InhomoDirichlet.BoundaryTensors3D_Rosbluth_Symm.
# (The tensors for rosenbluth_convergence/ are computed by boundarytensors3D_full.jl.)
#
# Usage: julia -t <threads> boundarytensors3D_bsplines.jl <splineorder> <N_v>
#   N_v: number of B-splines per direction, i.e. N_v - splineorder + 2 knots
# The four tensors (8 N_v^5 bytes each) are saved to BOUNDARYTENSOR_DIR (default saveddata/boundarytensors), where the simulation
# script looks for them. Tensors that already exist are skipped.
using BSplineKit
using LinearAlgebra
using TensorToolbox
using TensorOperations
using Polynomials
using SpecialPolynomials
using Trapz
using FastGaussQuadrature
using SparseArrays
using FFTW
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

BLAS.set_num_threads(1) # the threads are used by the quadrature

length(ARGS) == 2 || error("Usage: julia -t <threads> boundarytensors3D_bsplines.jl <splineorder> <N_v>")
splineorder = parse(Int64,ARGS[1])
Nv = parse(Int64,ARGS[2])
Nv_knots = Nv - splineorder + 2
v_max = 8.0; v_min = -v_max # as in the simulations

savepath = get(ENV,"BOUNDARYTENSOR_DIR",joinpath(@__DIR__,"saveddata","boundarytensors"))
mkpath(savepath)

BSplines_v = Initialize.init_bsplines(v_min,v_max,Nv_knots,splineorder,
                                      v_min,v_max,Nv_knots,splineorder,
                                      v_min,v_max,Nv_knots,splineorder,
                                      Nothing(),Nothing(),Nothing())
bsplinesv = BSplines_v.bsplines_comp1
@assert bsplinesv.B.N == Nv

# Gaussian quadrature parameters
(v_quad,v_weights) = gausslegendre(cld(2*splineorder-1,2))
bsplines5 = ntuple(_->bsplinesv,5)
quadpoints5 = ntuple(_->v_quad,5)
quadweights5 = ntuple(_->v_weights,5)
derivs5 = ntuple(_->Derivative(0),5)

# For each potential and face: kernel 1/|v-v'| (phi) or |v-v'| (psi) with v on the face v_z = vz1, integrated against the five B-splines
for (potential,kernel) in (("phi",TwoParticle.phi_kernel),("psi",TwoParticle.psi_kernel)), (face,vz1) in (("xy0",v_min),("xyN",v_max))
    filename = "$(savepath)/T$(potential)_$(face)_order$(splineorder)_vmax$(v_max)_N$(Nv)N$(Nv)N$(Nv).jld"
    if isfile(filename)
        println("$(filename) exists, skipped")
        continue
    end
    println("Computing T$(potential)_$(face)...")
    integfunc(vx1::Vector{Float64},vy1::Vector{Float64},vx2::Vector{Float64},vy2::Vector{Float64},vz2::Vector{Float64}) = kernel(vx1,vy1,vz1,vx2,vy2,vz2,0.0)
    T = zeros(Nv,Nv,Nv,Nv,Nv)
    mySplines.integrate_bsplines_gaussquad2_threaded!(T,integfunc,bsplines5,quadpoints5,quadweights5,derivs5)
    # Written under a temporary name first, so that an interrupted job does not leave an incomplete file
    tmpname = replace(filename,".jld"=>"_incomplete.jld")
    save(tmpname,"data",T)
    mv(tmpname,filename;force=true)
end
