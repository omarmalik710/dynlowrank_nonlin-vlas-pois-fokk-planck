# Computes the full 5D boundary tensors of the 3D Rosenbluth potentials
#   phi(v) = -1/(4pi) int f(w)/|v-w| dw,   psi(v) = -1/(8pi) int |v-w| f(w) dw
# on the face v_z = v_min (xy0),
#   T[lp,l,k1,k2,k3] = int B_lp(x1) B_l(y1) K((x1,y1,v_min),(x2,y2,z2)) B_k1(x2) B_k2(y2) B_k3(z2),
# i.e. the boundary tensors of the paper, with K = 1/|v1-v2| (phi) or K = |v1-v2| (psi), and stores them as raw column-major Float64 files
# (N^5 entries, 8 N^5 bytes each). The other five faces follow by symmetry (same B-splines in all
# directions, v_min = -v_max), see InhomoDirichlet.BoundaryTensors3D_Rosbluth_Face. The tensors are
# loaded by poisson3D_fourier-vs-bsplines.jl.
#
# Usage: julia -t <threads> boundarytensors3D_full.jl <N_v> [<savedir>]
#   N_v:    number of B-splines per direction (order 4: N_v - 2 knots)
#   savedir: default ENV["BOUNDARYTENSOR_DIR"], else saveddata/boundarytensors_full
#   ENV NV_QUAD: Gauss points per knot segment and direction (default cld(2*order-1,2) = 4)
#   ENV POTENTIALS: "phi,psi" (default), "phi" or "psi": which tensors to compute (separate jobs can compute them in parallel)
# A tensor whose file already exists is skipped; files are written under a temporary name and renamed
# when complete, so an interrupted job can simply be resubmitted.
using JLD
using BSplineKit
using LinearAlgebra
using TensorToolbox
using TensorOperations
using Trapz
using SparseArrays
using Polynomials
using SpecialPolynomials
using SpecialFunctions
using FastGaussQuadrature
using FFTW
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

BLAS.set_num_threads(1) # the threads are used by the quadrature

### Parameters (must match poisson3D_fourier-vs-bsplines.jl) ###
v_max = 6.0; v_min = -v_max
splineorder = 4
length(ARGS) >= 1 || error("Usage: julia -t <threads> boundarytensors3D_full.jl <N_v> [<savedir>]")
Nv = parse(Int,ARGS[1])
savedir = length(ARGS) >= 2 ? ARGS[2] : get(ENV,"BOUNDARYTENSOR_DIR",joinpath(@__DIR__,"saveddata","boundarytensors_full"))
mkpath(savedir)
nv_quad = parse(Int,get(ENV,"NV_QUAD",string(cld(2*splineorder-1,2))))
epsl = 0.0

Nv_knots = Nv - splineorder + 2
boundconds = Nothing()
BSplines_v = Initialize.init_bsplines(v_min,v_max,Nv_knots,splineorder,
                                      v_min,v_max,Nv_knots,splineorder,
                                      v_min,v_max,Nv_knots,splineorder,
                                      boundconds,boundconds,boundconds)
bsplinesv = BSplines_v.bsplines_comp1
@assert bsplinesv.B.N == Nv

(v_quad,v_weights) = gausslegendre(nv_quad)
bsplines5 = ntuple(_->bsplinesv,5)
quadpoints5 = ntuple(_->v_quad,5)
quadweights5 = ntuple(_->v_weights,5)
derivs5 = ntuple(_->Derivative(0),5)

@printf("N_v = %d (%d knots, order %d), v in [%g,%g]^3, %d Gauss points per segment, %d threads\n",
        Nv,Nv_knots,splineorder,v_min,v_max,nv_quad,Threads.nthreads())
@printf("Each tensor has %d^5 entries = %.3g GB; saving to %s\n",Nv,8*Nv^5/1e9,savedir)
flush(stdout)

potentials = split(get(ENV,"POTENTIALS","phi,psi"),",")
all(in(("phi","psi")),potentials) || error("POTENTIALS must be \"phi,psi\", \"phi\" or \"psi\"")
for (pot,name,kernel) in (("phi","Tphi_xy0",TwoParticle.phi_kernel),("psi","Tpsi_xy0",TwoParticle.psi_kernel))
    pot in potentials || continue
    filename = InhomoDirichlet.boundaryfull_filename(savedir,name,splineorder,v_max,Nv)
    if isfile(filename) && filesize(filename) == 8*Nv^5
        println("$(name): $(filename) exists, skipped"); flush(stdout)
        continue
    end
    println("Computing $(name)..."); flush(stdout)
    integfunc(x1::Vector{Float64},y1::Vector{Float64},x2::Vector{Float64},y2::Vector{Float64},z2::Vector{Float64}) = kernel(x1,y1,v_min,x2,y2,z2,epsl)
    T = Array{Float64,5}(undef,Nv,Nv,Nv,Nv,Nv)
    t = @elapsed mySplines.integrate_bsplines_gaussquad2_threaded!(T,integfunc,bsplines5,quadpoints5,quadweights5,derivs5;progress=true)
    tmpname = filename*".tmp"
    open(io->write(io,T),tmpname,"w")
    mv(tmpname,filename;force=true)
    save(replace(filename,".bin"=>"_info.jld"),"N",Nv,"order",splineorder,"v_max",v_max,"nv_quad",nv_quad,
         "nthreads",Threads.nthreads(),"walltime",t,"norm",norm(T))
    @printf("  done in %.1f s, saved to %s\n",t,filename); flush(stdout)
    T = nothing; GC.gc()
end
