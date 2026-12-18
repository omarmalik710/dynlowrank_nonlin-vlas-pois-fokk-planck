module Structs
# Equidistant grid on the periodic domain [0,L] in x (sec:discrete_x)
mutable struct xDomain1D
    x::Vector{Float64}
    const dx::Float64 # grid spacing
    const L::Float64 # domain width
    const N::Int64 # discretization points
end

# Equidistant grid on the periodic domain in x = (x,y,z) (sec:discrete_x); comp1, comp2, comp3 are the directions x, y, z
mutable struct xDomain3D
    comp1::Vector{Float64}
    comp2::Vector{Float64}
    comp3::Vector{Float64}
    const dcomp1::Float64 # grid spacing in 1st component
    const dcomp2::Float64 # grid spacing in 2nd component
    const dcomp3::Float64 # grid spacing in 3nd component
    const dDom::Float64 # dcomp1*dcomp2*dcomp3
    const Lcomp1::Float64 # domain width in 1st component
    const Lcomp2::Float64 # domain width in 2nd component
    const Lcomp3::Float64 # domain width in 3rd component
    const Ncomp1::Int64 # discretization points in 1st component
    const Ncomp2::Int64 # discretization points in 2nd component 
    const Ncomp3::Int64 # discretization points in 3nd component 
    const NDom::Int64 # Ncomp1*Ncomp2*Ncomp3
end

# Collocation points of the B-splines on [v_min,v_max]; N = N_v is the number of B-splines
mutable struct vDomain1D
    v::Vector{Float64}
    const dv::Vector{Float64} # grid spacings (not uniform for B-splines)
    const L::Float64 # domain width
    const N::Int64 # discretization points
end

# Collocation points of the B-splines in the directions v_x, v_y, v_z (comp1, comp2, comp3)
mutable struct vDomain3D
    comp1::Vector{Float64}
    comp2::Vector{Float64}
    comp3::Vector{Float64}
    const dcomp1::Vector{Float64} # grid spacing in 1st component
    const dcomp2::Vector{Float64} # grid spacing in 2nd component
    const dcomp3::Vector{Float64} # grid spacing in 3nd component
    const Lcomp1::Float64 # domain width in 1st component
    const Lcomp2::Float64 # domain width in 2nd component
    const Lcomp3::Float64 # domain width in 3rd component
    const Ncomp1::Int64 # discretization points in 1st component
    const Ncomp2::Int64 # discretization points in 2nd component 
    const Ncomp3::Int64 # discretization points in 3nd component 
    const NDom::Int64 # Ncomp1*Ncomp2*Ncomp3
end

# B-spline coefficients of the Rosenbluth potentials φ_{i2} or ψ_{i2} (eq:Rosenbluth_lowrank)
RosbluthCoefs = Array{Float64,N} where N <: Any

# Low-rank representation f(x,v,t) = Σ_{i1,i2} X_{i1}(x,t) S_{i1,i2}(t) V_{i2}(v,t) in 1D1V (eq:f_lowrank).
# X holds the values on the grid in x, size (Nx,r); Vcoefs holds the B-spline coefficients of V, size (Nv,r)
mutable struct fSVD1D
    S::Matrix{Float64}
    X::Matrix{Float64}
    Vcoefs::Matrix{Float64}
    r::Int64
    Nx::Int64
    Nv::Int64
    kap::Int64 # charge κ
    m::Float64 # mass m
end

# Low-rank representation of f (eq:f_lowrank) and of its Rosenbluth potentials (eq:Rosenbluth_lowrank) in 3D3V:
#   S         S_{i1,i2}, size (r,r)
#   X         values of X_{i1} on the grid in x, size (Nx,Ny,Nz,r)
#   Vcoefs    B-spline coefficients V_{l1,l2,l3,i2} of V_{i2} (eq:bsplinesbasis3D), size (Nvx,Nvy,Nvz,r)
#   phicoefs  the same for φ_{i2}, psicoefs for ψ_{i2}
# The checkpoints of the simulations store this type: if the names or types of its fields change, old checkpoints
# cannot be loaded anymore
mutable struct fSVD3D
    S::Matrix{Float64}
    X::Array{Float64,4}
    Vcoefs::Array{Float64,4}
    phicoefs::Array{Float64,4}
    psicoefs::Array{Float64,4}
    r::Int64
    Nx::Int64
    Ny::Int64
    Nz::Int64
    NxDom::Int64
    Nvx::Int64
    Nvy::Int64
    Nvz::Int64
    NvDom::Int64
    kap::Int64 # charge κ
    m::Float64 # mass m
end

# Result of a K- or L-step: the new orthonormal basis U (X̂ or the B-spline coefficients of V̂) and the projection
# onto it of the old basis, M = <X̂,X⁰> or N = <V̂,V⁰>, which gives the initial value M S⁰ Nᵀ of the S-step
struct BasisUpdateOutput
    U::Array{Float64,N} where N <: Any
    M::Matrix{Float64}
end

# Coefficients of the K-step in 1D1V (eq:K-equations without collision term): e1, e2 of size (r,r), E of size (Nx,)
struct CoefficientsXupdate1D
    e1::Matrix{Float64}
    e2::Matrix{Float64}
    E::Vector{Float64}
end

# Coefficients of the K-step (eq:K-equations): e1, e2 of size (3,r,r), E of size (3,Nx,Ny,Nz), g1 of size (Nx,Ny,Nz,r)
struct CoefficientsXupdate3D
    e1::Array{Float64,3}
    e2::Array{Float64,3}
    E::Array{Float64,4}
    g1::Array{Float64,4}
end

# Coefficients of the L-step in 1D1V (eq:L-equations without collision term): e3, e4 of size (r,r)
struct CoefficientsVupdate1D
    e3::Matrix{Float64}
    e4::Matrix{Float64}
end

# Coefficients of the L-step (eq:L-equations): e3, e4 of size (3,r,r), g2 of size (Nvx,Nvy,Nvz,r).
# g2 is the projection onto the B-splines, i.e. the collision term on the right-hand side of eq:L-equations2
struct CoefficientsVupdate3D
    e3::Array{Float64,3}
    e4::Array{Float64,3}
    g2::Array{Float64,4}
end

# Coefficients of the S-step in 1D1V (eq:S-equations without collision term): all of size (r,r)
struct CoefficientsSupdate1D
    e1::Matrix{Float64}
    e2::Matrix{Float64}
    e3::Matrix{Float64}
    e4::Matrix{Float64}
end

# Coefficients of the S-step (eq:S-equations): e1, e2, e3, e4 of size (3,r,r), g3 of size (r,r)
struct CoefficientsSupdate3D
    e1::Array{Float64,3}
    e2::Array{Float64,3}
    e3::Array{Float64,3}
    e4::Array{Float64,3}
    g3::Matrix{Float64}
end

fSVD = Union{fSVD1D,fSVD3D}
xDomain = Union{xDomain1D,xDomain3D}
vDomain = Union{vDomain1D,vDomain3D}
end