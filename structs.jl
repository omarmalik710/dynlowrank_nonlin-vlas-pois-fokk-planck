module Structs
mutable struct xDomain1D
    x::Vector{Float64}
    const dx::Float64 # grid spacing
    const L::Float64 # domain width
    const N::Int64 # discretization points
end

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

mutable struct vDomain1D
    v::Vector{Float64}
    const dv::Vector{Float64} # grid spacings (not uniform for B-splines)
    const L::Float64 # domain width
    const N::Int64 # discretization points
end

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

RosbluthCoefs = Array{Float64,N} where N <: Any

mutable struct fSVD1D
    S::Matrix{Float64}
    X::Matrix{Float64}
    Vcoefs::Matrix{Float64}
    r::Int64
    Nx::Int64
    Nv::Int64
    kap::Int64 # charge
    m::Float64 # mass
end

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
    kap::Int64 # charge
    m::Float64 # mass
end

struct BasisUpdateOutput
    U::Array{Float64,N} where N <: Any
    M::Matrix{Float64}
end

struct CoefficientsXupdate1D
    e1Mu::Matrix{Float64}
    e2Mu::Matrix{Float64}
    f0::Vector{Float64}
end

struct CoefficientsXupdate3D
    e1Mu::Array{Float64,3}
    e2Mu::Array{Float64,3}
    f0::Array{Float64,4}
    g0Mu_Mu::Array{Float64,4}
end

struct CoefficientsVupdate1D
    e6Mu::Matrix{Float64}
    f1Mu::Matrix{Float64}
end

struct CoefficientsVupdate3D
    e6Mu::Array{Float64,3}
    f1Mu::Array{Float64,3}
    g1Mu_Mu::Array{Float64,4}
end

struct CoefficientsSupdate1D
    e1Mu::Matrix{Float64}
    e2Mu::Matrix{Float64}
    e6Mu::Matrix{Float64}
    f1Mu::Matrix{Float64}
end

struct CoefficientsSupdate3D
    e1Mu::Array{Float64,3}
    e2Mu::Array{Float64,3}
    e6Mu::Array{Float64,3}
    f1Mu::Array{Float64,3}
    g2Mu_Mu::Matrix{Float64}
end

CoefficientsXupdate = Union{CoefficientsXupdate1D,CoefficientsXupdate3D}
CoefficientsVupdate = Union{CoefficientsVupdate1D,CoefficientsVupdate3D}
CoefficientsSupdate = Union{CoefficientsSupdate1D,CoefficientsSupdate3D}
fSVD = Union{fSVD1D,fSVD3D}
xDomain = Union{xDomain1D,xDomain3D}
vDomain = Union{vDomain1D,vDomain3D}

end