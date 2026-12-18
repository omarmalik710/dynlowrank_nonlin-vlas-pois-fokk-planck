module DynLowRankTests
    using ..Test
    using ..LinearAlgebra
    using ..TensorToolbox
    using ..TensorOperations
    using ..FastGaussQuadrature
    using ..BSplineKit
    using ..Trapz
    using ..Structs
    using ..Fourier
    using ..mySplines
    using ..Initialize
    using ..InnerProducts
    using ..InhomoDirichlet
    using ..Coefficients
    using ..TwoParticle
    using ..Integrators
    include("./test_dynlowrank1D1D.jl")
    include("./test_dynlowrank3D3D.jl")

    # All tests of the low-rank representation and the BUG integrator, in 1D and 3D
    function runtests_dynlowrank()
        runtests_dynlowrank1D1D()
        runtests_dynlowrank3D3D()
    end

end