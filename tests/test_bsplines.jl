module BSplinesTests
    using ..Test
    using ..LinearAlgebra
    using ..Polynomials
    using ..SpecialPolynomials
    using ..BSplineKit
    using ..Trapz
    using ..Structs
    using ..Initialize
    using ..mySplines
    using ..InnerProducts
    include("./test_bsplines1D.jl")
    include("./test_bsplines3D.jl")

    # All tests of the B-spline basis, in 1D and 3D
    function runtests_bsplines()
        runtests_bsplines1D()
        runtests_bsplines3D()
    end

end