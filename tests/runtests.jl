# Runs all tests: julia --project=. -t 4 tests/runtests.jl
using LinearAlgebra
using SparseArrays
using TensorToolbox
using TensorOperations
using FastGaussQuadrature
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
include("./../inhomodirichlet.jl")
include("./../coefficients.jl")
include("./../helperfuncs.jl")
include("./../initialize.jl")
include("./../twoparticle3D.jl")
include("./../integrators.jl")
include("./test_initialize.jl")
include("./test_fourier.jl")
include("./test_bsplines.jl")
include("./test_dynlowrank.jl")
include("./test_boundtensors3D.jl")

@testset verbose = true "ALL TESTS" begin
    InitializeTests.runtests_periodicdomain()

    InitializeTests.runtests_nonperiodicdomain()

    FourierTests.runtests_fourier()

    BSplinesTests.runtests_bsplines()

    DynLowRankTests.runtests_dynlowrank()

    splineorder = 2; v_max = 8.0; Nv_knots = 7
    BoundaryTensorsTests.runtests_boundtensors3D(splineorder,v_max,Nv_knots)
    splineorder = 3; v_max = 8.0; Nv_knots = 7
    BoundaryTensorsTests.runtests_boundtensors3D(splineorder,v_max,Nv_knots)
    splineorder = 4; v_max = 8.0; Nv_knots = 7
    BoundaryTensorsTests.runtests_boundtensors3D(splineorder,v_max,Nv_knots)
end

return
