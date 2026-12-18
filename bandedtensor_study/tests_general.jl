# Correctness of the general-basis (dense T) variants of (A) and (B) vs. dense @tensor.
include(joinpath(@__DIR__, "common.jl")); include(joinpath(@__DIR__, "generalbasis.jl"))
using Test
Random.seed!(4)
@testset "general-basis (A), (B)" begin
    Sx = galerkin_set(basis_with_N(10, 4)); Sy = galerkin_set(basis_with_N(12, 3)); Sz = galerkin_set(basis_with_N(14, 5))
    cMu = rand(10, 12, 14, 3); cNu = rand(10, 12, 14, 2)
    for (label, (T1, T2, T3)) in collterm_combos(Sx, Sy, Sz)
        ref = dense_v(cMu, cNu, T1, T2, T3); D = collect.((T1, T2, T3))
        out0 = zeros(size(ref))
        @test relerr(lstep2_general!(copy(out0), cMu, cNu, D...), ref) < 1e-12
        @test relerr(lstep1_general!(copy(out0), cMu, cNu, D...), ref) < 1e-12
    end
    # truly dense (non-banded) tensors
    T1, T2, T3 = rand(9, 9, 9), rand(9, 9, 9), rand(9, 9, 9); cMu = rand(9, 9, 9, 4); cNu = rand(9, 9, 9, 3)
    o = rand(9, 9, 9, 4, 3); ref = dense_v!(copy(o), cMu, cNu, T1, T2, T3)
    @test relerr(lstep2_general!(copy(o), cMu, cNu, T1, T2, T3), ref) < 1e-12
    @test relerr(lstep1_general!(copy(o), cMu, cNu, T1, T2, T3), ref) < 1e-12
end
