# Correctness tests for kernel (A) (contraction order of eq:colltermLstep1) vs. dense @tensor.
include(joinpath(@__DIR__, "common.jl"))
using Test
Random.seed!(3)

@testset "kernel (A) lstep1" begin
    @testset "anisotropic grid, all 12 combos" begin
        Sx = galerkin_set(basis_with_N(10, 4)); Sy = galerkin_set(basis_with_N(12, 3))
        Sz = galerkin_set(basis_with_N(14, 5))
        dtilde = rand(10, 12, 14, 3); dbar = rand(10, 12, 14, 2)
        for (label, (T1, T2, T3)) in collterm_combos(Sx, Sy, Sz)
            @test relerr(apply_tensor_kron_v_lstep1(dtilde, dbar, T1, T2, T3), dense_v(dtilde, dbar, T1, T2, T3)) < 1e-12
        end
    end
    @testset "orders 2-6, r ≠ s, accumulation, views, plan reuse" begin
        for order in 2:6
            N = 13; S = galerkin_set(basis_with_N(N, order))
            T1, T2, T3 = S.T100, S.T010, S.T000
            dtilde = rand(N, N, N, 4); dbar = rand(N, N, N, 5)
            plan = KronBandedPlan(T1, T2, T3)
            out0 = rand(N, N, N, 4, 5)
            ref = dense_v!(copy(out0), dtilde, dbar, T1, T2, T3)
            @test relerr(apply_tensor_kron_v_lstep1!(copy(out0), dtilde, dbar, T1, T2, T3; plan), ref) < 1e-12
            dtilde2 = rand(N, N, N, 6)
            @test relerr(apply_tensor_kron_v_lstep1(view(dtilde2, :, :, :, 2:5), dbar, T1, T2, T3; plan),
                         dense_v(dtilde2[:, :, :, 2:5], dbar, T1, T2, T3)) < 1e-12
        end
    end
    @testset "agrees with (B) and keeps BLAS thread count" begin
        N = 20; S = galerkin_set(basis_with_N(N, 4)); dtilde = rand(N, N, N, 3); dbar = rand(N, N, N, 3)
        nb = BLAS.get_num_threads()
        @test relerr(apply_tensor_kron_v_lstep1(dtilde, dbar, S.T110, S.T000, S.T100),
                     apply_tensor_kron_v_banded(dtilde, dbar, S.T110, S.T000, S.T100)) < 1e-12
        @test BLAS.get_num_threads() == nb
    end
end
