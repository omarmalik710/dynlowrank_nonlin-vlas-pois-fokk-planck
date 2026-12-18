# Phase 5 correctness tests: banded (B) and fused (C) kernels vs. dense @tensor reference.
include(joinpath(@__DIR__, "common.jl"))
using Test
Random.seed!(1)

rows = Any[]   # case, kernel, operation, relerr

@testset "GroupBandedTensors" begin
    @testset "container / conversions" begin
        for order in (3, 4, 5)
            B = basis_with_N(14, order)
            S = galerkin_set(B)
            for (name, T) in pairs(S)
                @test Array(reanchor(band_entries(T))) == Array(T)
                T isa BandedTensor3D && @test Array(GroupBandedTensor(T)) == Array(T)
            end
            g = GroupBandedTensor(S.T000)
            @test storage_ratio(g) ≈ (2order - 1)^2 / 14^2
        end
        Tr = BandedTensor3D{Float64}(undef, 12, Val(2)); rand!(Tr)
        @test Array(GroupBandedTensor(Tr)) == Array(Tr)
        @test Array(reanchor(band_entries(PermutedDimsArray(Tr, (3,1,2))))) == Array(PermutedDimsArray(Tr, (3,1,2)))
    end

    @testset "intermediates X, Y, P" begin
        B = basis_with_N(11, 4); S = galerkin_set(B)
        T1, T2, T3 = S.T100, S.T010, S.T110
        dtilde = rand(11, 11, 11, 3); dbar = rand(11, 11, 11, 2)
        Xg, Yg, Pg = banded_intermediates(dtilde, dbar, KronBandedPlan(T1, T2, T3))
        T1d, T2d, T3d = Array(T1), Array(T2), Array(T3)
        @tensor X[lp3,l3,k1,k2,j] := T3d[lp3,l3,k3] * dbar[k1,k2,k3,j]
        @tensor Y[lp2,k2,l1,l3,i] := T2d[lp2,l2,k2] * dtilde[l1,l2,l3,i]
        @tensor P[lp1,k1,lp2,k2,l3,i] := T1d[lp1,l1,k1] * Y[lp2,k2,l1,l3,i]
        @test Array(Xg) ≈ X rtol = 1e-13
        @test Array(Yg) ≈ Y rtol = 1e-13
        @test Array(Pg) ≈ P rtol = 1e-13
        println("storage ratio X = ", storage_ratio(Xg), "  Y = ", storage_ratio(Yg), "  P = ", storage_ratio(Pg))
    end

    # Compares the kernels (B) and (C) for both contractions with the dense reference, and stores the relative errors in rows
    function check(case, T1, T2, T3, dtilde, dbar)
        ref_v = dense_v(dtilde, dbar, T1, T2, T3)
        ref_p = dense_vproj(dtilde, dbar, T1, T2, T3)
        for (kname, fv, fp) in (("banded", apply_tensor_kron_v_banded, apply_tensor_kron_vproj_banded),
                                ("fused",  apply_tensor_kron_v_fused,  apply_tensor_kron_vproj_fused))
            ev = relerr(fv(dtilde, dbar, T1, T2, T3), ref_v)
            ep = relerr(fp(dtilde, dbar, T1, T2, T3), ref_p)
            push!(rows, (case, kname, "v", ev)); push!(rows, (case, kname, "vproj", ep))
            @test ev < 1e-12
            @test ep < 1e-12
        end
    end

    @testset "random BandedTensor3D (b=$b)" for b in (1, 2, 3)
        N = 13
        Ts = [rand!(BandedTensor3D{Float64}(undef, N, Val(b))) for _ in 1:3]
        check("random_b$b", Ts..., rand(N, N, N, 4), rand(N, N, N, 3))
    end

    @testset "collision-term combos (order $order)" for order in (3, 4)
        N = 12
        S = galerkin_set(basis_with_N(N, order))
        dtilde = rand(N, N, N, 4); dbar = rand(N, N, N, 3)
        for (label, (T1, T2, T3)) in collterm_combos(S, S, S)
            check("o$(order)_$label", T1, T2, T3, dtilde, dbar)
        end
    end

    @testset "band shift, non-cubic (Dirichlet-recombined)" begin
        N = 13
        B = basis_with_N(N, 4); R = RecombinedBSplineBasis(B, Derivative(0))
        Ts = [galerkin_tensor((R, R, B), Derivative.(d)) for d in ((0,0,0), (1,0,0), (0,1,1))]
        println("shifted tensor: ", summary(Ts[1]))
        n = length(R)
        check("shift_nonsquare", Ts..., rand(n, n, n, 3), rand(N, N, N, 2))
    end
end

write_csv(joinpath(RESULTS, "accuracy.csv"), ["case", "kernel", "op", "relerr"], rows)
@printf("max relative error over %d checks: %.2e\n", length(rows), maximum(last.(rows)))
