# Exact multiply-add counts and storage of the intermediates of procedures (A) and (B)
# for evaluating the collision term, for B-splines (banded T: only the nonzeros of T and the valid band
# offsets are used) and for a general basis (dense T). No kernels are run; the formulas count exactly
# what the instrumented kernels execute and allocate (checked by measure_counts.jl).
# Storage = entries of all intermediates prescribed by the procedure (coefficients and the
# N³rs output excluded), in bytes (Float64). (A) general is evaluated slice-wise in (lp2, lp3).
#   out[lp1,lp2,lp3,i,j] = Σ T1[lp1,l1,k1] T2[lp2,l2,k2] T3[lp3,l3,k3] dtilde[l1,l2,l3,i] dbar[k1,k2,k3,j]
# The counts are used by measure_counts.jl to check the measured values; they are not plotted.
# Cases (T = (T100, T010, T000), r = s; 24 GB of RAM):
#   N : N = 16:8:128, k = 4, r = 10
#   r : N = 32, k = 4, r ∈ {2, 4, 8, 16, 24, 32}
#   k : N = 32, k ∈ 2:8, r = 10
# Writes results/counts.csv.
include(joinpath(@__DIR__, "common.jl"))

# Number of pairs (ℓ', offset) in the band of G for which the second index lies in 1:n
nvalid(G, n) = sum(count(d -> 1 <= lp + G.off0 + d - 1 <= n, 1:G.width) for lp in 1:G.nanchor)

# (variant, multiply-adds, entries of the intermediates) of all four variants, for N B-splines per direction and ranks r, s of d̃, d̄
function counts(N, order, r, s)
    S = galerkin_set(basis_with_N(N, order))
    T1, T2, T3 = S.T100, S.T010, S.T000
    p = KronBandedPlan(T1, T2, T3)
    n1, n2, n3 = length(p.G1.v), length(p.G2.v), length(p.G3.v)       # nonzeros of T1, T2, T3
    V1, V2, V3 = nvalid(p.G1, N), nvalid(p.G2, N), nvalid(p.G3, N)    # valid (anchor, offset) pairs
    # B-spline (banded)
    # The intermediates are stored with an offset axis of full band width w per anchor, i.e.
    # including the few out-of-range slots at the boundaries; form_P also runs over these.
    w1, w2, w3 = p.G1.width, p.G2.width, p.G3.width
    X  = (ops = n3 * s * N^2, mem = s * N^3 * w3)              # X[j,k1,k2,d3,lp3]  = Σ_k3 T3 dbar
    Y  = (ops = n2 * r * N^2, mem = r * N^3 * w2)              # Y[i,l3,d2,lp2,l1]  = Σ_l2 T2 dtilde
    P  = (ops = n1 * r * N^2 * w2, mem = r * N^3 * w2 * w1)    # P[i,l3,d2,lp2,d1,lp1] = Σ_l1 T1 Y
    B_ops = X.ops + Y.ops + P.ops + V1 * V2 * V3 * r * s # final: Σ over (k1,k2,l3) in the bands
    B_mem = X.mem + Y.mem + P.mem
    A_ops = X.ops + Y.ops + V2 * V3 * r * s * N^2 + n1 * r * s * N^2   # W = Σ_{k2,l3} Y X; Σ T1 W
    A_mem = X.mem + Y.mem + N^4 * r * s
    # general basis (dense T, all N³ entries)
    Bg_ops = N^5 * s + N^5 * r + N^6 * r + N^6 * r * s
    Bg_mem = N^4 * s + N^4 * r + N^5 * r
    Ag_ops = N^5 * r + N^6 * s + N^6 * r * s + N^5 * r * s   # U per lp2, V per (lp2,lp3), W, Σ T1 W
    Ag_mem = N^4 * r * s + N^3 * r + N^3 * s
    [("B", B_ops, B_mem), ("A", A_ops, A_mem), ("Bgen", Bg_ops, Bg_mem), ("Agen", Ag_ops, Ag_mem)]
end

const CASES = vcat([("N", N, 4, 10) for N in 16:8:128],
                   [("r", 32, 4, r) for r in (2, 4, 8, 16, 24, 32)],
                   [("k", 32, k, 10) for k in 2:8])

if abspath(PROGRAM_FILE) == @__FILE__
open(joinpath(RESULTS, "counts.csv"), "w") do io
    println(io, "sweep,kernel,N,order,r,s,madds,storage_bytes")
    for (sw, N, k, r) in CASES
        for (ker, ops, mem) in counts(N, k, r, r)
            println(io, join(string.((sw, ker, N, k, r, r, ops, 8 * mem)), ","))
        end
    end
end
println("wrote results/counts.csv")
end
