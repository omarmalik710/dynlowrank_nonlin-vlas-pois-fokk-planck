"""
    GroupBandedTensors

Prototype of N-mode "group-banded" tensors and banded kernels for

    v:     out[lp1,lp2,lp3,i1,j1] = Σ T1[lp1,l1,k1] T2[lp2,l2,k2] T3[lp3,l3,k3] dtilde[l1,l2,l3,i1] dbar[k1,k2,k3,j1]
    vproj: out[ip1,i1,j1]         = Σ dtilde[lp1,lp2,lp3,ip1] * (v-term)[lp1,lp2,lp3,i1,j1]

where T1, T2, T3 are 3-mode banded Galerkin tensors (BSplineKit `BandedTensor3D`, or
`PermutedDimsArray`s of them). These are the contractions of procedures (A) and (B)
for evaluating the collision term in the paper, with dtilde = d̃, dbar = d̄, out = d, and the indices
lp1, lp2, lp3 = ℓ'1, ℓ'2, ℓ'3, l1, l2, l3 = ℓ1, ℓ2, ℓ3, k1, k2, k3 = k1, k2, k3 and i1, j1 (ranks).
In the collision term, d̃ contains the B-spline coefficients of V (or L) and d̄ those of φ or ψ;
the tensors T^{s1,s2,s3} for each term are those of the collision term of the L-step.

A tensor is *group-banded* when its modes are split into
  * band groups: sets of modes that are mutually banded. One mode is the anchor; every
    other mode `o` in the group satisfies `idx(o) = idx(anchor) + off0[o] + d - 1` with
    `d ∈ 1:width`.
  * free modes, which are dense.
The data is a dense array that holds, per band group, one anchor axis plus one *offset*
axis per non-anchor mode, next to the free axes. `BandedTensor3D` is the special case with
a single group of three modes.

Three kernels are provided:
  (A) `apply_tensor_kron_v_lstep1!`. The contraction order of procedure (A) in
      the paper: the banded X and Y of (B), then a dense N⁴rs intermediate
      W = Σ_{k2,l3} Y X (the band structure is lost here), then T1 applied to W.
  (B) `apply_tensor_kron_v_banded!` / `_vproj_banded!`. The contraction order of
      procedure (B): group-banded intermediates X (1 group), Y (1 group) and P (2 groups).
  (C) `apply_tensor_kron_v_fused!` / `_vproj_fused!`. These work matrix-free on local
      w³ patches, reusing partial products per (lp2,lp3), and store no large intermediates.
"""
module GroupBandedTensors

using LinearAlgebra
using BSplineKit
using BSplineKit.BandedTensors: BandedTensor3D, band_indices

export GroupBandedTensor, storage_ratio, band_entries, anchor_entries, reanchor,
       KronBandedPlan, banded_intermediates, OpCounter,
       apply_tensor_kron_v_banded, apply_tensor_kron_v_banded!,
       apply_tensor_kron_vproj_banded, apply_tensor_kron_vproj_banded!,
       apply_tensor_kron_v_lstep1, apply_tensor_kron_v_lstep1!,
       apply_tensor_kron_v_fused, apply_tensor_kron_v_fused!,
       apply_tensor_kron_vproj_fused, apply_tensor_kron_vproj_fused!

# =====================================================================================
# Generic container
# =====================================================================================

"""
    GroupBandedTensor{T,N,D} <: AbstractArray{T,N}

`N`-mode tensor stored as a `D`-dimensional dense array `data`.
`axes_desc[a] = (kind, mode)` describes data axis `a`, where `kind` is one of
`:free`, `:anchor` or `:offset`. For an offset mode `o`, `anchorof[o]` is its anchor
mode and `off0[o]` its smallest offset relative to the anchor.
"""
struct GroupBandedTensor{T,N,D} <: AbstractArray{T,N}
    dims      :: Dims{N}
    axes_desc :: NTuple{D,Tuple{Symbol,Int}}
    anchorof  :: NTuple{N,Int}
    off0      :: NTuple{N,Int}
    data      :: Array{T,D}
end

# Size of the N-mode tensor (not of `data`)
Base.size(A::GroupBandedTensor) = A.dims

# Entry of the N-mode tensor, where entries outside of the bands are zero
@inline function Base.getindex(A::GroupBandedTensor{T,N,D}, I::Vararg{Int,N}) where {T,N,D}
    @boundscheck checkbounds(A, I...)
    valid = true
    idx = ntuple(Val(D)) do a
        kind, mode = A.axes_desc[a]
        if kind === :offset
            d = I[mode] - I[A.anchorof[mode]] - A.off0[mode] + 1
            valid &= 1 <= d <= size(A.data, a)
            d
        else
            I[mode]
        end
    end
    valid ? @inbounds(A.data[idx...]) : zero(T)
end

"""Fraction of dense storage used by the group-banded representation."""
storage_ratio(A::GroupBandedTensor) = length(A.data) / prod(A.dims)

# =====================================================================================
# Extracting the non-zeros of a 3-mode banded tensor
# =====================================================================================

"""Coordinate list of the non-zeros of a 3-mode tensor."""
struct BandEntries
    dims :: Dims{3}
    idx  :: NTuple{3,Vector{Int}}
    v    :: Vector{Float64}
end

"""
    band_entries(T)

Non-zero entries of a 3-mode banded tensor. There is an O(N w²) fast path for
`BandedTensor3D` and for `PermutedDimsArray` of one; any other `AbstractArray` falls
back to a dense O(N³) scan.
"""
function band_entries(T::BandedTensor3D)
    N1, N2, N3 = size(T)
    I = Int[]; J = Int[]; K = Int[]; V = Float64[]
    for k in 1:N3
        inds = band_indices(T, k)
        S = parent(T[:, :, k])
        for (jj, l) in enumerate(inds), (ii, lp) in enumerate(inds)
            (1 <= lp <= N1 && 1 <= l <= N2) || continue
            v = S[ii, jj]
            iszero(v) && continue
            push!(I, lp); push!(J, l); push!(K, k); push!(V, v)
        end
    end
    BandEntries((N1, N2, N3), (I, J, K), V)
end

# Non-zeros of a permuted `BandedTensor3D`: those of the parent with permuted index lists
function band_entries(T::PermutedDimsArray{<:Any,3,perm,iperm,<:BandedTensor3D}) where {perm,iperm}
    E = band_entries(parent(T))
    BandEntries(size(T), ntuple(n -> E.idx[perm[n]], 3), E.v)
end

# Dense scan for all other tensors
function band_entries(T::AbstractArray{<:Real,3})
    I = Int[]; J = Int[]; K = Int[]; V = Float64[]
    for c in CartesianIndices(T)
        v = T[c]
        iszero(v) && continue
        push!(I, c[1]); push!(J, c[2]); push!(K, c[3]); push!(V, v)
    end
    BandEntries(size(T), (I, J, K), V)
end

"""
Non-zeros grouped by their mode-1 index (the anchor), CSR-like. Each entry keeps the
offset index `d` of mode `offmode` relative to the anchor, and the index `c` of the
contracted mode `conmode`.
"""
struct AnchoredEntries
    nanchor :: Int
    ptr     :: Vector{Int}
    d       :: Vector{Int}
    c       :: Vector{Int}
    v       :: Vector{Float64}
    off0    :: Int
    width   :: Int
end

# Group the entries of `E` by their mode-1 index, with `offmode` as offset mode and `conmode` as contracted mode
function anchor_entries(E::BandEntries, offmode::Int, conmode::Int)
    A = E.idx[1]; O = E.idx[offmode]; C = E.idx[conmode]
    rel = O .- A
    off0 = isempty(rel) ? 0 : minimum(rel)
    width = isempty(rel) ? 1 : maximum(rel) - off0 + 1
    n = E.dims[1]
    p = sortperm(A)
    counts = zeros(Int, n)
    for a in A
        counts[a] += 1
    end
    ptr = cumsum([1; counts])
    AnchoredEntries(n, ptr, rel[p] .- off0 .+ 1, C[p], E.v[p], off0, width)
end

"""
    reanchor(E::BandEntries) -> GroupBandedTensor

Store a 3-mode banded tensor as one band group anchored at mode 1, with data layout
`(d2, d3, lp1)`. This gives the slices `T[lp1, :, :]` as dense `w×w` blocks, which the fused
kernel needs. `BandedTensor3D` itself is the same structure anchored at mode 3.
"""
function reanchor(E::BandEntries)
    I, J, K = E.idx
    o2 = minimum(J .- I); w2 = maximum(J .- I) - o2 + 1
    o3 = minimum(K .- I); w3 = maximum(K .- I) - o3 + 1
    data = zeros(w2, w3, E.dims[1])
    for e in eachindex(E.v)
        data[J[e] - I[e] - o2 + 1, K[e] - I[e] - o3 + 1, I[e]] = E.v[e]
    end
    GroupBandedTensor(E.dims, ((:offset, 2), (:offset, 3), (:anchor, 1)),
                      (0, 1, 1), (0, o2, o3), data)
end

"""`BandedTensor3D` → `GroupBandedTensor` with its native anchor (mode 3)."""
function GroupBandedTensor(T::BandedTensor3D)
    E = band_entries(T)
    I, J, K = E.idx
    o1 = minimum(I .- K); w1 = maximum(I .- K) - o1 + 1
    o2 = minimum(J .- K); w2 = maximum(J .- K) - o2 + 1
    data = zeros(w1, w2, E.dims[3])
    for e in eachindex(E.v)
        data[I[e] - K[e] - o1 + 1, J[e] - K[e] - o2 + 1, K[e]] = E.v[e]
    end
    GroupBandedTensor(E.dims, ((:offset, 1), (:offset, 2), (:anchor, 3)),
                      (3, 3, 0), (o1, o2, 0), data)
end

# =====================================================================================
# Optional instrumentation: multiply-adds executed and Float64 entries of the intermediates
# allocated. Pass `counter = OpCounter()` to a kernel; `nothing` (default) disables it.
# =====================================================================================

struct OpCounter
    madds   :: Threads.Atomic{Int}
    entries :: Threads.Atomic{Int}
end
# Counter starting from zero; `addops!` adds n multiply-adds and `addmem!` the number of entries of the array A
OpCounter() = OpCounter(Threads.Atomic{Int}(0), Threads.Atomic{Int}(0))
addops!(::Nothing, n) = nothing
addops!(c::OpCounter, n) = (Threads.atomic_add!(c.madds, Int(n)); nothing)
addmem!(::Nothing, A) = nothing
addmem!(c::OpCounter, A) = (Threads.atomic_add!(c.entries, length(A)); nothing)

# =====================================================================================
# Threading helper: split 1:n into chunks; each task gets its own scratch from `init`.
# =====================================================================================

# Runs f(range, init()) for each chunk in its own task and returns the results of all tasks
function tchunks(f, n::Int, init)
    nt = min(Threads.nthreads(), n)
    ranges = [((c - 1) * n ÷ nt + 1):(c * n ÷ nt) for c in 1:nt]
    tasks = [Threads.@spawn f(r, init()) for r in ranges]
    map(fetch, tasks)
end

# =====================================================================================
# Kernel (B): group-banded intermediates
# =====================================================================================

"""
Pre-processed band structure of (T1, T2, T3) for kernel (B). Build it once per set of
Galerkin tensors; the cost is O(N w²).
"""
struct KronBandedPlan
    G1 :: AnchoredEntries   # T1[lp1,l1,k1]: anchor lp1, offset k1, contract l1
    G2 :: AnchoredEntries   # T2[lp2,l2,k2]: anchor lp2, offset k2, contract l2
    G3 :: AnchoredEntries   # T3[lp3,l3,k3]: anchor lp3, offset l3, contract k3
    dimsT :: NTuple{3,Dims{3}}
end

# Plan for the given tensors, with the anchor, offset and contracted modes listed above
KronBandedPlan(T1, T2, T3) =
    KronBandedPlan(anchor_entries(band_entries(T1), 3, 2),
                   anchor_entries(band_entries(T2), 3, 2),
                   anchor_entries(band_entries(T3), 2, 3),
                   (size(T1), size(T2), size(T3)))

# X[j1, k1, k2, d3, lp3] = Σ_k3 T3[lp3, l3(d3), k3] dbar[k1, k2, k3, j1]
function form_X(Bp::Array{Float64,4}, G3::AnchoredEntries, ctr = nothing)
    s, N1k, N2k, N3k = size(Bp)
    L = s * N1k * N2k
    X = zeros(s, N1k, N2k, G3.width, G3.nanchor)
    Xm = reshape(X, L, G3.width, G3.nanchor)
    Bm = reshape(Bp, L, N3k)
    tchunks(G3.nanchor, () -> nothing) do lps, _
        cnt = 0
        @inbounds for lp in lps, e in G3.ptr[lp]:(G3.ptr[lp + 1] - 1)
            d = G3.d[e]; c = G3.c[e]; v = G3.v[e]
            @simd for q in 1:L
                Xm[q, d, lp] += v * Bm[q, c]
            end
            cnt += L
        end
        addops!(ctr, cnt)
    end
    X
end

# Y[i1, l3, d2, lp2, l1] = Σ_l2 T2[lp2, l2, k2(d2)] dtilde[l1, l2, l3, i1]
function form_Y(Ap::Array{Float64,4}, G2::AnchoredEntries, ctr = nothing)
    r, N3l, N1l, N2l = size(Ap)          # Ap[i1, l3, l1, l2]
    L = r * N3l
    Y = zeros(r, N3l, G2.width, G2.nanchor, N1l)
    Ym = reshape(Y, L, G2.width, G2.nanchor, N1l)
    Am = reshape(Ap, L, N1l, N2l)
    tchunks(G2.nanchor, () -> nothing) do lps, _
        cnt = 0
        @inbounds for lp in lps, e in G2.ptr[lp]:(G2.ptr[lp + 1] - 1)
            d = G2.d[e]; c = G2.c[e]; v = G2.v[e]
            for l1 in 1:N1l
                @simd for q in 1:L
                    Ym[q, d, lp, l1] += v * Am[q, l1, c]
                end
            end
            cnt += L * N1l
        end
        addops!(ctr, cnt)
    end
    Y
end

# P[i1, l3, d2, lp2, d1, lp1] = Σ_l1 T1[lp1, l1, k1(d1)] Y[i1, l3, d2, lp2, l1]
function form_P(Y::Array{Float64,5}, G1::AnchoredEntries, ctr = nothing)
    r, N3l, w2, N2lp, N1l = size(Y)
    L = r * N3l * w2 * N2lp
    P = zeros(r, N3l, w2, N2lp, G1.width, G1.nanchor)
    Pm = reshape(P, L, G1.width, G1.nanchor)
    Ym = reshape(Y, L, N1l)
    tchunks(G1.nanchor, () -> nothing) do lps, _
        cnt = 0
        @inbounds for lp in lps, e in G1.ptr[lp]:(G1.ptr[lp + 1] - 1)
            d = G1.d[e]; c = G1.c[e]; v = G1.v[e]
            @simd for q in 1:L
                Pm[q, d, lp] += v * Ym[q, c]
            end
            cnt += L
        end
        addops!(ctr, cnt)
    end
    P
end

"""
    banded_intermediates(dtilde, dbar, plan) -> (X, Y, P)

The three intermediates of kernel (B), wrapped as `GroupBandedTensor`s, with modes in
the same order as the dense intermediates of the `@tensor` expression:
X[lp3,l3,k1,k2,j1], Y[lp2,k2,l1,l3,i1], P[lp1,k1,lp2,k2,l3,i1].
"""
function banded_intermediates(dtilde, dbar, plan::KronBandedPlan)
    G1, G2, G3 = plan.G1, plan.G2, plan.G3
    Ap = permutedims(dtilde, (4, 3, 1, 2)); Bp = permutedims(dbar, (4, 1, 2, 3))
    X = form_X(Bp, G3); Y = form_Y(Ap, G2); P = form_P(Y, G1)
    s, N1k, N2k = size(Bp, 1), size(Bp, 2), size(Bp, 3)
    r, N3l, N1l = size(Ap, 1), size(Ap, 2), size(Ap, 3)
    Xg = GroupBandedTensor((G3.nanchor, N3l, N1k, N2k, s),
                           ((:free, 5), (:free, 3), (:free, 4), (:offset, 2), (:anchor, 1)),
                           (0, 1, 0, 0, 0), (0, G3.off0, 0, 0, 0), X)
    Yg = GroupBandedTensor((G2.nanchor, N2k, N1l, N3l, r),
                           ((:free, 5), (:free, 4), (:offset, 2), (:anchor, 1), (:free, 3)),
                           (0, 1, 0, 0, 0), (0, G2.off0, 0, 0, 0), Y)
    Pg = GroupBandedTensor((G1.nanchor, N1k, G2.nanchor, N2k, N3l, r),
                           ((:free, 6), (:free, 5), (:offset, 4), (:anchor, 3), (:offset, 2), (:anchor, 1)),
                           (0, 1, 0, 3, 0, 0), (0, G1.off0, 0, G2.off0, 0, 0), P)
    Xg, Yg, Pg
end

# Final contraction over (k1, k2, l3). Calls `sink(lp1, lp2, lp3, outlp, scratch)` once per
# output point, where outlp[i1, j1] holds out[lp1,lp2,lp3,i1,j1].
function final_contract!(sink, P, X, plan::KronBandedPlan, scratch_init, ctr = nothing)
    G1, G2, G3 = plan.G1, plan.G2, plan.G3
    r, N3l = size(P, 1), size(P, 2)
    s, N1k, N2k = size(X, 1), size(X, 2), size(X, 3)
    N1lp, N2lp, N3lp = G1.nanchor, G2.nanchor, G3.nanchor
    o1, o2, o3 = G1.off0, G2.off0, G3.off0
    tchunks(N3lp, () -> (zeros(r, s), scratch_init())) do lp3s, (outlp, scr)
        cnt = 0
        @inbounds for lp3 in lp3s, lp2 in 1:N2lp, lp1 in 1:N1lp
            fill!(outlp, 0.0)
            for d3 in 1:G3.width
                l3 = lp3 + o3 + d3 - 1
                1 <= l3 <= N3l || continue
                for d2 in 1:G2.width
                    k2 = lp2 + o2 + d2 - 1
                    1 <= k2 <= N2k || continue
                    for d1 in 1:G1.width
                        k1 = lp1 + o1 + d1 - 1
                        1 <= k1 <= N1k || continue
                        for j1 in 1:s
                            x = X[j1, k1, k2, d3, lp3]
                            @simd for i1 in 1:r
                                outlp[i1, j1] += P[i1, l3, d2, lp2, d1, lp1] * x
                            end
                        end
                        cnt += r * s
                    end
                end
            end
            sink(lp1, lp2, lp3, outlp, scr)
        end
        addops!(ctr, cnt)
        scr
    end
end

"""In-place, accumulating (`output .+= ...`) banded version of `apply_tensor_kron_v_tenop!`."""
function apply_tensor_kron_v_banded!(output::AbstractArray{Float64,5}, dtilde, dbar, T1, T2, T3;
                                     plan::KronBandedPlan = KronBandedPlan(T1, T2, T3), counter = nothing)
    Ap = permutedims(dtilde, (4, 3, 1, 2)); Bp = permutedims(dbar, (4, 1, 2, 3))
    X = form_X(Bp, plan.G3, counter)
    Y = form_Y(Ap, plan.G2, counter)
    P = form_P(Y, plan.G1, counter)
    addmem!(counter, X); addmem!(counter, Y); addmem!(counter, P)
    Y = nothing
    r, s = size(dtilde, 4), size(dbar, 4)
    final_contract!(P, X, plan, () -> nothing, counter) do lp1, lp2, lp3, outlp, _
        @inbounds for j1 in 1:s, i1 in 1:r
            output[lp1, lp2, lp3, i1, j1] += outlp[i1, j1]
        end
    end
    output
end

# As `apply_tensor_kron_v_banded!`, but returns a new array of size (N1,N2,N3,r,s)
function apply_tensor_kron_v_banded(dtilde, dbar, T1, T2, T3; kwargs...)
    out = zeros(size(T1, 1), size(T2, 1), size(T3, 1), size(dtilde, 4), size(dbar, 4))
    apply_tensor_kron_v_banded!(out, dtilde, dbar, T1, T2, T3; kwargs...)
end

"""In-place, accumulating banded version of `apply_tensor_kron_vproj_tenop!`."""
function apply_tensor_kron_vproj_banded!(output::AbstractArray{Float64,3}, dtilde, dbar, T1, T2, T3;
                                         plan::KronBandedPlan = KronBandedPlan(T1, T2, T3), counter = nothing)
    Ap = permutedims(dtilde, (4, 3, 1, 2)); Bp = permutedims(dbar, (4, 1, 2, 3))
    X = form_X(Bp, plan.G3, counter)
    Y = form_Y(Ap, plan.G2, counter)
    P = form_P(Y, plan.G1, counter)
    addmem!(counter, X); addmem!(counter, Y); addmem!(counter, P)
    Y = nothing
    r, s = size(dtilde, 4), size(dbar, 4)
    @assert size(dtilde)[1:3] == (size(T1, 1), size(T2, 1), size(T3, 1))
    accs = final_contract!(P, X, plan, () -> zeros(r, r, s), counter) do lp1, lp2, lp3, outlp, acc
        @inbounds for j1 in 1:s, i1 in 1:r, ip1 in 1:r
            acc[ip1, i1, j1] += dtilde[lp1, lp2, lp3, ip1] * outlp[i1, j1]
        end
    end
    for acc in accs
        output .+= acc
    end
    output
end

# As `apply_tensor_kron_vproj_banded!`, but returns a new array of size (r,r,s)
function apply_tensor_kron_vproj_banded(dtilde, dbar, T1, T2, T3; kwargs...)
    r, s = size(dtilde, 4), size(dbar, 4)
    apply_tensor_kron_vproj_banded!(zeros(r, r, s), dtilde, dbar, T1, T2, T3; kwargs...)
end

# =====================================================================================
# Kernel (A): contraction order of procedure (A)
#   Y[i1,l3,d2,lp2,l1]     = Σ_l2 T2[lp2,l2,k2(d2)] dtilde[l1,l2,l3,i1]   (banded, as in (B))
#   X[j1,k1,k2,d3,lp3]     = Σ_k3 T3[lp3,l3(d3),k3] dbar[k1,k2,k3,j1]     (banded, as in (B))
#   W[i1,l1,j1,k1,lp2,lp3] = Σ_{k2,l3} Y X                                (dense: N⁴ r s)
#   out[lp1,lp2,lp3,i1,j1] = Σ_{l1,k1} T1[lp1,l1,k1] W[i1,l1,j1,k1,lp2,lp3]
# =====================================================================================

# W[:, :, :, :, lp2, lp3] = A Bᵀ with A[(i1,l1),q], B[(j1,k1),q] packed over the valid
# band pairs q = (d2, d3). One GEMM per (lp2, lp3); threads over (lp2, lp3) with BLAS on 1 thread.
function form_W(Y::Array{Float64,5}, X::Array{Float64,5}, plan::KronBandedPlan, ctr = nothing)
    G2, G3 = plan.G2, plan.G3
    r, N3l, w2, N2lp, N1l = size(Y)
    s, N1k, N2k, w3, N3lp = size(X)
    W = Array{Float64}(undef, r, N1l, s, N1k, N2lp, N3lp)
    Wm = reshape(W, r * N1l, s * N1k, N2lp * N3lp)
    nb = BLAS.get_num_threads(); BLAS.set_num_threads(1)
    try
        tchunks(N2lp * N3lp, () -> (zeros(r, N1l, w2 * w3), zeros(s, N1k, w2 * w3))) do lps, (A, B)
            @inbounds for lin in lps
                lp2 = (lin - 1) % N2lp + 1; lp3 = (lin - 1) ÷ N2lp + 1
                q = 0
                for d3 in 1:w3
                    l3 = lp3 + G3.off0 + d3 - 1; 1 <= l3 <= N3l || continue
                    for d2 in 1:w2
                        k2 = lp2 + G2.off0 + d2 - 1; 1 <= k2 <= N2k || continue
                        q += 1
                        @views A[:, :, q] .= Y[:, l3, d2, lp2, :]
                        @views B[:, :, q] .= X[:, :, k2, d3, lp3]
                    end
                end
                Am = reshape(A, r * N1l, :); Bm = reshape(B, s * N1k, :)
                mul!(view(Wm, :, :, lin), view(Am, :, 1:q), transpose(view(Bm, :, 1:q)))
                addops!(ctr, r * N1l * s * N1k * q)
            end
            nothing
        end
    finally
        BLAS.set_num_threads(nb)
    end
    W
end

"""
In-place, accumulating version of `apply_tensor_kron_v_tenop!` that follows the
contraction order of procedure (A): kernel (A). Stores the dense N⁴rs intermediate W.
"""
function apply_tensor_kron_v_lstep1!(output::AbstractArray{Float64,5}, dtilde, dbar, T1, T2, T3;
                                     plan::KronBandedPlan = KronBandedPlan(T1, T2, T3), counter = nothing)
    Ap = permutedims(dtilde, (4, 3, 1, 2)); Bp = permutedims(dbar, (4, 1, 2, 3))
    X = form_X(Bp, plan.G3, counter)
    Y = form_Y(Ap, plan.G2, counter)
    W = form_W(Y, X, plan, counter)
    addmem!(counter, X); addmem!(counter, Y); addmem!(counter, W)
    X = Y = nothing
    ET1 = band_entries(T1)                 # T1[lp1, l1, k1]
    LP1, L1, K1 = ET1.idx; V1 = ET1.v
    r, N1l, s, N1k, N2lp, N3lp = size(W)
    N1lp = ET1.dims[1]
    tchunks(N2lp * N3lp, () -> zeros(r, s, N1lp)) do lps, acc
        @inbounds for lin in lps
            lp2 = (lin - 1) % N2lp + 1; lp3 = (lin - 1) ÷ N2lp + 1
            fill!(acc, 0.0)
            for e in eachindex(V1)
                lp1 = LP1[e]; l1 = L1[e]; k1 = K1[e]; v = V1[e]
                for j1 in 1:s
                    @simd for i1 in 1:r
                        acc[i1, j1, lp1] += v * W[i1, l1, j1, k1, lp2, lp3]
                    end
                end
            end
            addops!(counter, length(V1) * r * s)
            for j1 in 1:s, i1 in 1:r, lp1 in 1:N1lp
                output[lp1, lp2, lp3, i1, j1] += acc[i1, j1, lp1]
            end
        end
        nothing
    end
    output
end

# As `apply_tensor_kron_v_lstep1!`, but returns a new array of size (N1,N2,N3,r,s)
function apply_tensor_kron_v_lstep1(dtilde, dbar, T1, T2, T3; kwargs...)
    out = zeros(size(T1, 1), size(T2, 1), size(T3, 1), size(dtilde, 4), size(dbar, 4))
    apply_tensor_kron_v_lstep1!(out, dtilde, dbar, T1, T2, T3; kwargs...)
end

# =====================================================================================
# Kernel (C): fused local patches
# =====================================================================================

"""Pre-processed tensors (T1, T2, T3) for kernel (C), stored as dense w×w blocks for each index ℓ' (see `reanchor`)."""
struct FusedPlan
    G :: NTuple{3,GroupBandedTensor{Float64,3,3}}   # T_d re-anchored at mode 1: data[a(l), b(k), lp]
end
FusedPlan(T1, T2, T3) = FusedPlan(map(T -> reanchor(band_entries(T)), (T1, T2, T3)))

# Calls sink(lp1,lp2,lp3,outlp,scratch) for every output point (same contract as final_contract!).
function fused_contract!(sink, dtilde, dbar, fp::FusedPlan, scratch_init)
    G1, G2, G3 = fp.G
    ol = (G1.off0[2], G2.off0[2], G3.off0[2]); ok = (G1.off0[3], G2.off0[3], G3.off0[3])
    Wl = (size(G1.data, 1), size(G2.data, 1), size(G3.data, 1))
    Wk = (size(G1.data, 2), size(G2.data, 2), size(G3.data, 2))
    N1lp, N2lp, N3lp = size(G1.data, 3), size(G2.data, 3), size(G3.data, 3)
    Ap = permutedims(dtilde, (4, 1, 2, 3))   # Ap[i1, l1, l2, l3]
    Bp = permutedims(dbar, (4, 1, 2, 3))   # Bp[j1, k1, k2, k3]
    r, N1l, N2l, N3l = size(Ap)
    s, N1k, N2k, N3k = size(Bp)
    g1, g2, g3 = G1.data, G2.data, G3.data
    init = () -> (zeros(s, N1k, Wk[2], Wl[3]),   # Z3[j1, k1, b2, a3]
                  zeros(s, N1k, Wl[2], Wl[3]),   # Z2[j1, k1, a2, a3]
                  zeros(s, Wl[1], Wl[2], Wl[3]), # Z1[j1, a1, a2, a3]
                  zeros(r, s), scratch_init())
    tchunks(N2lp * N3lp, init) do lps, (Z3, Z2, Z1, outlp, scr)
        @inbounds for lin in lps
            lp2 = (lin - 1) % N2lp + 1; lp3 = (lin - 1) ÷ N2lp + 1
            # Z3 = G3(lp3) applied along k3, on the k2-window of lp2, for all k1
            fill!(Z3, 0.0)
            for a3 in 1:Wl[3], b3 in 1:Wk[3]
                g = g3[a3, b3, lp3]; iszero(g) && continue
                k3 = lp3 + ok[3] + b3 - 1
                for b2 in 1:Wk[2]
                    k2 = lp2 + ok[2] + b2 - 1
                    1 <= k2 <= N2k || continue
                    for k1 in 1:N1k
                        @simd for j1 in 1:s
                            Z3[j1, k1, b2, a3] += g * Bp[j1, k1, k2, k3]
                        end
                    end
                end
            end
            # Z2 = G2(lp2) applied along k2
            fill!(Z2, 0.0)
            for a3 in 1:Wl[3], a2 in 1:Wl[2], b2 in 1:Wk[2]
                g = g2[a2, b2, lp2]; iszero(g) && continue
                for k1 in 1:N1k
                    @simd for j1 in 1:s
                        Z2[j1, k1, a2, a3] += g * Z3[j1, k1, b2, a3]
                    end
                end
            end
            for lp1 in 1:N1lp
                # Z1 = G1(lp1) applied along k1 (window of lp1)
                fill!(Z1, 0.0)
                for a3 in 1:Wl[3], a2 in 1:Wl[2], a1 in 1:Wl[1], b1 in 1:Wk[1]
                    g = g1[a1, b1, lp1]; iszero(g) && continue
                    k1 = lp1 + ok[1] + b1 - 1
                    @simd for j1 in 1:s
                        Z1[j1, a1, a2, a3] += g * Z2[j1, k1, a2, a3]
                    end
                end
                # outlp[i1, j1] = Σ_l dtilde[l, i1] Z1[j1, l] over the l-window
                fill!(outlp, 0.0)
                for a3 in 1:Wl[3]
                    l3 = lp3 + ol[3] + a3 - 1; 1 <= l3 <= N3l || continue
                    for a2 in 1:Wl[2]
                        l2 = lp2 + ol[2] + a2 - 1; 1 <= l2 <= N2l || continue
                        for a1 in 1:Wl[1]
                            l1 = lp1 + ol[1] + a1 - 1; 1 <= l1 <= N1l || continue
                            for j1 in 1:s
                                z = Z1[j1, a1, a2, a3]
                                @simd for i1 in 1:r
                                    outlp[i1, j1] += Ap[i1, l1, l2, l3] * z
                                end
                            end
                        end
                    end
                end
                sink(lp1, lp2, lp3, outlp, scr)
            end
        end
        scr
    end
end

"""In-place, accumulating version of `apply_tensor_kron_v_tenop!` with kernel (C)."""
function apply_tensor_kron_v_fused!(output::AbstractArray{Float64,5}, dtilde, dbar, T1, T2, T3;
                                    plan::FusedPlan = FusedPlan(T1, T2, T3))
    r, s = size(dtilde, 4), size(dbar, 4)
    fused_contract!(dtilde, dbar, plan, () -> nothing) do lp1, lp2, lp3, outlp, _
        @inbounds for j1 in 1:s, i1 in 1:r
            output[lp1, lp2, lp3, i1, j1] += outlp[i1, j1]
        end
    end
    output
end

# As `apply_tensor_kron_v_fused!`, but returns a new array of size (N1,N2,N3,r,s)
function apply_tensor_kron_v_fused(dtilde, dbar, T1, T2, T3; kwargs...)
    out = zeros(size(T1, 1), size(T2, 1), size(T3, 1), size(dtilde, 4), size(dbar, 4))
    apply_tensor_kron_v_fused!(out, dtilde, dbar, T1, T2, T3; kwargs...)
end

"""In-place, accumulating version of `apply_tensor_kron_vproj_tenop!` with kernel (C)."""
function apply_tensor_kron_vproj_fused!(output::AbstractArray{Float64,3}, dtilde, dbar, T1, T2, T3;
                                        plan::FusedPlan = FusedPlan(T1, T2, T3))
    r, s = size(dtilde, 4), size(dbar, 4)
    accs = fused_contract!(dtilde, dbar, plan, () -> zeros(r, r, s)) do lp1, lp2, lp3, outlp, acc
        @inbounds for j1 in 1:s, i1 in 1:r, ip1 in 1:r
            acc[ip1, i1, j1] += dtilde[lp1, lp2, lp3, ip1] * outlp[i1, j1]
        end
    end
    for acc in accs
        output .+= acc
    end
    output
end

# As `apply_tensor_kron_vproj_fused!`, but returns a new array of size (r,r,s)
function apply_tensor_kron_vproj_fused(dtilde, dbar, T1, T2, T3; kwargs...)
    r, s = size(dtilde, 4), size(dbar, 4)
    apply_tensor_kron_vproj_fused!(zeros(r, r, s), dtilde, dbar, T1, T2, T3; kwargs...)
end

end # module
