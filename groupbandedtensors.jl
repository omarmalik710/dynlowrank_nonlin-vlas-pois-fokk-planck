"""
    GroupBandedTensors

Prototype of N-mode "group-banded" tensors and banded kernels for

    v:     out[k1,k2,k3,i,j] = Σ T1[k1,m1,l1] T2[k2,m2,l2] T3[k3,m3,l3] cMu[m1,m2,m3,i] cNu[l1,l2,l3,j]
    vproj: out[ip,i,j]       = Σ cMu[k1,k2,k3,ip] * (v-term)[k1,k2,k3,i,j]

where T1, T2, T3 are 3-mode banded Galerkin tensors (BSplineKit `BandedTensor3D`, or
`PermutedDimsArray`s of them).

A tensor is *group-banded* when its modes are split into
  * band groups: sets of modes that are mutually banded. One mode is the anchor; every
    other mode `o` in the group satisfies `idx(o) = idx(anchor) + off0[o] + d - 1` with
    `d ∈ 1:width`.
  * free modes, which are dense.
The data is a dense array that holds, per band group, one anchor axis plus one *offset*
axis per non-anchor mode, next to the free axes. `BandedTensor3D` is the special case with
a single group of three modes.

Three kernels are provided:
  (A) `apply_tensor_kron_v_lstep1!`. The contraction order of eq. (colltermLstep1) in
      the notes: the banded X and Y of (B), then a dense N⁴rs intermediate
      W = Σ_{l2,m3} Y X (the band structure is lost here), then T1 applied to W.
  (B) `apply_tensor_kron_v_banded!` / `_vproj_banded!`. The contraction order of
      eq. (colltermLstep2): group-banded intermediates X (1 group), Y (1 group) and P (2 groups).
  (C) `apply_tensor_kron_v_fused!` / `_vproj_fused!`. These work matrix-free on local
      w³ patches, reusing partial products per (k2,k3), and store no large intermediates.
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

Base.size(A::GroupBandedTensor) = A.dims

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
    for l in 1:N3
        inds = band_indices(T, l)
        S = parent(T[:, :, l])
        for (jj, m) in enumerate(inds), (ii, k) in enumerate(inds)
            (1 <= k <= N1 && 1 <= m <= N2) || continue
            v = S[ii, jj]
            iszero(v) && continue
            push!(I, k); push!(J, m); push!(K, l); push!(V, v)
        end
    end
    BandEntries((N1, N2, N3), (I, J, K), V)
end

function band_entries(T::PermutedDimsArray{<:Any,3,perm,iperm,<:BandedTensor3D}) where {perm,iperm}
    E = band_entries(parent(T))
    BandEntries(size(T), ntuple(n -> E.idx[perm[n]], 3), E.v)
end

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
`(d2, d3, k1)`. This gives the slices `T[k1, :, :]` as dense `w×w` blocks, which the fused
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
OpCounter() = OpCounter(Threads.Atomic{Int}(0), Threads.Atomic{Int}(0))
addops!(::Nothing, n) = nothing
addops!(c::OpCounter, n) = (Threads.atomic_add!(c.madds, Int(n)); nothing)
addmem!(::Nothing, A) = nothing
addmem!(c::OpCounter, A) = (Threads.atomic_add!(c.entries, length(A)); nothing)

# =====================================================================================
# Threading helper: split 1:n into chunks; each task gets its own scratch from `init`.
# =====================================================================================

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
    G1 :: AnchoredEntries   # T1[k1,m1,l1]: anchor k1, offset l1, contract m1
    G2 :: AnchoredEntries   # T2[k2,m2,l2]: anchor k2, offset l2, contract m2
    G3 :: AnchoredEntries   # T3[k3,m3,l3]: anchor k3, offset m3, contract l3
    dimsT :: NTuple{3,Dims{3}}
end

KronBandedPlan(T1, T2, T3) =
    KronBandedPlan(anchor_entries(band_entries(T1), 3, 2),
                   anchor_entries(band_entries(T2), 3, 2),
                   anchor_entries(band_entries(T3), 2, 3),
                   (size(T1), size(T2), size(T3)))

# X[j, l1, l2, d3, k3] = Σ_l3 T3[k3, m3(d3), l3] cNu[l1, l2, l3, j]
function form_X(Bp::Array{Float64,4}, G3::AnchoredEntries, ctr = nothing)
    s, N1l, N2l, N3l = size(Bp)
    L = s * N1l * N2l
    X = zeros(s, N1l, N2l, G3.width, G3.nanchor)
    Xm = reshape(X, L, G3.width, G3.nanchor)
    Bm = reshape(Bp, L, N3l)
    tchunks(G3.nanchor, () -> nothing) do ks, _
        cnt = 0
        @inbounds for k in ks, e in G3.ptr[k]:(G3.ptr[k + 1] - 1)
            d = G3.d[e]; c = G3.c[e]; v = G3.v[e]
            @simd for q in 1:L
                Xm[q, d, k] += v * Bm[q, c]
            end
            cnt += L
        end
        addops!(ctr, cnt)
    end
    X
end

# Y[i, m3, d2, k2, m1] = Σ_m2 T2[k2, m2, l2(d2)] cMu[m1, m2, m3, i]
function form_Y(Ap::Array{Float64,4}, G2::AnchoredEntries, ctr = nothing)
    r, N3m, N1m, N2m = size(Ap)          # Ap[i, m3, m1, m2]
    L = r * N3m
    Y = zeros(r, N3m, G2.width, G2.nanchor, N1m)
    Ym = reshape(Y, L, G2.width, G2.nanchor, N1m)
    Am = reshape(Ap, L, N1m, N2m)
    tchunks(G2.nanchor, () -> nothing) do ks, _
        cnt = 0
        @inbounds for k in ks, e in G2.ptr[k]:(G2.ptr[k + 1] - 1)
            d = G2.d[e]; c = G2.c[e]; v = G2.v[e]
            for m1 in 1:N1m
                @simd for q in 1:L
                    Ym[q, d, k, m1] += v * Am[q, m1, c]
                end
            end
            cnt += L * N1m
        end
        addops!(ctr, cnt)
    end
    Y
end

# P[i, m3, d2, k2, d1, k1] = Σ_m1 T1[k1, m1, l1(d1)] Y[i, m3, d2, k2, m1]
function form_P(Y::Array{Float64,5}, G1::AnchoredEntries, ctr = nothing)
    r, N3m, w2, K2, N1m = size(Y)
    L = r * N3m * w2 * K2
    P = zeros(r, N3m, w2, K2, G1.width, G1.nanchor)
    Pm = reshape(P, L, G1.width, G1.nanchor)
    Ym = reshape(Y, L, N1m)
    tchunks(G1.nanchor, () -> nothing) do ks, _
        cnt = 0
        @inbounds for k in ks, e in G1.ptr[k]:(G1.ptr[k + 1] - 1)
            d = G1.d[e]; c = G1.c[e]; v = G1.v[e]
            @simd for q in 1:L
                Pm[q, d, k] += v * Ym[q, c]
            end
            cnt += L
        end
        addops!(ctr, cnt)
    end
    P
end

"""
    banded_intermediates(cMu, cNu, plan) -> (X, Y, P)

The three intermediates of kernel (B), wrapped as `GroupBandedTensor`s, with modes in
the same order as the dense intermediates of the `@tensor` expression:
X[k3,m3,l1,l2,j], Y[k2,l2,m1,m3,i], P[k1,l1,k2,l2,m3,i].
"""
function banded_intermediates(cMu, cNu, plan::KronBandedPlan)
    G1, G2, G3 = plan.G1, plan.G2, plan.G3
    Ap = permutedims(cMu, (4, 3, 1, 2)); Bp = permutedims(cNu, (4, 1, 2, 3))
    X = form_X(Bp, G3); Y = form_Y(Ap, G2); P = form_P(Y, G1)
    s, N1l, N2l = size(Bp, 1), size(Bp, 2), size(Bp, 3)
    r, N3m, N1m = size(Ap, 1), size(Ap, 2), size(Ap, 3)
    Xg = GroupBandedTensor((G3.nanchor, N3m, N1l, N2l, s),
                           ((:free, 5), (:free, 3), (:free, 4), (:offset, 2), (:anchor, 1)),
                           (0, 1, 0, 0, 0), (0, G3.off0, 0, 0, 0), X)
    Yg = GroupBandedTensor((G2.nanchor, N2l, N1m, N3m, r),
                           ((:free, 5), (:free, 4), (:offset, 2), (:anchor, 1), (:free, 3)),
                           (0, 1, 0, 0, 0), (0, G2.off0, 0, 0, 0), Y)
    Pg = GroupBandedTensor((G1.nanchor, N1l, G2.nanchor, N2l, N3m, r),
                           ((:free, 6), (:free, 5), (:offset, 4), (:anchor, 3), (:offset, 2), (:anchor, 1)),
                           (0, 1, 0, 3, 0, 0), (0, G1.off0, 0, G2.off0, 0, 0), P)
    Xg, Yg, Pg
end

# Final contraction over (l1, l2, m3). Calls `sink(k1, k2, k3, outk, scratch)` once per
# output point, where outk[i, j] holds out[k1,k2,k3,i,j].
function final_contract!(sink, P, X, plan::KronBandedPlan, scratch_init, ctr = nothing)
    G1, G2, G3 = plan.G1, plan.G2, plan.G3
    r, N3m = size(P, 1), size(P, 2)
    s, N1l, N2l = size(X, 1), size(X, 2), size(X, 3)
    K1, K2, K3 = G1.nanchor, G2.nanchor, G3.nanchor
    o1, o2, o3 = G1.off0, G2.off0, G3.off0
    tchunks(K3, () -> (zeros(r, s), scratch_init())) do k3s, (outk, scr)
        cnt = 0
        @inbounds for k3 in k3s, k2 in 1:K2, k1 in 1:K1
            fill!(outk, 0.0)
            for d3 in 1:G3.width
                m3 = k3 + o3 + d3 - 1
                1 <= m3 <= N3m || continue
                for d2 in 1:G2.width
                    l2 = k2 + o2 + d2 - 1
                    1 <= l2 <= N2l || continue
                    for d1 in 1:G1.width
                        l1 = k1 + o1 + d1 - 1
                        1 <= l1 <= N1l || continue
                        for j in 1:s
                            x = X[j, l1, l2, d3, k3]
                            @simd for i in 1:r
                                outk[i, j] += P[i, m3, d2, k2, d1, k1] * x
                            end
                        end
                        cnt += r * s
                    end
                end
            end
            sink(k1, k2, k3, outk, scr)
        end
        addops!(ctr, cnt)
        scr
    end
end

"""In-place, accumulating (`output .+= ...`) banded version of `apply_tensor_kron_v_tenop!`."""
function apply_tensor_kron_v_banded!(output::AbstractArray{Float64,5}, cMu, cNu, T1, T2, T3;
                                     plan::KronBandedPlan = KronBandedPlan(T1, T2, T3), counter = nothing)
    Ap = permutedims(cMu, (4, 3, 1, 2)); Bp = permutedims(cNu, (4, 1, 2, 3))
    X = form_X(Bp, plan.G3, counter)
    Y = form_Y(Ap, plan.G2, counter)
    P = form_P(Y, plan.G1, counter)
    addmem!(counter, X); addmem!(counter, Y); addmem!(counter, P)
    Y = nothing
    r, s = size(cMu, 4), size(cNu, 4)
    final_contract!(P, X, plan, () -> nothing, counter) do k1, k2, k3, outk, _
        @inbounds for j in 1:s, i in 1:r
            output[k1, k2, k3, i, j] += outk[i, j]
        end
    end
    output
end

function apply_tensor_kron_v_banded(cMu, cNu, T1, T2, T3; kwargs...)
    out = zeros(size(T1, 1), size(T2, 1), size(T3, 1), size(cMu, 4), size(cNu, 4))
    apply_tensor_kron_v_banded!(out, cMu, cNu, T1, T2, T3; kwargs...)
end

"""In-place, accumulating banded version of `apply_tensor_kron_vproj_tenop!`."""
function apply_tensor_kron_vproj_banded!(output::AbstractArray{Float64,3}, cMu, cNu, T1, T2, T3;
                                         plan::KronBandedPlan = KronBandedPlan(T1, T2, T3), counter = nothing)
    Ap = permutedims(cMu, (4, 3, 1, 2)); Bp = permutedims(cNu, (4, 1, 2, 3))
    X = form_X(Bp, plan.G3, counter)
    Y = form_Y(Ap, plan.G2, counter)
    P = form_P(Y, plan.G1, counter)
    addmem!(counter, X); addmem!(counter, Y); addmem!(counter, P)
    Y = nothing
    r, s = size(cMu, 4), size(cNu, 4)
    @assert size(cMu)[1:3] == (size(T1, 1), size(T2, 1), size(T3, 1))
    accs = final_contract!(P, X, plan, () -> zeros(r, r, s), counter) do k1, k2, k3, outk, acc
        @inbounds for j in 1:s, i in 1:r, ip in 1:r
            acc[ip, i, j] += cMu[k1, k2, k3, ip] * outk[i, j]
        end
    end
    for acc in accs
        output .+= acc
    end
    output
end

function apply_tensor_kron_vproj_banded(cMu, cNu, T1, T2, T3; kwargs...)
    r, s = size(cMu, 4), size(cNu, 4)
    apply_tensor_kron_vproj_banded!(zeros(r, r, s), cMu, cNu, T1, T2, T3; kwargs...)
end

# =====================================================================================
# Kernel (A): contraction order of eq. (colltermLstep1)
#   Y[i,m3,d2,k2,m1]   = Σ_m2 T2[k2,m2,l2(d2)] cMu[m1,m2,m3,i]       (banded, as in (B))
#   X[j,l1,l2,d3,k3]   = Σ_l3 T3[k3,m3(d3),l3] cNu[l1,l2,l3,j]       (banded, as in (B))
#   W[i,m1,j,l1,k2,k3] = Σ_{l2,m3} Y X                               (dense: N⁴ r s)
#   out[k1,k2,k3,i,j]  = Σ_{m1,l1} T1[k1,m1,l1] W[i,m1,j,l1,k2,k3]
# =====================================================================================

# W[:, :, :, :, k2, k3] = A Bᵀ with A[(i,m1),q], B[(j,l1),q] packed over the valid
# band pairs q = (d2, d3). One GEMM per (k2, k3); threads over (k2, k3) with BLAS on 1 thread.
function form_W(Y::Array{Float64,5}, X::Array{Float64,5}, plan::KronBandedPlan, ctr = nothing)
    G2, G3 = plan.G2, plan.G3
    r, N3m, w2, K2, N1m = size(Y)
    s, N1l, N2l, w3, K3 = size(X)
    W = Array{Float64}(undef, r, N1m, s, N1l, K2, K3)
    Wm = reshape(W, r * N1m, s * N1l, K2 * K3)
    nb = BLAS.get_num_threads(); BLAS.set_num_threads(1)
    try
        tchunks(K2 * K3, () -> (zeros(r, N1m, w2 * w3), zeros(s, N1l, w2 * w3))) do kk, (A, B)
            @inbounds for lin in kk
                k2 = (lin - 1) % K2 + 1; k3 = (lin - 1) ÷ K2 + 1
                q = 0
                for d3 in 1:w3
                    m3 = k3 + G3.off0 + d3 - 1; 1 <= m3 <= N3m || continue
                    for d2 in 1:w2
                        l2 = k2 + G2.off0 + d2 - 1; 1 <= l2 <= N2l || continue
                        q += 1
                        @views A[:, :, q] .= Y[:, m3, d2, k2, :]
                        @views B[:, :, q] .= X[:, :, l2, d3, k3]
                    end
                end
                Am = reshape(A, r * N1m, :); Bm = reshape(B, s * N1l, :)
                mul!(view(Wm, :, :, lin), view(Am, :, 1:q), transpose(view(Bm, :, 1:q)))
                addops!(ctr, r * N1m * s * N1l * q)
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
contraction order of eq. (colltermLstep1): kernel (A). Stores the dense N⁴rs intermediate W.
"""
function apply_tensor_kron_v_lstep1!(output::AbstractArray{Float64,5}, cMu, cNu, T1, T2, T3;
                                     plan::KronBandedPlan = KronBandedPlan(T1, T2, T3), counter = nothing)
    Ap = permutedims(cMu, (4, 3, 1, 2)); Bp = permutedims(cNu, (4, 1, 2, 3))
    X = form_X(Bp, plan.G3, counter)
    Y = form_Y(Ap, plan.G2, counter)
    W = form_W(Y, X, plan, counter)
    addmem!(counter, X); addmem!(counter, Y); addmem!(counter, W)
    X = Y = nothing
    E1 = band_entries(T1)                 # T1[k1, m1, l1]
    I1, M1, L1 = E1.idx; V1 = E1.v
    r, N1m, s, N1l, K2, K3 = size(W)
    K1 = E1.dims[1]
    tchunks(K2 * K3, () -> zeros(r, s, K1)) do kk, acc
        @inbounds for lin in kk
            k2 = (lin - 1) % K2 + 1; k3 = (lin - 1) ÷ K2 + 1
            fill!(acc, 0.0)
            for e in eachindex(V1)
                k1 = I1[e]; m1 = M1[e]; l1 = L1[e]; v = V1[e]
                for j in 1:s
                    @simd for i in 1:r
                        acc[i, j, k1] += v * W[i, m1, j, l1, k2, k3]
                    end
                end
            end
            addops!(counter, length(V1) * r * s)
            for j in 1:s, i in 1:r, k1 in 1:K1
                output[k1, k2, k3, i, j] += acc[i, j, k1]
            end
        end
        nothing
    end
    output
end

function apply_tensor_kron_v_lstep1(cMu, cNu, T1, T2, T3; kwargs...)
    out = zeros(size(T1, 1), size(T2, 1), size(T3, 1), size(cMu, 4), size(cNu, 4))
    apply_tensor_kron_v_lstep1!(out, cMu, cNu, T1, T2, T3; kwargs...)
end

# =====================================================================================
# Kernel (C): fused local patches
# =====================================================================================

struct FusedPlan
    G :: NTuple{3,GroupBandedTensor{Float64,3,3}}   # T_d re-anchored at mode 1: data[a(m), b(l), k]
end
FusedPlan(T1, T2, T3) = FusedPlan(map(T -> reanchor(band_entries(T)), (T1, T2, T3)))

# Calls sink(k1,k2,k3,outk,scratch) for every output point (same contract as final_contract!).
function fused_contract!(sink, cMu, cNu, fp::FusedPlan, scratch_init)
    G1, G2, G3 = fp.G
    om = (G1.off0[2], G2.off0[2], G3.off0[2]); ol = (G1.off0[3], G2.off0[3], G3.off0[3])
    Wm = (size(G1.data, 1), size(G2.data, 1), size(G3.data, 1))
    Wl = (size(G1.data, 2), size(G2.data, 2), size(G3.data, 2))
    K1, K2, K3 = size(G1.data, 3), size(G2.data, 3), size(G3.data, 3)
    Ap = permutedims(cMu, (4, 1, 2, 3))   # Ap[i, m1, m2, m3]
    Bp = permutedims(cNu, (4, 1, 2, 3))   # Bp[j, l1, l2, l3]
    r, N1m, N2m, N3m = size(Ap)
    s, N1l, N2l, N3l = size(Bp)
    g1, g2, g3 = G1.data, G2.data, G3.data
    init = () -> (zeros(s, N1l, Wl[2], Wm[3]),   # Z3[j, l1, b2, a3]
                  zeros(s, N1l, Wm[2], Wm[3]),   # Z2[j, l1, a2, a3]
                  zeros(s, Wm[1], Wm[2], Wm[3]), # Z1[j, a1, a2, a3]
                  zeros(r, s), scratch_init())
    tchunks(K2 * K3, init) do kk, (Z3, Z2, Z1, outk, scr)
        @inbounds for lin in kk
            k2 = (lin - 1) % K2 + 1; k3 = (lin - 1) ÷ K2 + 1
            # Z3 = G3(k3) applied along l3, on the l2-window of k2, for all l1
            fill!(Z3, 0.0)
            for a3 in 1:Wm[3], b3 in 1:Wl[3]
                g = g3[a3, b3, k3]; iszero(g) && continue
                l3 = k3 + ol[3] + b3 - 1
                for b2 in 1:Wl[2]
                    l2 = k2 + ol[2] + b2 - 1
                    1 <= l2 <= N2l || continue
                    for l1 in 1:N1l
                        @simd for j in 1:s
                            Z3[j, l1, b2, a3] += g * Bp[j, l1, l2, l3]
                        end
                    end
                end
            end
            # Z2 = G2(k2) applied along l2
            fill!(Z2, 0.0)
            for a3 in 1:Wm[3], a2 in 1:Wm[2], b2 in 1:Wl[2]
                g = g2[a2, b2, k2]; iszero(g) && continue
                for l1 in 1:N1l
                    @simd for j in 1:s
                        Z2[j, l1, a2, a3] += g * Z3[j, l1, b2, a3]
                    end
                end
            end
            for k1 in 1:K1
                # Z1 = G1(k1) applied along l1 (window of k1)
                fill!(Z1, 0.0)
                for a3 in 1:Wm[3], a2 in 1:Wm[2], a1 in 1:Wm[1], b1 in 1:Wl[1]
                    g = g1[a1, b1, k1]; iszero(g) && continue
                    l1 = k1 + ol[1] + b1 - 1
                    @simd for j in 1:s
                        Z1[j, a1, a2, a3] += g * Z2[j, l1, a2, a3]
                    end
                end
                # outk[i, j] = Σ_m cMu[m, i] Z1[j, m] over the m-window
                fill!(outk, 0.0)
                for a3 in 1:Wm[3]
                    m3 = k3 + om[3] + a3 - 1; 1 <= m3 <= N3m || continue
                    for a2 in 1:Wm[2]
                        m2 = k2 + om[2] + a2 - 1; 1 <= m2 <= N2m || continue
                        for a1 in 1:Wm[1]
                            m1 = k1 + om[1] + a1 - 1; 1 <= m1 <= N1m || continue
                            for j in 1:s
                                z = Z1[j, a1, a2, a3]
                                @simd for i in 1:r
                                    outk[i, j] += Ap[i, m1, m2, m3] * z
                                end
                            end
                        end
                    end
                end
                sink(k1, k2, k3, outk, scr)
            end
        end
        scr
    end
end

function apply_tensor_kron_v_fused!(output::AbstractArray{Float64,5}, cMu, cNu, T1, T2, T3;
                                    plan::FusedPlan = FusedPlan(T1, T2, T3))
    r, s = size(cMu, 4), size(cNu, 4)
    fused_contract!(cMu, cNu, plan, () -> nothing) do k1, k2, k3, outk, _
        @inbounds for j in 1:s, i in 1:r
            output[k1, k2, k3, i, j] += outk[i, j]
        end
    end
    output
end

function apply_tensor_kron_v_fused(cMu, cNu, T1, T2, T3; kwargs...)
    out = zeros(size(T1, 1), size(T2, 1), size(T3, 1), size(cMu, 4), size(cNu, 4))
    apply_tensor_kron_v_fused!(out, cMu, cNu, T1, T2, T3; kwargs...)
end

function apply_tensor_kron_vproj_fused!(output::AbstractArray{Float64,3}, cMu, cNu, T1, T2, T3;
                                        plan::FusedPlan = FusedPlan(T1, T2, T3))
    r, s = size(cMu, 4), size(cNu, 4)
    accs = fused_contract!(cMu, cNu, plan, () -> zeros(r, r, s)) do k1, k2, k3, outk, acc
        @inbounds for j in 1:s, i in 1:r, ip in 1:r
            acc[ip, i, j] += cMu[k1, k2, k3, ip] * outk[i, j]
        end
    end
    for acc in accs
        output .+= acc
    end
    output
end

function apply_tensor_kron_vproj_fused(cMu, cNu, T1, T2, T3; kwargs...)
    r, s = size(cMu, 4), size(cNu, 4)
    apply_tensor_kron_vproj_fused!(zeros(r, r, s), cMu, cNu, T1, T2, T3; kwargs...)
end

end # module
