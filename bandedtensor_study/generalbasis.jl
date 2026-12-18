# Procedures (A) = eq:colltermLstep1 and (B) = eq:colltermLstep2 for a general (dense)
# Galerkin basis: T1, T2, T3 are dense Arrays, no band structure is used.
#   out[lp1,lp2,lp3,i,j] += Σ T1[lp1,l1,k1] T2[lp2,l2,k2] T3[lp3,l3,k3] dtilde[l1,l2,l3,i] dbar[k1,k2,k3,j]
# (notation of the paper: lp = ℓ', l = ℓ, k = k, dtilde = d̃, dbar = d̄, out = d; the ranks are i = i1 and j = j1).

"""
(B), general basis. Same grouping as the banded kernel (B):
  X[j,k1,k2,l3,lp3]     = Σ_k3 T3 dbar        N⁴s storage, N⁵s ops
  Y[i,l3,k2,lp2,l1]     = Σ_l2 T2 dtilde      N⁴r storage, N⁵r ops
  P[i,l3,k2,lp2,k1,lp1] = Σ_l1 T1 Y           N⁵r storage, N⁶r ops
  out                   = Σ_{k1,k2,l3} P X    N⁶rs ops
"""
function lstep2_general!(out, dtilde, dbar, T1, T2, T3; counter = nothing)
    ops = GroupBandedTensors.addops!; mem = GroupBandedTensors.addmem!
    @tensor X[j, k1, k2, l3, lp3] := T3[lp3, l3, k3] * dbar[k1, k2, k3, j]
    ops(counter, length(X) * size(T3, 3)); mem(counter, X)
    @tensor Y[i, l3, k2, lp2, l1] := T2[lp2, l2, k2] * dtilde[l1, l2, l3, i]
    ops(counter, length(Y) * size(T2, 2)); mem(counter, Y)
    @tensor P[i, l3, k2, lp2, k1, lp1] := T1[lp1, l1, k1] * Y[i, l3, k2, lp2, l1]
    ops(counter, length(P) * size(T1, 2)); mem(counter, P)
    Y = nothing
    @tensor out[lp1, lp2, lp3, i, j] += P[i, l3, k2, lp2, k1, lp1] * X[j, k1, k2, l3, lp3]
    ops(counter, length(out) * size(X, 2) * size(X, 3) * size(X, 4))
    out
end

"""
(A), general basis, with the inner products over l2 and k3 evaluated slice-wise in (lp2, lp3):
  for lp2:  U[(l1,i),(k2,l3)] = Σ_l2 dtilde T2[lp2,:,:]   N³r storage
    for lp3:  V[(k1,j),(k2,l3)] = Σ_k3 dbar T3[lp3,:,:]   N³s storage
             W[(l1,i),(k1,j),lp2,lp3] = U Vᵀ              N⁴rs storage (full W), N⁶rs ops
  out[lp1,lp2,lp3,i,j] = Σ_{l1,k1} T1[lp1,l1,k1] W        N⁵rs ops
"""
function lstep1_general!(out, dtilde, dbar, T1, T2, T3; counter = nothing)
    ops = GroupBandedTensors.addops!; mem = GroupBandedTensors.addmem!
    N1l, N2l, N3l, r = size(dtilde); N1k, N2k, N3k, s = size(dbar)
    N1lp, N2lp, N3lp = size(T1, 1), size(T2, 1), size(T3, 1)
    Am = reshape(permutedims(dtilde, (1, 4, 3, 2)), N1l * r * N3l, N2l)   # [(l1,i,l3), l2]
    Bm = reshape(permutedims(dbar, (1, 4, 2, 3)), N1k * s * N2k, N3k)   # [(k1,j,k2), k3]
    W = Array{Float64}(undef, N1l * r, N1k * s, N2lp, N3lp)
    Uk = Array{Float64}(undef, N1l * r * N3l, N2k)      # [(l1,i,l3), k2]
    Ut = Array{Float64}(undef, N1l * r, N2k, N3l)       # [(l1,i), k2, l3]
    Vk = Array{Float64}(undef, N1k * s * N2k, N3l)      # [(k1,j,k2), l3]
    mem(counter, W); mem(counter, Ut); mem(counter, Vk)  # W, one U slice, one V slice
    for lp2 in 1:N2lp
        mul!(Uk, Am, T2[lp2, :, :]); ops(counter, length(Uk) * N2l)
        permutedims!(Ut, reshape(Uk, N1l * r, N3l, N2k), (1, 3, 2))
        Um = reshape(Ut, N1l * r, N2k * N3l)
        for lp3 in 1:N3lp
            mul!(Vk, Bm, transpose(T3[lp3, :, :])); ops(counter, length(Vk) * N3k)
            mul!(view(W, :, :, lp2, lp3), Um, transpose(reshape(Vk, N1k * s, N2k * N3l)))
            ops(counter, N1l * r * N1k * s * N2k * N3l)
        end
    end
    Uk = Ut = Vk = nothing
    T1m = reshape(T1, N1lp, N1l * N1k)                     # [lp1, (l1,k1)]
    Wp = Array{Float64}(undef, N1l, N1k, r, s); Ok = Array{Float64}(undef, N1lp, r * s)
    for lp3 in 1:N3lp, lp2 in 1:N2lp
        permutedims!(Wp, reshape(view(W, :, :, lp2, lp3), N1l, r, N1k, s), (1, 3, 2, 4))
        mul!(Ok, T1m, reshape(Wp, N1l * N1k, r * s)); ops(counter, length(Ok) * N1l * N1k)
        @views out[:, lp2, lp3, :, :] .+= reshape(Ok, N1lp, r, s)
    end
    out
end
