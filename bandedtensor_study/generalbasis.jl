# Procedures (A) = eq. (colltermLstep1) and (B) = eq. (colltermLstep2) for a general (dense)
# Galerkin basis: T1, T2, T3 are dense Arrays, no band structure is used.
#   out[k1,k2,k3,i,j] += Σ T1[k1,m1,l1] T2[k2,m2,l2] T3[k3,m3,l3] cMu[m1,m2,m3,i] cNu[l1,l2,l3,j]
# (text notation: ℓ' → k, ℓ → m (d̃ = cMu), k → l (d̄ = cNu)).

"""
(B), general basis. Same grouping as the banded kernel (B):
  X[j,l1,l2,m3,k3]    = Σ_l3 T3 cNu         N⁴s storage, N⁵s ops
  Y[i,m3,l2,k2,m1]    = Σ_m2 T2 cMu         N⁴r storage, N⁵r ops
  P[i,m3,l2,k2,l1,k1] = Σ_m1 T1 Y           N⁵r storage, N⁶r ops
  out                 = Σ_{l1,l2,m3} P X    N⁶rs ops
"""
function lstep2_general!(out, cMu, cNu, T1, T2, T3; counter = nothing)
    ops = GroupBandedTensors.addops!; mem = GroupBandedTensors.addmem!
    @tensor X[j, l1, l2, m3, k3] := T3[k3, m3, l3] * cNu[l1, l2, l3, j]
    ops(counter, length(X) * size(T3, 3)); mem(counter, X)
    @tensor Y[i, m3, l2, k2, m1] := T2[k2, m2, l2] * cMu[m1, m2, m3, i]
    ops(counter, length(Y) * size(T2, 2)); mem(counter, Y)
    @tensor P[i, m3, l2, k2, l1, k1] := T1[k1, m1, l1] * Y[i, m3, l2, k2, m1]
    ops(counter, length(P) * size(T1, 2)); mem(counter, P)
    Y = nothing
    @tensor out[k1, k2, k3, i, j] += P[i, m3, l2, k2, l1, k1] * X[j, l1, l2, m3, k3]
    ops(counter, length(out) * size(X, 2) * size(X, 3) * size(X, 4))
    out
end

"""
(A), general basis, with the inner m-mode products evaluated slice-wise in (k2, k3):
  for k2:  U[(m1,i),(l2,m3)] = Σ_m2 cMu T2[k2,:,:]           N³r storage
    for k3:  V[(l1,j),(l2,m3)] = Σ_l3 cNu T3[k3,:,:]         N³s storage
             W[(m1,i),(l1,j),k2,k3] = U Vᵀ                   N⁴rs storage (full W), N⁶rs ops
  out[k1,k2,k3,i,j] = Σ_{m1,l1} T1[k1,m1,l1] W                N⁵rs ops
"""
function lstep1_general!(out, cMu, cNu, T1, T2, T3; counter = nothing)
    ops = GroupBandedTensors.addops!; mem = GroupBandedTensors.addmem!
    N1m, N2m, N3m, r = size(cMu); N1l, N2l, N3l, s = size(cNu)
    K1, K2, K3 = size(T1, 1), size(T2, 1), size(T3, 1)
    Am = reshape(permutedims(cMu, (1, 4, 3, 2)), N1m * r * N3m, N2m)   # [(m1,i,m3), m2]
    Bm = reshape(permutedims(cNu, (1, 4, 2, 3)), N1l * s * N2l, N3l)   # [(l1,j,l2), l3]
    W = Array{Float64}(undef, N1m * r, N1l * s, K2, K3)
    Uk = Array{Float64}(undef, N1m * r * N3m, N2l)      # [(m1,i,m3), l2]
    Ut = Array{Float64}(undef, N1m * r, N2l, N3m)       # [(m1,i), l2, m3]
    Vk = Array{Float64}(undef, N1l * s * N2l, N3m)      # [(l1,j,l2), m3]
    mem(counter, W); mem(counter, Ut); mem(counter, Vk)  # W, one U slice, one V slice
    for k2 in 1:K2
        mul!(Uk, Am, T2[k2, :, :]); ops(counter, length(Uk) * N2m)
        permutedims!(Ut, reshape(Uk, N1m * r, N3m, N2l), (1, 3, 2))
        Um = reshape(Ut, N1m * r, N2l * N3m)
        for k3 in 1:K3
            mul!(Vk, Bm, transpose(T3[k3, :, :])); ops(counter, length(Vk) * N3l)
            mul!(view(W, :, :, k2, k3), Um, transpose(reshape(Vk, N1l * s, N2l * N3m)))
            ops(counter, N1m * r * N1l * s * N2l * N3m)
        end
    end
    Uk = Ut = Vk = nothing
    T1m = reshape(T1, K1, N1m * N1l)                     # [k1, (m1,l1)]
    Wp = Array{Float64}(undef, N1m, N1l, r, s); Ok = Array{Float64}(undef, K1, r * s)
    for k3 in 1:K3, k2 in 1:K2
        permutedims!(Wp, reshape(view(W, :, :, k2, k3), N1m, r, N1l, s), (1, 3, 2, 4))
        mul!(Ok, T1m, reshape(Wp, N1m * N1l, r * s)); ops(counter, length(Ok) * N1m * N1l)
        @views out[:, k2, k3, :, :] .+= reshape(Ok, K1, r, s)
    end
    out
end
