# Shared setup for the banded-tensor study scripts.
using BSplineKit, TensorOperations, LinearAlgebra, Random, Printf
using BSplineKit.BandedTensors: BandedTensor3D
include(joinpath(@__DIR__, "..", "groupbandedtensors.jl"))
using .GroupBandedTensors

const RESULTS = joinpath(@__DIR__, "results")
mkpath(RESULTS)

# Dense reference kernels. These copy the @tensor expressions of
# InnerProducts.apply_tensor_kron_v_tenop! / apply_tensor_kron_vproj_tenop!
# (innerproducts.jl) verbatim, to avoid loading the full project module stack.
function dense_v!(output, dtilde, dbar, T1, T2, T3)
    TensorOperations.@tensor begin
        output[lp1,lp2,lp3,i1,j1] += ( (T3[lp3,l3,k3] * dbar[k1,k2,k3,j1]) *
                                       (T2[lp2,l2,k2] * dtilde[l1,l2,l3,i1]) *
                                       T1[lp1,l1,k1] )
    end
    output
end
# As dense_v!, but returns a new array
dense_v(dtilde, dbar, T1, T2, T3) =
    dense_v!(zeros(size(T1,1), size(T2,1), size(T3,1), size(dtilde,4), size(dbar,4)), dtilde, dbar, T1, T2, T3)

# The same, projected onto dtilde (size (r,r,s))
function dense_vproj!(output, dtilde, dbar, T1, T2, T3)
    TensorOperations.@tensor begin
        output[ip1,i1,j1] += ( (T3[lp3,l3,k3] * dbar[k1,k2,k3,j1]) *
                               (T2[lp2,l2,k2] * dtilde[l1,l2,l3,i1]) *
                               (T1[lp1,l1,k1] * dtilde[lp1,lp2,lp3,ip1]) )
    end
    output
end
# As dense_vproj!, but returns a new array
dense_vproj(dtilde, dbar, T1, T2, T3) =
    dense_vproj!(zeros(size(dtilde,4), size(dtilde,4), size(dbar,4)), dtilde, dbar, T1, T2, T3)

"""B-spline basis with exactly N functions of the given order on [-8, 8]."""
basis_with_N(N, order) = BSplineBasis(BSplineOrder(order), range(-8, 8, length = N - order + 2))

"""Galerkin tensors T^{s1,s2,s3} for one direction, with the derivatives of order s1, s2, s3 of B_ℓ', B_ℓ, B_k
(defined with the collision term of the L-step). The derivatives of B_k in the collision term are omitted, i.e. T000, T100, T110, T010 take
the place of T001, T101, T112, T011 etc.: this changes neither the band structure nor the costs."""
function galerkin_set(B)
    gt(d) = galerkin_tensor(B, Derivative.(d))
    T000 = gt((0,0,0)); T100 = gt((1,0,0)); T110 = gt((1,1,0))
    T010 = PermutedDimsArray(T100, (2,1,3))
    (; T000, T100, T110, T010)
end

"""The 12 (T1,T2,T3) combinations from InnerProducts.compute_CVV_tenop (collision term of the L-step), with labels (derivatives of B_k omitted, see `galerkin_set`)."""
function collterm_combos(Tx, Ty, Tz)
    [("phi1",  (Tx.T100, Ty.T000, Tz.T000)), ("phi2",  (Tx.T000, Ty.T100, Tz.T000)),
     ("phi3",  (Tx.T000, Ty.T000, Tz.T100)),
     ("psi11", (Tx.T110, Ty.T000, Tz.T000)), ("psi12", (Tx.T100, Ty.T010, Tz.T000)),
     ("psi13", (Tx.T100, Ty.T000, Tz.T010)), ("psi21", (Tx.T010, Ty.T100, Tz.T000)),
     ("psi22", (Tx.T000, Ty.T110, Tz.T000)), ("psi23", (Tx.T000, Ty.T100, Tz.T010)),
     ("psi31", (Tx.T010, Ty.T000, Tz.T100)), ("psi32", (Tx.T000, Ty.T010, Tz.T100)),
     ("psi33", (Tx.T000, Ty.T000, Tz.T110))]
end

# Relative error of a with respect to b in the Frobenius norm
relerr(a, b) = norm(a .- b) / max(norm(b), eps())

# Writes the rows (tuples) with the given column names to a CSV file
function write_csv(path, header::Vector{String}, rows)
    open(path, "w") do io
        println(io, join(header, ","))
        for r in rows
            println(io, join(string.(r), ","))
        end
    end
    println("wrote ", path)
end
