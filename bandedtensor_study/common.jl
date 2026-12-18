# Shared setup for the banded-tensor study scripts.
using BSplineKit, TensorOperations, LinearAlgebra, Random, Printf
using BSplineKit.BandedTensors: BandedTensor3D
include(joinpath(@__DIR__, "..", "groupbandedtensors.jl"))
using .GroupBandedTensors

const RESULTS = joinpath(@__DIR__, "results")
mkpath(RESULTS)

# Dense reference kernels. These copy the @tensor expressions of
# InnerProducts.apply_tensor_kron_v_tenop! / apply_tensor_kron_vproj_tenop!
# (innerproducts.jl:358-432) verbatim, to avoid loading the full project module stack.
function dense_v!(output, cMu, cNu, T1, T2, T3)
    TensorOperations.@tensor begin
        output[k1,k2,k3,i1,j1] += ( (T3[k3,m3,l3] * cNu[l1,l2,l3,j1]) *
                                    (T2[k2,m2,l2] * cMu[m1,m2,m3,i1]) *
                                    T1[k1,m1,l1] )
    end
    output
end
dense_v(cMu, cNu, T1, T2, T3) =
    dense_v!(zeros(size(T1,1), size(T2,1), size(T3,1), size(cMu,4), size(cNu,4)), cMu, cNu, T1, T2, T3)

function dense_vproj!(output, cMu, cNu, T1, T2, T3)
    TensorOperations.@tensor begin
        output[ip1,i1,j1] += ( (T3[k3,m3,l3] * cNu[l1,l2,l3,j1]) *
                               (T2[k2,m2,l2] * cMu[m1,m2,m3,i1]) *
                               (T1[k1,m1,l1] * cMu[k1,k2,k3,ip1]) )
    end
    output
end
dense_vproj(cMu, cNu, T1, T2, T3) =
    dense_vproj!(zeros(size(cMu,4), size(cMu,4), size(cNu,4)), cMu, cNu, T1, T2, T3)

"""B-spline basis with exactly N functions of the given order on [-8, 8]."""
basis_with_N(N, order) = BSplineBasis(BSplineOrder(order), range(-8, 8, length = N - order + 2))

"""The Galerkin tensors used by compute_colltermMuChi* (innerproducts.jl:600-638)."""
function galerkin_set(B)
    gt(d) = galerkin_tensor(B, Derivative.(d))
    T000 = gt((0,0,0)); T100 = gt((1,0,0)); T110 = gt((1,1,0))
    T010 = PermutedDimsArray(T100, (2,1,3))
    (; T000, T100, T110, T010)
end

"""The 12 (T1,T2,T3) combinations from compute_colltermMuChi_v_tenop, with labels."""
function collterm_combos(Tx, Ty, Tz)
    [("phi1",  (Tx.T100, Ty.T000, Tz.T000)), ("phi2",  (Tx.T000, Ty.T100, Tz.T000)),
     ("phi3",  (Tx.T000, Ty.T000, Tz.T100)),
     ("psi11", (Tx.T110, Ty.T000, Tz.T000)), ("psi12", (Tx.T100, Ty.T010, Tz.T000)),
     ("psi13", (Tx.T100, Ty.T000, Tz.T010)), ("psi21", (Tx.T010, Ty.T100, Tz.T000)),
     ("psi22", (Tx.T000, Ty.T110, Tz.T000)), ("psi23", (Tx.T000, Ty.T100, Tz.T010)),
     ("psi31", (Tx.T010, Ty.T000, Tz.T100)), ("psi32", (Tx.T000, Ty.T010, Tz.T100)),
     ("psi33", (Tx.T000, Ty.T000, Tz.T110))]
end

relerr(a, b) = norm(a .- b) / max(norm(b), eps())

function write_csv(path, header::Vector{String}, rows)
    open(path, "w") do io
        println(io, join(header, ","))
        for r in rows
            println(io, join(string.(r), ","))
        end
    end
    println("wrote ", path)
end
