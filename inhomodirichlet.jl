module InhomoDirichlet
    using ..LinearAlgebra
    using ..BSplineKit
    using ..mySplines
    using ..Structs
    using ..Trapz
    using ..TensorToolbox
    using ..TensorOperations
    using ..JLD
    using Mmap

    struct BoundaryTensors3D_Rosbluth_Symm
        T_xy0::Array{Float64,5}
        T_xyN::Array{Float64,5}
    end

    struct BoundaryTensors3D_Rosbluth_NoSymm
        T_xy0::Array{Float64,5}
        T_xyN::Array{Float64,5}
        T_x0z::Array{Float64,5}
        T_xNz::Array{Float64,5}
        T_0yz::Array{Float64,5}
        T_Nyz::Array{Float64,5}
    end

    # Full 5D boundary tensor of the face v_z = v_min only, T_xy0[n1,n2,k1,k2,k3], for the same B-splines
    # in all directions on a symmetric domain (v_min = -v_max). The other five faces follow by symmetry
    # (as for BoundaryTensors3D_Rosbluth_Symm) and are applied by transforming the coefficients instead
    # of the tensor, see compute_boundcoefs! below. T_xy0 is typically memory-mapped from disk
    struct BoundaryTensors3D_Rosbluth_Face{A<:AbstractArray{Float64,5}}
        T_xy0::A
    end

    BoundaryTensors3D_Rosbluth = Union{BoundaryTensors3D_Rosbluth_Symm,BoundaryTensors3D_Rosbluth_NoSymm,BoundaryTensors3D_Rosbluth_Face,Nothing}
    BoundaryTensors3D = BoundaryTensors3D_Rosbluth

    function load_boundarytensors_rosbluth_symm(BSplines::mySplines.BSplines3D,loadpath::String,order::Int64,v_max::Float64)
        bsplines1 = BSplines.bsplines_comp1
        bsplines2 = BSplines.bsplines_comp2
        bsplines3 = BSplines.bsplines_comp3
        N1 = bsplines1.B.N
        N2 = bsplines2.B.N
        N3 = bsplines3.B.N

        Tphi_xy0 = load("$(loadpath)/Tphi_xy0_order$(order)_vmax$(v_max)_N$(N1)N$(N2)N$(N3).jld")["data"]
        Tphi_xyN = load("$(loadpath)/Tphi_xyN_order$(order)_vmax$(v_max)_N$(N1)N$(N2)N$(N3).jld")["data"]
        BoundTensorsPhi = BoundaryTensors3D_Rosbluth_Symm(Tphi_xy0,Tphi_xyN)

        Tpsi_xy0 = load("$(loadpath)/Tpsi_xy0_order$(order)_vmax$(v_max)_N$(N1)N$(N2)N$(N3).jld")["data"]
        Tpsi_xyN = load("$(loadpath)/Tpsi_xyN_order$(order)_vmax$(v_max)_N$(N1)N$(N2)N$(N3).jld")["data"]
        BoundTensorsPsi = BoundaryTensors3D_Rosbluth_Symm(Tpsi_xy0,Tpsi_xyN)

        return (BoundTensorsPhi,BoundTensorsPsi)
    end

    # Raw column-major Float64 file holding the full tensor T_xy0 (N^5 entries), written by boundarytensors3D_full.jl
    function boundaryfull_filename(loaddir::String,name::String,order::Int64,v_max::Float64,N::Int64)
        return joinpath(loaddir,"$(name)_order$(order)_vmax$(v_max)_N$(N).bin")
    end

    function mmap_boundarytensor(filename::String,N::Int64)
        isfile(filename) || error("Boundary tensor $(filename) not found (compute it with boundarytensors3D_full.jl)")
        filesize(filename) == 8*N^5 || error("$(filename) has $(filesize(filename)) bytes, expected $(8*N^5) for N = $(N)")
        return open(io -> Mmap.mmap(io,Array{Float64,5},(N,N,N,N,N)),filename,"r")
    end

    function load_boundarytensors_rosbluth_full(BSplines::mySplines.BSplines3D,loaddir::String,order::Int64,v_max::Float64)
        N = BSplines.bsplines_comp1.B.N
        @assert (N == BSplines.bsplines_comp2.B.N) && (N == BSplines.bsplines_comp3.B.N) "[ERROR] The full face boundary tensors assume the same B-splines in all directions"
        Tphi = mmap_boundarytensor(boundaryfull_filename(loaddir,"Tphi_xy0",order,v_max,N),N)
        Tpsi = mmap_boundarytensor(boundaryfull_filename(loaddir,"Tpsi_xy0",order,v_max,N),N)
        return (BoundaryTensors3D_Rosbluth_Face(Tphi),BoundaryTensors3D_Rosbluth_Face(Tpsi))
    end

    function compute_boundcoefs!(outcoefs::AbstractArray{Float64,4},incoefs::AbstractArray{Float64,4},BoundTensors::InhomoDirichlet.BoundaryTensors3D_Rosbluth_NoSymm,GalerkinMatrices::mySplines.GalerkinMatrices3D,factor::Float64)

        T_xy0 = BoundTensors.T_xy0
        T_xyN = BoundTensors.T_xyN
        T_x0z = BoundTensors.T_x0z
        T_xNz = BoundTensors.T_xNz
        T_0yz = BoundTensors.T_0yz
        T_Nyz = BoundTensors.T_Nyz
        Mx = GalerkinMatrices.Mcomp1_00
        My = GalerkinMatrices.Mcomp2_00
        Mz = GalerkinMatrices.Mcomp3_00

        TensorOperations.@tensor begin
            b_xy0[n1,n2,i] := T_xy0[n1,n2,k1,k2,k3] * incoefs[k1,k2,k3,i]
            b_xyN[n1,n2,i] := T_xyN[n1,n2,k1,k2,k3] * incoefs[k1,k2,k3,i]
            b_x0z[n1,n2,i] := T_x0z[n1,n2,k1,k2,k3] * incoefs[k1,k2,k3,i]
            b_xNz[n1,n2,i] := T_xNz[n1,n2,k1,k2,k3] * incoefs[k1,k2,k3,i]
            b_0yz[n1,n2,i] := T_0yz[n1,n2,k1,k2,k3] * incoefs[k1,k2,k3,i]
            b_Nyz[n1,n2,i] := T_Nyz[n1,n2,k1,k2,k3] * incoefs[k1,k2,k3,i]
        end

        outcoefs_xy0 = factor*mySplines.sptdm(b_xy0,Mx,My)
        outcoefs_xyN = factor*mySplines.sptdm(b_xyN,Mx,My)
        outcoefs_x0z = factor*mySplines.sptdm(b_x0z,Mx,Mz)
        outcoefs_xNz = factor*mySplines.sptdm(b_xNz,Mx,Mz)
        outcoefs_0yz = factor*mySplines.sptdm(b_0yz,My,Mz)
        outcoefs_Nyz = factor*mySplines.sptdm(b_Nyz,My,Mz)

        boundcoefs = (outcoefs_xy0,outcoefs_xyN,outcoefs_x0z,outcoefs_xNz,outcoefs_0yz,outcoefs_Nyz) 
        assign_boundcoefs!(outcoefs,boundcoefs)
    end

    function compute_boundcoefs!(outcoefs::AbstractArray{Float64,4},incoefs::AbstractArray{Float64,4},BoundTensors::InhomoDirichlet.BoundaryTensors3D_Rosbluth_Symm,GalerkinMatrices::mySplines.GalerkinMatrices3D,factor::Float64)

        T_xy0 = BoundTensors.T_xy0
        T_xyN = BoundTensors.T_xyN
        T_x0z = PermutedDimsArray(T_xy0,[1,2,3,5,4])
        T_xNz = PermutedDimsArray(T_xyN,[1,2,3,5,4])
        T_0yz = PermutedDimsArray(T_xy0,[2,1,5,4,3])
        T_Nyz = PermutedDimsArray(T_xyN,[2,1,5,4,3])

        Mx = GalerkinMatrices.Mcomp1_00
        My = GalerkinMatrices.Mcomp2_00
        Mz = GalerkinMatrices.Mcomp3_00

        TensorOperations.@tensor begin
            b_xy0[n1,n2,i] := T_xy0[n1,n2,k1,k2,k3] * incoefs[k1,k2,k3,i]
            b_xyN[n1,n2,i] := T_xyN[n1,n2,k1,k2,k3] * incoefs[k1,k2,k3,i]
            b_x0z[n1,n2,i] := T_x0z[n1,n2,k1,k2,k3] * incoefs[k1,k2,k3,i]
            b_xNz[n1,n2,i] := T_xNz[n1,n2,k1,k2,k3] * incoefs[k1,k2,k3,i]
            b_0yz[n1,n2,i] := T_0yz[n1,n2,k1,k2,k3] * incoefs[k1,k2,k3,i]
            b_Nyz[n1,n2,i] := T_Nyz[n1,n2,k1,k2,k3] * incoefs[k1,k2,k3,i]
        end

        outcoefs_xy0 = factor*mySplines.sptdm(b_xy0,Mx,My)
        outcoefs_xyN = factor*mySplines.sptdm(b_xyN,Mx,My)
        outcoefs_x0z = factor*mySplines.sptdm(b_x0z,Mx,Mz)
        outcoefs_xNz = factor*mySplines.sptdm(b_xNz,Mx,Mz)
        outcoefs_0yz = factor*mySplines.sptdm(b_0yz,My,Mz)
        outcoefs_Nyz = factor*mySplines.sptdm(b_Nyz,My,Mz)

        boundcoefs = (outcoefs_xy0,outcoefs_xyN,outcoefs_x0z,outcoefs_xNz,outcoefs_0yz,outcoefs_Nyz)
        assign_boundcoefs!(outcoefs,boundcoefs)
    end

    function compute_boundcoefs!(outcoefs::AbstractArray{Float64,4},incoefs::AbstractArray{Float64,4},BoundTensors::InhomoDirichlet.BoundaryTensors3D_Rosbluth_Face,GalerkinMatrices::mySplines.GalerkinMatrices3D,factor::Float64)
        # Same faces as for BoundaryTensors3D_Rosbluth_Symm, i.e. T_xyN[n1,n2,k1,k2,k3] = T_xy0[n1,n2,k1,k2,N+1-k3],
        # T_x0z = T_xy0[n1,n2,k1,k3,k2], T_xNz = T_xyN[n1,n2,k1,k3,k2], T_0yz = T_xy0[n2,n1,k3,k2,k1] and
        # T_Nyz = T_xyN[n2,n1,k3,k2,k1]. Each face is written as T_xy0 applied to reordered coefficients c',
        # so that all six faces need a single pass over T_xy0: one product of the (N^2,N^3) matricization
        # with the (N^3,6r) matrix of reordered coefficients
        T = BoundTensors.T_xy0
        (N,_,_,_,_) = size(T)
        (Nx,Ny,Nz,r) = size(incoefs)
        @assert (Nx == N) && (Ny == N) && (Nz == N)
        R = N:-1:1
        cs = zeros(N,N,N,r,6)
        for i = 1:r
            c = view(incoefs,:,:,:,i)
            cs[:,:,:,i,1] .= c                                    # xy0
            cs[:,:,:,i,2] .= view(c,:,:,R)                        # xyN
            cs[:,:,:,i,3] .= permutedims(c,(1,3,2))               # x0z: c'[a,b,c] = c[a,c,b]
            cs[:,:,:,i,4] .= permutedims(view(c,:,R,:),(1,3,2))   # xNz: c'[a,b,c] = c[a,N+1-c,b]
            cs[:,:,:,i,5] .= permutedims(c,(3,2,1))               # 0yz: c'[a,b,c] = c[c,b,a]
            cs[:,:,:,i,6] .= permutedims(view(c,R,:,:),(3,2,1))   # Nyz: c'[a,b,c] = c[N+1-c,b,a]
        end
        b = reshape(reshape(T,(N^2,N^3))*reshape(cs,(N^3,6*r)),(N,N,r,6))
        b_xy0 = b[:,:,:,1]
        b_xyN = b[:,:,:,2]
        b_x0z = b[:,:,:,3]
        b_xNz = b[:,:,:,4]
        b_0yz = permutedims(b[:,:,:,5],(2,1,3))
        b_Nyz = permutedims(b[:,:,:,6],(2,1,3))

        Mx = GalerkinMatrices.Mcomp1_00
        My = GalerkinMatrices.Mcomp2_00
        Mz = GalerkinMatrices.Mcomp3_00
        outcoefs_xy0 = factor*mySplines.sptdm(b_xy0,Mx,My)
        outcoefs_xyN = factor*mySplines.sptdm(b_xyN,Mx,My)
        outcoefs_x0z = factor*mySplines.sptdm(b_x0z,Mx,Mz)
        outcoefs_xNz = factor*mySplines.sptdm(b_xNz,Mx,Mz)
        outcoefs_0yz = factor*mySplines.sptdm(b_0yz,My,Mz)
        outcoefs_Nyz = factor*mySplines.sptdm(b_Nyz,My,Mz)

        boundcoefs = (outcoefs_xy0,outcoefs_xyN,outcoefs_x0z,outcoefs_xNz,outcoefs_0yz,outcoefs_Nyz)
        assign_boundcoefs!(outcoefs,boundcoefs)
    end

    function assign_boundcoefs!(outcoefs::AbstractArray{Float64,4},boundcoefs::NTuple{6,AbstractArray{Float64,3}})
        (Nx,Ny,Nz) = size(outcoefs)

        (coefs_xy0,coefs_xyN,coefs_x0z,coefs_xNz,coefs_0yz,coefs_Nyz) = boundcoefs

        outcoefs_inin0 = view(coefs_xy0,2:Nx-1,2:Ny-1,:)
        outcoefs_ininN = view(coefs_xyN,2:Nx-1,2:Ny-1,:)
        outcoefs_in0in = view(coefs_x0z,2:Nx-1,2:Nz-1,:)
        outcoefs_inNin = view(coefs_xNz,2:Nx-1,2:Nz-1,:)
        outcoefs_0inin = view(coefs_0yz,2:Ny-1,2:Nz-1,:)
        outcoefs_Ninin = view(coefs_Nyz,2:Ny-1,2:Nz-1,:)
        outcoefs_in00 = view(coefs_xy0,2:Nx-1,1,:)
        outcoefs_in0N = view(coefs_xyN,2:Nx-1,1,:)
        outcoefs_inN0 = view(coefs_xy0,2:Nx-1,Ny,:)
        outcoefs_inNN = view(coefs_xyN,2:Nx-1,Ny,:)
        outcoefs_0in0 = view(coefs_0yz,2:Ny-1,1,:)
        outcoefs_0inN = view(coefs_0yz,2:Ny-1,Nz,:)
        outcoefs_Nin0 = view(coefs_Nyz,2:Ny-1,1,:)
        outcoefs_NinN = view(coefs_Nyz,2:Ny-1,Nz,:)
        outcoefs_00in = view(coefs_x0z,1,2:Nz-1,:)
        outcoefs_0Nin = view(coefs_xNz,1,2:Nz-1,:)
        outcoefs_N0in = view(coefs_x0z,Nx,2:Nz-1,:)
        outcoefs_NNin = view(coefs_xNz,Nx,2:Nz-1,:)
        outcoefs_000 = view(coefs_xy0,1,1,:)
        outcoefs_00N = view(coefs_xyN,1,1,:)
        outcoefs_0N0 = view(coefs_xy0,1,Ny,:)
        outcoefs_N00 = view(coefs_xy0,Nx,1,:)
        outcoefs_0NN = view(coefs_xyN,1,Ny,:)
        outcoefs_N0N = view(coefs_xyN,Nx,1,:)
        outcoefs_NN0 = view(coefs_xy0,Nx,Ny,:)
        outcoefs_NNN = view(coefs_xyN,Nx,Ny,:)

        outcoefs[2:end-1,2:end-1,1,:] = outcoefs_inin0
        outcoefs[2:end-1,2:end-1,end,:] = outcoefs_ininN
        outcoefs[2:end-1,1,2:end-1,:] = outcoefs_in0in
        outcoefs[2:end-1,end,2:end-1,:] = outcoefs_inNin
        outcoefs[1,2:end-1,2:end-1,:] = outcoefs_0inin
        outcoefs[end,2:end-1,2:end-1,:] = outcoefs_Ninin
        outcoefs[2:end-1,1,1,:] = outcoefs_in00
        outcoefs[2:end-1,1,end,:] = outcoefs_in0N
        outcoefs[2:end-1,end,1,:] = outcoefs_inN0
        outcoefs[2:end-1,end,end,:] = outcoefs_inNN
        outcoefs[1,2:end-1,1,:] = outcoefs_0in0
        outcoefs[1,2:end-1,end,:] = outcoefs_0inN
        outcoefs[end,2:end-1,1,:] = outcoefs_Nin0
        outcoefs[end,2:end-1,end,:] = outcoefs_NinN
        outcoefs[1,1,2:end-1,:] = outcoefs_00in
        outcoefs[1,end,2:end-1,:] = outcoefs_0Nin
        outcoefs[end,1,2:end-1,:] = outcoefs_N0in
        outcoefs[end,end,2:end-1,:] = outcoefs_NNin
        outcoefs[1,1,1,:] = outcoefs_000
        outcoefs[1,1,end,:] = outcoefs_00N
        outcoefs[1,end,1,:] = outcoefs_0N0
        outcoefs[end,1,1,:] = outcoefs_N00
        outcoefs[1,end,end,:] = outcoefs_0NN
        outcoefs[end,end,1,:] = outcoefs_NN0
        outcoefs[end,1,end,:] = outcoefs_N0N
        outcoefs[end,end,end,:] = outcoefs_NNN
    end

    function solve_inhomogenous_poisson!(coefs::AbstractArray{Float64,4},rhs_ininin::AbstractArray{Float64,4},GalerkinMatrices_v::mySplines.GalerkinMatrices3D,coefs_init::AbstractArray{Float64,4},apply_op::Function,tol::Float64,maxiters::Int64)
        r = size(coefs)[end]
        for k = 1:r
            solve_inhomogenous_poisson!(k,coefs,rhs_ininin,GalerkinMatrices_v,coefs_init,apply_op,tol,maxiters)
        end
    end

    function solve_inhomogenous_poisson!(k::Int64,coefs::AbstractArray{Float64,4},rhs_ininin::AbstractArray{Float64,4},GalerkinMatrices::mySplines.GalerkinMatrices3D,coefs_init::AbstractArray{Float64,4},apply_op::Function,tol::Float64,maxiters::Int64)

        (Nx,Ny,Nz,_) = size(coefs)

        coefs_inin0 = view(coefs, 2:Nx-1, 2:Ny-1, 1     , k)
        coefs_ininN = view(coefs, 2:Nx-1, 2:Ny-1, Nz    , k)
        coefs_in0in = view(coefs, 2:Nx-1, 1     , 2:Nz-1, k)
        coefs_inNin = view(coefs, 2:Nx-1, Ny    , 2:Nz-1, k)
        coefs_0inin = view(coefs, 1     , 2:Ny-1, 2:Nz-1, k)
        coefs_Ninin = view(coefs, Nx    , 2:Ny-1, 2:Nz-1, k)
        coefs_in00  = view(coefs, 2:Nx-1, 1     , 1     , k)
        coefs_in0N  = view(coefs, 2:Nx-1, 1     , Nz    , k)
        coefs_inN0  = view(coefs, 2:Nx-1, Ny    , 1     , k)
        coefs_inNN  = view(coefs, 2:Nx-1, Ny    , Nz    , k)
        coefs_0in0  = view(coefs, 1     , 2:Ny-1, 1     , k)
        coefs_0inN  = view(coefs, 1     , 2:Ny-1, Nz    , k)
        coefs_Nin0  = view(coefs, Nx    , 2:Ny-1, 1     , k)
        coefs_NinN  = view(coefs, Nx    , 2:Ny-1, Nz    , k)
        coefs_00in  = view(coefs, 1     , 1     , 2:Nz-1, k)
        coefs_0Nin  = view(coefs, 1     , Ny    , 2:Nz-1, k)
        coefs_N0in  = view(coefs, Nx    , 1     , 2:Nz-1, k)
        coefs_NNin  = view(coefs, Nx    , Ny    , 2:Nz-1, k)
        coefs_000   = coefs[1 , 1 , 1 , k]
        coefs_00N   = coefs[1 , 1 , Nz, k]
        coefs_0N0   = coefs[1 , Ny, 1 , k]
        coefs_N00   = coefs[Nx, 1 , 1 , k]
        coefs_0NN   = coefs[1 , Ny, Nz, k]
        coefs_NN0   = coefs[Nx, Ny, 1 , k]
        coefs_N0N   = coefs[Nx, 1 , Nz, k]
        coefs_NNN   = coefs[Nx, Ny, Nz, k]

        rhs_bound = InhomoDirichlet.compute_boundterm_poisson(coefs_inin0,coefs_ininN,coefs_in0in,coefs_inNin,coefs_0inin,coefs_Ninin,coefs_in00,coefs_in0N,coefs_inN0,coefs_inNN,coefs_0in0,coefs_0inN,coefs_Nin0,coefs_NinN,coefs_00in,coefs_0Nin,coefs_N0in,coefs_NNin,coefs_000,coefs_00N,coefs_0N0,coefs_N00,coefs_0NN,coefs_N0N,coefs_NN0,coefs_NNN,GalerkinMatrices)
        rhs_k = rhs_ininin[:,:,:,k] .- rhs_bound

        coefs[2:Nx-1,2:Ny-1,2:Nz-1,k] .= mySplines.conjugate_gradient(coefs_init[:,:,:,k],rhs_k,GalerkinMatrices;apply_operator=apply_op,tol=tol,maxiters=maxiters)
    end

    function compute_boundterm_poisson(c_inin0::AbstractMatrix{Float64},c_ininN::AbstractMatrix{Float64},c_in0in::AbstractMatrix{Float64},c_inNin::AbstractMatrix{Float64},
                                       c_0inin::AbstractMatrix{Float64},c_Ninin::AbstractMatrix{Float64},c_in00::AbstractVector{Float64},c_in0N::AbstractVector{Float64},
                                       c_inN0::AbstractVector{Float64},c_inNN::AbstractVector{Float64},c_0in0::AbstractVector{Float64},c_0inN::AbstractVector{Float64},
                                       c_Nin0::AbstractVector{Float64},c_NinN::AbstractVector{Float64},c_00in::AbstractVector{Float64},c_0Nin::AbstractVector{Float64},
                                       c_N0in::AbstractVector{Float64},c_NNin::AbstractVector{Float64},c_000::Float64,c_00N::Float64,c_0N0::Float64,c_N00::Float64,
                                       c_0NN::Float64,c_N0N::Float64,c_NN0::Float64,c_NNN::Float64,GalerkinMatrices::mySplines.GalerkinMatrices3D)

        Mx = GalerkinMatrices.Mcomp1_00
        My = GalerkinMatrices.Mcomp2_00
        Mz = GalerkinMatrices.Mcomp3_00
        Sx = GalerkinMatrices.Mcomp1_11
        Sy = GalerkinMatrices.Mcomp2_11
        Sz = GalerkinMatrices.Mcomp3_11

        Nx = size(Mx)[1]
        Ny = size(My)[1]
        Nz = size(Mz)[1]
        inx = 2:Nx-1
        iny = 2:Ny-1 
        inz = 2:Nz-1 

        term_c_inin0 = reshape(ttt(Sx[inx,inx]*c_inin0*My[iny,iny]',Mz[inz,1]) .+ ttt(Mx[inx,inx]*c_inin0*Sy[iny,iny]',Mz[inz,1]) .+ ttt(Mx[inx,inx]*c_inin0*My[iny,iny]',Sz[inz,1]), ((Nx-2)*(Ny-2)*(Nz-2)))
        term_c_ininN = reshape(ttt(Sx[inx,inx]*c_ininN*My[iny,iny]',Mz[inz,Nz]) .+ ttt(Mx[inx,inx]*c_ininN*Sy[iny,iny]',Mz[inz,Nz]) .+ ttt(Mx[inx,inx]*c_ininN*My[iny,iny]',Sz[inz,Nz]), ((Nx-2)*(Ny-2)*(Nz-2)))
        term_c_in0in = reshape(PermutedDimsArray(ttt(Sx[inx,inx]*c_in0in*Mz[inz,inz]',My[iny,1]) .+ ttt(Mx[inx,inx]*c_in0in*Mz[inz,inz]',Sy[iny,1]) .+ ttt(Mx[inx,inx]*c_in0in*Sz[inz,inz]',My[iny,1]),[1,3,2]), ((Nx-2)*(Nz-2)*(Ny-2)))
        term_c_inNin = reshape(PermutedDimsArray(ttt(Sx[inx,inx]*c_inNin*Mz[inz,inz]',My[iny,Ny]) .+ ttt(Mx[inx,inx]*c_inNin*Mz[inz,inz]',Sy[iny,Ny]) .+ ttt(Mx[inx,inx]*c_inNin*Sz[inz,inz]',My[iny,Ny]),[1,3,2]), ((Nx-2)*(Nz-2)*(Ny-2)))
        term_c_0inin = reshape(PermutedDimsArray(ttt(My[iny,iny]*c_0inin*Mz[inz,inz]',Sx[inx,1]) .+ ttt(Sy[iny,iny]*c_0inin*Mz[inz,inz]',Mx[inx,1]) .+ ttt(My[iny,iny]*c_0inin*Sz[inz,inz]',Mx[inx,1]),[3,1,2]), ((Nx-2)*(Ny-2)*(Nz-2)))
        term_c_Ninin = reshape(PermutedDimsArray(ttt(My[iny,iny]*c_Ninin*Mz[inz,inz]',Sx[inx,Nx]) .+ ttt(Sy[iny,iny]*c_Ninin*Mz[inz,inz]',Mx[inx,Nx]) .+ ttt(My[iny,iny]*c_Ninin*Sz[inz,inz]',Mx[inx,Nx]),[3,1,2]), ((Nx-2)*(Ny-2)*(Nz-2)))
        term_c_in00 = kron(Mz[inz,1],kron(My[iny,1],Sx[inx,inx]*c_in00)) .+ kron(Mz[inz,1],kron(Sy[iny,1],Mx[inx,inx]*c_in00)) .+ kron(Sz[inz,1],kron(My[iny,1],Mx[inx,inx]*c_in00))
        term_c_in0N = kron(Mz[inz,Nz],kron(My[iny,1],Sx[inx,inx]*c_in0N)) .+ kron(Mz[inz,Nz],kron(Sy[iny,1],Mx[inx,inx]*c_in0N)) .+ kron(Sz[inz,Nz],kron(My[iny,1],Mx[inx,inx]*c_in0N))
        term_c_inN0 = kron(Mz[inz,1],kron(My[iny,Ny],Sx[inx,inx]*c_inN0)) .+ kron(Mz[inz,1],kron(Sy[iny,Ny],Mx[inx,inx]*c_inN0)) .+ kron(Sz[inz,1],kron(My[iny,Ny],Mx[inx,inx]*c_inN0))
        term_c_inNN = kron(Mz[inz,Nz],kron(My[iny,Ny],Sx[inx,inx]*c_inNN)) .+ kron(Mz[inz,Nz],kron(Sy[iny,Ny],Mx[inx,inx]*c_inNN)) .+ kron(Sz[inz,Nz],kron(My[iny,Ny],Mx[inx,inx]*c_inNN))
        term_c_0in0 = kron(Mz[inz,1],kron(My[iny,iny]*c_0in0,Sx[inx,1])) .+ kron(Mz[inz,1],kron(Sy[iny,iny]*c_0in0,Mx[inx,1])) .+ kron(Sz[inz,1],kron(My[iny,iny]*c_0in0,Mx[inx,1]))
        term_c_0inN = kron(Mz[inz,Nz],kron(My[iny,iny]*c_0inN,Sx[inx,1])) .+ kron(Mz[inz,Nz],kron(Sy[iny,iny]*c_0inN,Mx[inx,1])) .+ kron(Sz[inz,Nz],kron(My[iny,iny]*c_0inN,Mx[inx,1]))
        term_c_Nin0 = kron(Mz[inz,1],kron(My[iny,iny]*c_Nin0,Sx[inx,Nx])) .+ kron(Mz[inz,1],kron(Sy[iny,iny]*c_Nin0,Mx[inx,Nx])) .+ kron(Sz[inz,1],kron(My[iny,iny]*c_Nin0,Mx[inx,Nx]))
        term_c_NinN = kron(Mz[inz,Nz],kron(My[iny,iny]*c_NinN,Sx[inx,Nx])) .+ kron(Mz[inz,Nz],kron(Sy[iny,iny]*c_NinN,Mx[inx,Nx])) .+ kron(Sz[inz,Nz],kron(My[iny,iny]*c_NinN,Mx[inx,Nx]))
        term_c_00in = kron(Mz[inz,inz]*c_00in,kron(My[iny,1],Sx[inx,1])) .+ kron(Mz[inz,inz]*c_00in,kron(Sy[iny,1],Mx[inx,1])) .+ kron(Sz[inz,inz]*c_00in,kron(My[iny,1],Mx[inx,1]))
        term_c_0Nin = kron(Mz[inz,inz]*c_0Nin,kron(My[iny,Ny],Sx[inx,1])) .+ kron(Mz[inz,inz]*c_0Nin,kron(Sy[iny,Ny],Mx[inx,1])) .+ kron(Sz[inz,inz]*c_0Nin,kron(My[iny,Ny],Mx[inx,1]))
        term_c_N0in = kron(Mz[inz,inz]*c_N0in,kron(My[iny,1],Sx[inx,Nx])) .+ kron(Mz[inz,inz]*c_N0in,kron(Sy[iny,1],Mx[inx,Nx])) .+ kron(Sz[inz,inz]*c_N0in,kron(My[iny,1],Mx[inx,Nx]))
        term_c_NNin = kron(Mz[inz,inz]*c_NNin,kron(My[iny,Ny],Sx[inx,Nx])) .+ kron(Mz[inz,inz]*c_NNin,kron(Sy[iny,Ny],Mx[inx,Nx])) .+ kron(Sz[inz,inz]*c_NNin,kron(My[iny,Ny],Mx[inx,Nx]))
        term_c_000 = c_000*(kron(Mz[inz,1],kron(My[iny,1],Sx[inx,1])) .+ kron(Mz[inz,1],kron(Sy[iny,1],Mx[inx,1])) .+ kron(Sz[inz,1],kron(My[iny,1],Mx[inx,1])))
        term_c_00N = c_00N*(kron(Mz[inz,Nz],kron(My[iny,1],Sx[inx,1])) .+ kron(Mz[inz,Nz],kron(Sy[iny,1],Mx[inx,1])) .+ kron(Sz[inz,Nz],kron(My[iny,1],Mx[inx,1])))
        term_c_0N0 = c_0N0*(kron(Mz[inz,1],kron(My[iny,Ny],Sx[inx,1])) .+ kron(Mz[inz,1],kron(Sy[iny,Ny],Mx[inx,1])) .+ kron(Sz[inz,1],kron(My[iny,Ny],Mx[inx,1])))
        term_c_N00 = c_N00*(kron(Mz[inz,1],kron(My[iny,1],Sx[inx,Nx])) .+ kron(Mz[inz,1],kron(Sy[iny,1],Mx[inx,Nx])) .+ kron(Sz[inz,1],kron(My[iny,1],Mx[inx,Nx])))
        term_c_0NN = c_0NN*(kron(Mz[inz,Nz],kron(My[iny,Ny],Sx[inx,1])) .+ kron(Mz[inz,Nz],kron(Sy[iny,Ny],Mx[inx,1])) .+ kron(Sz[inz,Nz],kron(My[iny,Ny],Mx[inx,1])))
        term_c_NN0 = c_NN0*(kron(Mz[inz,1],kron(My[iny,Ny],Sx[inx,Nx])) .+ kron(Mz[inz,1],kron(Sy[iny,Ny],Mx[inx,Nx])) .+ kron(Sz[inz,1],kron(My[iny,Ny],Mx[inx,Nx])))
        term_c_N0N = c_N0N*(kron(Mz[inz,Nz],kron(My[iny,1],Sx[inx,Nx])) .+ kron(Mz[inz,Nz],kron(Sy[iny,1],Mx[inx,Nx])) .+ kron(Sz[inz,Nz],kron(My[iny,1],Mx[inx,Nx])))
        term_c_NNN = c_NNN*(kron(Mz[inz,Nz],kron(My[iny,Ny],Sx[inx,Nx])) .+ kron(Mz[inz,Nz],kron(Sy[iny,Ny],Mx[inx,Nx])) .+ kron(Sz[inz,Nz],kron(My[iny,Ny],Mx[inx,Nx])))

        g = term_c_inin0 .+ term_c_ininN .+ term_c_in0in .+
            term_c_inNin .+ term_c_0inin .+ term_c_Ninin .+ 
            term_c_in00 .+ term_c_in0N .+ term_c_inN0 .+ term_c_inNN .+
            term_c_0in0 .+ term_c_0inN .+ term_c_Nin0 .+ term_c_NinN .+
            term_c_00in .+ term_c_0Nin .+ term_c_N0in .+ term_c_NNin .+
            term_c_000 .+ term_c_00N .+ term_c_0N0 .+ term_c_N00 .+
            term_c_0NN .+ term_c_NN0 .+ term_c_N0N .+ term_c_NNN

        g = reshape(g,(Nx-2,Ny-2,Nz-2))
        return g
    end
end