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

    # 5D boundary tensors T_{l',l,k1,k2,k3} (eq:mass_surface2) for φ or ψ, size (N_v,N_v,N_v,N_v,N_v), without the factor c, which is
    # passed to compute_boundcoefs!. T_xy0 and T_xyN belong to the faces v_z = v_min and v_z = v_max. The other four faces follow by
    # symmetry for the same B-splines in all directions (the paper uses the face v_x = -v_max as example)
    struct BoundaryTensors3D_Rosbluth_Symm
        T_xy0::Array{Float64,5}
        T_xyN::Array{Float64,5}
    end

    # Boundary tensors of all six faces: v_z = v_min, v_max (xy0, xyN), v_y = v_min, v_max (x0z, xNz), v_x = v_min, v_max (0yz, Nyz)
    struct BoundaryTensors3D_Rosbluth_NoSymm
        T_xy0::Array{Float64,5}
        T_xyN::Array{Float64,5}
        T_x0z::Array{Float64,5}
        T_xNz::Array{Float64,5}
        T_0yz::Array{Float64,5}
        T_Nyz::Array{Float64,5}
    end

    # Full 5D boundary tensor of the face v_z = v_min only, T_xy0[lp,l,k1,k2,k3], for the same B-splines
    # in all directions on a symmetric domain (v_min = -v_max). The other five faces follow by symmetry
    # (as for BoundaryTensors3D_Rosbluth_Symm) and are applied by transforming the coefficients instead
    # of the tensor, see compute_boundcoefs! below. T_xy0 is typically memory-mapped from disk
    struct BoundaryTensors3D_Rosbluth_Face{A<:AbstractArray{Float64,5}}
        T_xy0::A
    end

    BoundaryTensors3D_Rosbluth = Union{BoundaryTensors3D_Rosbluth_Symm,BoundaryTensors3D_Rosbluth_NoSymm,BoundaryTensors3D_Rosbluth_Face,Nothing}
    BoundaryTensors3D = BoundaryTensors3D_Rosbluth

    # Loads the boundary tensors of the faces v_z = v_min and v_z = v_max for φ and ψ, written by boundarytensors3D_bsplines.jl, for
    # B-splines of the given order (k in the paper) on [-v_max,v_max]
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

    # Memory-maps the boundary tensor (N^5 entries) in the given file, which is read only when it is used
    function mmap_boundarytensor(filename::String,N::Int64)
        isfile(filename) || error("Boundary tensor $(filename) not found (compute it with boundarytensors3D_full.jl)")
        filesize(filename) == 8*N^5 || error("$(filename) has $(filesize(filename)) bytes, expected $(8*N^5) for N = $(N)")
        return open(io -> Mmap.mmap(io,Array{Float64,5},(N,N,N,N,N)),filename,"r")
    end

    # Memory-mapped boundary tensors of the face v_z = v_min for φ and ψ, for the same B-splines in all directions
    function load_boundarytensors_rosbluth_full(BSplines::mySplines.BSplines3D,loaddir::String,order::Int64,v_max::Float64)
        N = BSplines.bsplines_comp1.B.N
        @assert (N == BSplines.bsplines_comp2.B.N) && (N == BSplines.bsplines_comp3.B.N) "[ERROR] The full face boundary tensors assume the same B-splines in all directions"
        Tphi = mmap_boundarytensor(boundaryfull_filename(loaddir,"Tphi_xy0",order,v_max,N),N)
        Tpsi = mmap_boundarytensor(boundaryfull_filename(loaddir,"Tpsi_xy0",order,v_max,N),N)
        return (BoundaryTensors3D_Rosbluth_Face(Tphi),BoundaryTensors3D_Rosbluth_Face(Tpsi))
    end

    # Coefficients of the boundary B-splines of u = φ_{i} or ψ_{i} (sec:boundarycoefs), written into the boundary entries of outcoefs,
    # for the boundary values u(v) = c ∫ A(|v-v'|) f_{i}(v') dv' (eq:poisson_vspace), where incoefs are the B-spline coefficients of f_{i}.
    # For each of the six faces, the right-hand side d_{l',l} = Σ_{k1,k2,k3} T_{l',l,k1,k2,k3} f_{k1,k2,k3} (eq:mass_surface2) is computed,
    # then the mass matrix system (M⊗M) u = c d is solved (eq:mass_surface). In the paper, c is part of T and d
    function compute_boundcoefs!(outcoefs::AbstractArray{Float64,4},incoefs::AbstractArray{Float64,4},BoundTensors::InhomoDirichlet.BoundaryTensors3D_Rosbluth_NoSymm,GalerkinMatrices::mySplines.GalerkinMatrices3D,c::Float64)

        T_xy0 = BoundTensors.T_xy0
        T_xyN = BoundTensors.T_xyN
        T_x0z = BoundTensors.T_x0z
        T_xNz = BoundTensors.T_xNz
        T_0yz = BoundTensors.T_0yz
        T_Nyz = BoundTensors.T_Nyz
        Mx = GalerkinMatrices.Mcomp1
        My = GalerkinMatrices.Mcomp2
        Mz = GalerkinMatrices.Mcomp3

        TensorOperations.@tensor begin
            d_xy0[lp,l,i] := T_xy0[lp,l,k1,k2,k3] * incoefs[k1,k2,k3,i]
            d_xyN[lp,l,i] := T_xyN[lp,l,k1,k2,k3] * incoefs[k1,k2,k3,i]
            d_x0z[lp,l,i] := T_x0z[lp,l,k1,k2,k3] * incoefs[k1,k2,k3,i]
            d_xNz[lp,l,i] := T_xNz[lp,l,k1,k2,k3] * incoefs[k1,k2,k3,i]
            d_0yz[lp,l,i] := T_0yz[lp,l,k1,k2,k3] * incoefs[k1,k2,k3,i]
            d_Nyz[lp,l,i] := T_Nyz[lp,l,k1,k2,k3] * incoefs[k1,k2,k3,i]
        end

        outcoefs_xy0 = c*mySplines.sptdm(d_xy0,Mx,My)
        outcoefs_xyN = c*mySplines.sptdm(d_xyN,Mx,My)
        outcoefs_x0z = c*mySplines.sptdm(d_x0z,Mx,Mz)
        outcoefs_xNz = c*mySplines.sptdm(d_xNz,Mx,Mz)
        outcoefs_0yz = c*mySplines.sptdm(d_0yz,My,Mz)
        outcoefs_Nyz = c*mySplines.sptdm(d_Nyz,My,Mz)

        boundcoefs = (outcoefs_xy0,outcoefs_xyN,outcoefs_x0z,outcoefs_xNz,outcoefs_0yz,outcoefs_Nyz) 
        assign_boundcoefs!(outcoefs,boundcoefs)
    end

    # The same with the boundary tensors of the two faces v_z = v_min, v_max only: the others are permutations of their indices
    function compute_boundcoefs!(outcoefs::AbstractArray{Float64,4},incoefs::AbstractArray{Float64,4},BoundTensors::InhomoDirichlet.BoundaryTensors3D_Rosbluth_Symm,GalerkinMatrices::mySplines.GalerkinMatrices3D,c::Float64)

        T_xy0 = BoundTensors.T_xy0
        T_xyN = BoundTensors.T_xyN
        T_x0z = PermutedDimsArray(T_xy0,[1,2,3,5,4])
        T_xNz = PermutedDimsArray(T_xyN,[1,2,3,5,4])
        T_0yz = PermutedDimsArray(T_xy0,[2,1,5,4,3])
        T_Nyz = PermutedDimsArray(T_xyN,[2,1,5,4,3])

        Mx = GalerkinMatrices.Mcomp1
        My = GalerkinMatrices.Mcomp2
        Mz = GalerkinMatrices.Mcomp3

        TensorOperations.@tensor begin
            d_xy0[lp,l,i] := T_xy0[lp,l,k1,k2,k3] * incoefs[k1,k2,k3,i]
            d_xyN[lp,l,i] := T_xyN[lp,l,k1,k2,k3] * incoefs[k1,k2,k3,i]
            d_x0z[lp,l,i] := T_x0z[lp,l,k1,k2,k3] * incoefs[k1,k2,k3,i]
            d_xNz[lp,l,i] := T_xNz[lp,l,k1,k2,k3] * incoefs[k1,k2,k3,i]
            d_0yz[lp,l,i] := T_0yz[lp,l,k1,k2,k3] * incoefs[k1,k2,k3,i]
            d_Nyz[lp,l,i] := T_Nyz[lp,l,k1,k2,k3] * incoefs[k1,k2,k3,i]
        end

        outcoefs_xy0 = c*mySplines.sptdm(d_xy0,Mx,My)
        outcoefs_xyN = c*mySplines.sptdm(d_xyN,Mx,My)
        outcoefs_x0z = c*mySplines.sptdm(d_x0z,Mx,Mz)
        outcoefs_xNz = c*mySplines.sptdm(d_xNz,Mx,Mz)
        outcoefs_0yz = c*mySplines.sptdm(d_0yz,My,Mz)
        outcoefs_Nyz = c*mySplines.sptdm(d_Nyz,My,Mz)

        boundcoefs = (outcoefs_xy0,outcoefs_xyN,outcoefs_x0z,outcoefs_xNz,outcoefs_0yz,outcoefs_Nyz)
        assign_boundcoefs!(outcoefs,boundcoefs)
    end

    # The same with the boundary tensor of the face v_z = v_min only
    function compute_boundcoefs!(outcoefs::AbstractArray{Float64,4},incoefs::AbstractArray{Float64,4},BoundTensors::InhomoDirichlet.BoundaryTensors3D_Rosbluth_Face,GalerkinMatrices::mySplines.GalerkinMatrices3D,c::Float64)
        # Same faces as for BoundaryTensors3D_Rosbluth_Symm, i.e. T_xyN[lp,l,k1,k2,k3] = T_xy0[lp,l,k1,k2,N+1-k3],
        # T_x0z = T_xy0[lp,l,k1,k3,k2], T_xNz = T_xyN[lp,l,k1,k3,k2], T_0yz = T_xy0[l,lp,k3,k2,k1] and
        # T_Nyz = T_xyN[l,lp,k3,k2,k1]. Each face is written as T_xy0 applied to reordered coefficients f',
        # so that all six faces need a single pass over T_xy0: one product of the (N^2,N^3) matricization
        # with the (N^3,6r) matrix of reordered coefficients
        T = BoundTensors.T_xy0
        (N,_,_,_,_) = size(T)
        (Nx,Ny,Nz,r) = size(incoefs)
        @assert (Nx == N) && (Ny == N) && (Nz == N)
        R = N:-1:1
        fs = zeros(N,N,N,r,6)
        for i = 1:r
            f = view(incoefs,:,:,:,i)
            fs[:,:,:,i,1] .= f                                    # xy0
            fs[:,:,:,i,2] .= view(f,:,:,R)                        # xyN
            fs[:,:,:,i,3] .= permutedims(f,(1,3,2))               # x0z: f'[k1,k2,k3] = f[k1,k3,k2]
            fs[:,:,:,i,4] .= permutedims(view(f,:,R,:),(1,3,2))   # xNz: f'[k1,k2,k3] = f[k1,N+1-k3,k2]
            fs[:,:,:,i,5] .= permutedims(f,(3,2,1))               # 0yz: f'[k1,k2,k3] = f[k3,k2,k1]
            fs[:,:,:,i,6] .= permutedims(view(f,R,:,:),(3,2,1))   # Nyz: f'[k1,k2,k3] = f[N+1-k3,k2,k1]
        end
        d = reshape(reshape(T,(N^2,N^3))*reshape(fs,(N^3,6*r)),(N,N,r,6))
        d_xy0 = d[:,:,:,1]
        d_xyN = d[:,:,:,2]
        d_x0z = d[:,:,:,3]
        d_xNz = d[:,:,:,4]
        d_0yz = permutedims(d[:,:,:,5],(2,1,3))
        d_Nyz = permutedims(d[:,:,:,6],(2,1,3))

        Mx = GalerkinMatrices.Mcomp1
        My = GalerkinMatrices.Mcomp2
        Mz = GalerkinMatrices.Mcomp3
        outcoefs_xy0 = c*mySplines.sptdm(d_xy0,Mx,My)
        outcoefs_xyN = c*mySplines.sptdm(d_xyN,Mx,My)
        outcoefs_x0z = c*mySplines.sptdm(d_x0z,Mx,Mz)
        outcoefs_xNz = c*mySplines.sptdm(d_xNz,Mx,Mz)
        outcoefs_0yz = c*mySplines.sptdm(d_0yz,My,Mz)
        outcoefs_Nyz = c*mySplines.sptdm(d_Nyz,My,Mz)

        boundcoefs = (outcoefs_xy0,outcoefs_xyN,outcoefs_x0z,outcoefs_xNz,outcoefs_0yz,outcoefs_Nyz)
        assign_boundcoefs!(outcoefs,boundcoefs)
    end

    # Writes the coefficients of the six faces into the boundary entries of outcoefs. Edges and corners belong to several faces, of
    # which one is used. In the names, 0 and N stand for the first and last B-spline in a direction, "in" for the inner ones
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

    # Solves the Poisson equations with inhomogeneous Dirichlet boundary conditions (eq:inhomopoisson_tensorsys) for all r right-hand sides.
    # On entry, coefs contains the boundary coefficients (compute_boundcoefs!); its inner entries are overwritten with the solution.
    # rhs_ininin is the right-hand side without the boundary term b, coefs_init is the initial value of the CG method
    function solve_inhomogenous_poisson!(coefs::AbstractArray{Float64,4},rhs_ininin::AbstractArray{Float64,4},GalerkinMatrices_v::mySplines.GalerkinMatrices3D,coefs_init::AbstractArray{Float64,4},apply_op::Function,tol::Float64,maxiters::Int64)
        r = size(coefs)[end]
        for i2 = 1:r
            solve_inhomogenous_poisson!(i2,coefs,rhs_ininin,GalerkinMatrices_v,coefs_init,apply_op,tol,maxiters)
        end
    end

    # The same for a single right-hand side i2: subtracts the boundary term b and calls the CG method (alg:conjgrad_tensorsys)
    function solve_inhomogenous_poisson!(i2::Int64,coefs::AbstractArray{Float64,4},rhs_ininin::AbstractArray{Float64,4},GalerkinMatrices::mySplines.GalerkinMatrices3D,coefs_init::AbstractArray{Float64,4},apply_op::Function,tol::Float64,maxiters::Int64)

        (Nx,Ny,Nz,_) = size(coefs)

        coefs_inin0 = view(coefs, 2:Nx-1, 2:Ny-1, 1     , i2)
        coefs_ininN = view(coefs, 2:Nx-1, 2:Ny-1, Nz    , i2)
        coefs_in0in = view(coefs, 2:Nx-1, 1     , 2:Nz-1, i2)
        coefs_inNin = view(coefs, 2:Nx-1, Ny    , 2:Nz-1, i2)
        coefs_0inin = view(coefs, 1     , 2:Ny-1, 2:Nz-1, i2)
        coefs_Ninin = view(coefs, Nx    , 2:Ny-1, 2:Nz-1, i2)
        coefs_in00  = view(coefs, 2:Nx-1, 1     , 1     , i2)
        coefs_in0N  = view(coefs, 2:Nx-1, 1     , Nz    , i2)
        coefs_inN0  = view(coefs, 2:Nx-1, Ny    , 1     , i2)
        coefs_inNN  = view(coefs, 2:Nx-1, Ny    , Nz    , i2)
        coefs_0in0  = view(coefs, 1     , 2:Ny-1, 1     , i2)
        coefs_0inN  = view(coefs, 1     , 2:Ny-1, Nz    , i2)
        coefs_Nin0  = view(coefs, Nx    , 2:Ny-1, 1     , i2)
        coefs_NinN  = view(coefs, Nx    , 2:Ny-1, Nz    , i2)
        coefs_00in  = view(coefs, 1     , 1     , 2:Nz-1, i2)
        coefs_0Nin  = view(coefs, 1     , Ny    , 2:Nz-1, i2)
        coefs_N0in  = view(coefs, Nx    , 1     , 2:Nz-1, i2)
        coefs_NNin  = view(coefs, Nx    , Ny    , 2:Nz-1, i2)
        coefs_000   = coefs[1 , 1 , 1 , i2]
        coefs_00N   = coefs[1 , 1 , Nz, i2]
        coefs_0N0   = coefs[1 , Ny, 1 , i2]
        coefs_N00   = coefs[Nx, 1 , 1 , i2]
        coefs_0NN   = coefs[1 , Ny, Nz, i2]
        coefs_NN0   = coefs[Nx, Ny, 1 , i2]
        coefs_N0N   = coefs[Nx, 1 , Nz, i2]
        coefs_NNN   = coefs[Nx, Ny, Nz, i2]

        rhs_bound = InhomoDirichlet.compute_boundterm_poisson(coefs_inin0,coefs_ininN,coefs_in0in,coefs_inNin,coefs_0inin,coefs_Ninin,coefs_in00,coefs_in0N,coefs_inN0,coefs_inNN,coefs_0in0,coefs_0inN,coefs_Nin0,coefs_NinN,coefs_00in,coefs_0Nin,coefs_N0in,coefs_NNin,coefs_000,coefs_00N,coefs_0N0,coefs_N00,coefs_0NN,coefs_N0N,coefs_NN0,coefs_NNN,GalerkinMatrices)
        rhs_i2 = rhs_ininin[:,:,:,i2] .- rhs_bound

        coefs[2:Nx-1,2:Ny-1,2:Nz-1,i2] .= mySplines.conjugate_gradient(coefs_init[:,:,:,i2],rhs_i2,GalerkinMatrices;apply_operator=apply_op,tol=tol,maxiters=maxiters)
    end

    # Boundary term b_{l1',l2',l3'} on the right-hand side of eq:inhomopoisson_tensorsys, size (Nx-2,Ny-2,Nz-2): the operator
    # S⊗M⊗M + M⊗S⊗M + M⊗M⊗S applied to the coefficients u of the boundary B-splines, i.e. the sum over the 6 faces, 12 edges and
    # 8 corners (names as in assign_boundcoefs!)
    function compute_boundterm_poisson(u_inin0::AbstractMatrix{Float64},u_ininN::AbstractMatrix{Float64},u_in0in::AbstractMatrix{Float64},u_inNin::AbstractMatrix{Float64},
                                       u_0inin::AbstractMatrix{Float64},u_Ninin::AbstractMatrix{Float64},u_in00::AbstractVector{Float64},u_in0N::AbstractVector{Float64},
                                       u_inN0::AbstractVector{Float64},u_inNN::AbstractVector{Float64},u_0in0::AbstractVector{Float64},u_0inN::AbstractVector{Float64},
                                       u_Nin0::AbstractVector{Float64},u_NinN::AbstractVector{Float64},u_00in::AbstractVector{Float64},u_0Nin::AbstractVector{Float64},
                                       u_N0in::AbstractVector{Float64},u_NNin::AbstractVector{Float64},u_000::Float64,u_00N::Float64,u_0N0::Float64,u_N00::Float64,
                                       u_0NN::Float64,u_N0N::Float64,u_NN0::Float64,u_NNN::Float64,GalerkinMatrices::mySplines.GalerkinMatrices3D)

        Mx = GalerkinMatrices.Mcomp1
        My = GalerkinMatrices.Mcomp2
        Mz = GalerkinMatrices.Mcomp3
        Sx = GalerkinMatrices.Scomp1
        Sy = GalerkinMatrices.Scomp2
        Sz = GalerkinMatrices.Scomp3

        Nx = size(Mx)[1]
        Ny = size(My)[1]
        Nz = size(Mz)[1]
        inx = 2:Nx-1
        iny = 2:Ny-1 
        inz = 2:Nz-1 

        term_u_inin0 = reshape(ttt(Sx[inx,inx]*u_inin0*My[iny,iny]',Mz[inz,1]) .+ ttt(Mx[inx,inx]*u_inin0*Sy[iny,iny]',Mz[inz,1]) .+ ttt(Mx[inx,inx]*u_inin0*My[iny,iny]',Sz[inz,1]), ((Nx-2)*(Ny-2)*(Nz-2)))
        term_u_ininN = reshape(ttt(Sx[inx,inx]*u_ininN*My[iny,iny]',Mz[inz,Nz]) .+ ttt(Mx[inx,inx]*u_ininN*Sy[iny,iny]',Mz[inz,Nz]) .+ ttt(Mx[inx,inx]*u_ininN*My[iny,iny]',Sz[inz,Nz]), ((Nx-2)*(Ny-2)*(Nz-2)))
        term_u_in0in = reshape(PermutedDimsArray(ttt(Sx[inx,inx]*u_in0in*Mz[inz,inz]',My[iny,1]) .+ ttt(Mx[inx,inx]*u_in0in*Mz[inz,inz]',Sy[iny,1]) .+ ttt(Mx[inx,inx]*u_in0in*Sz[inz,inz]',My[iny,1]),[1,3,2]), ((Nx-2)*(Nz-2)*(Ny-2)))
        term_u_inNin = reshape(PermutedDimsArray(ttt(Sx[inx,inx]*u_inNin*Mz[inz,inz]',My[iny,Ny]) .+ ttt(Mx[inx,inx]*u_inNin*Mz[inz,inz]',Sy[iny,Ny]) .+ ttt(Mx[inx,inx]*u_inNin*Sz[inz,inz]',My[iny,Ny]),[1,3,2]), ((Nx-2)*(Nz-2)*(Ny-2)))
        term_u_0inin = reshape(PermutedDimsArray(ttt(My[iny,iny]*u_0inin*Mz[inz,inz]',Sx[inx,1]) .+ ttt(Sy[iny,iny]*u_0inin*Mz[inz,inz]',Mx[inx,1]) .+ ttt(My[iny,iny]*u_0inin*Sz[inz,inz]',Mx[inx,1]),[3,1,2]), ((Nx-2)*(Ny-2)*(Nz-2)))
        term_u_Ninin = reshape(PermutedDimsArray(ttt(My[iny,iny]*u_Ninin*Mz[inz,inz]',Sx[inx,Nx]) .+ ttt(Sy[iny,iny]*u_Ninin*Mz[inz,inz]',Mx[inx,Nx]) .+ ttt(My[iny,iny]*u_Ninin*Sz[inz,inz]',Mx[inx,Nx]),[3,1,2]), ((Nx-2)*(Ny-2)*(Nz-2)))
        term_u_in00 = kron(Mz[inz,1],kron(My[iny,1],Sx[inx,inx]*u_in00)) .+ kron(Mz[inz,1],kron(Sy[iny,1],Mx[inx,inx]*u_in00)) .+ kron(Sz[inz,1],kron(My[iny,1],Mx[inx,inx]*u_in00))
        term_u_in0N = kron(Mz[inz,Nz],kron(My[iny,1],Sx[inx,inx]*u_in0N)) .+ kron(Mz[inz,Nz],kron(Sy[iny,1],Mx[inx,inx]*u_in0N)) .+ kron(Sz[inz,Nz],kron(My[iny,1],Mx[inx,inx]*u_in0N))
        term_u_inN0 = kron(Mz[inz,1],kron(My[iny,Ny],Sx[inx,inx]*u_inN0)) .+ kron(Mz[inz,1],kron(Sy[iny,Ny],Mx[inx,inx]*u_inN0)) .+ kron(Sz[inz,1],kron(My[iny,Ny],Mx[inx,inx]*u_inN0))
        term_u_inNN = kron(Mz[inz,Nz],kron(My[iny,Ny],Sx[inx,inx]*u_inNN)) .+ kron(Mz[inz,Nz],kron(Sy[iny,Ny],Mx[inx,inx]*u_inNN)) .+ kron(Sz[inz,Nz],kron(My[iny,Ny],Mx[inx,inx]*u_inNN))
        term_u_0in0 = kron(Mz[inz,1],kron(My[iny,iny]*u_0in0,Sx[inx,1])) .+ kron(Mz[inz,1],kron(Sy[iny,iny]*u_0in0,Mx[inx,1])) .+ kron(Sz[inz,1],kron(My[iny,iny]*u_0in0,Mx[inx,1]))
        term_u_0inN = kron(Mz[inz,Nz],kron(My[iny,iny]*u_0inN,Sx[inx,1])) .+ kron(Mz[inz,Nz],kron(Sy[iny,iny]*u_0inN,Mx[inx,1])) .+ kron(Sz[inz,Nz],kron(My[iny,iny]*u_0inN,Mx[inx,1]))
        term_u_Nin0 = kron(Mz[inz,1],kron(My[iny,iny]*u_Nin0,Sx[inx,Nx])) .+ kron(Mz[inz,1],kron(Sy[iny,iny]*u_Nin0,Mx[inx,Nx])) .+ kron(Sz[inz,1],kron(My[iny,iny]*u_Nin0,Mx[inx,Nx]))
        term_u_NinN = kron(Mz[inz,Nz],kron(My[iny,iny]*u_NinN,Sx[inx,Nx])) .+ kron(Mz[inz,Nz],kron(Sy[iny,iny]*u_NinN,Mx[inx,Nx])) .+ kron(Sz[inz,Nz],kron(My[iny,iny]*u_NinN,Mx[inx,Nx]))
        term_u_00in = kron(Mz[inz,inz]*u_00in,kron(My[iny,1],Sx[inx,1])) .+ kron(Mz[inz,inz]*u_00in,kron(Sy[iny,1],Mx[inx,1])) .+ kron(Sz[inz,inz]*u_00in,kron(My[iny,1],Mx[inx,1]))
        term_u_0Nin = kron(Mz[inz,inz]*u_0Nin,kron(My[iny,Ny],Sx[inx,1])) .+ kron(Mz[inz,inz]*u_0Nin,kron(Sy[iny,Ny],Mx[inx,1])) .+ kron(Sz[inz,inz]*u_0Nin,kron(My[iny,Ny],Mx[inx,1]))
        term_u_N0in = kron(Mz[inz,inz]*u_N0in,kron(My[iny,1],Sx[inx,Nx])) .+ kron(Mz[inz,inz]*u_N0in,kron(Sy[iny,1],Mx[inx,Nx])) .+ kron(Sz[inz,inz]*u_N0in,kron(My[iny,1],Mx[inx,Nx]))
        term_u_NNin = kron(Mz[inz,inz]*u_NNin,kron(My[iny,Ny],Sx[inx,Nx])) .+ kron(Mz[inz,inz]*u_NNin,kron(Sy[iny,Ny],Mx[inx,Nx])) .+ kron(Sz[inz,inz]*u_NNin,kron(My[iny,Ny],Mx[inx,Nx]))
        term_u_000 = u_000*(kron(Mz[inz,1],kron(My[iny,1],Sx[inx,1])) .+ kron(Mz[inz,1],kron(Sy[iny,1],Mx[inx,1])) .+ kron(Sz[inz,1],kron(My[iny,1],Mx[inx,1])))
        term_u_00N = u_00N*(kron(Mz[inz,Nz],kron(My[iny,1],Sx[inx,1])) .+ kron(Mz[inz,Nz],kron(Sy[iny,1],Mx[inx,1])) .+ kron(Sz[inz,Nz],kron(My[iny,1],Mx[inx,1])))
        term_u_0N0 = u_0N0*(kron(Mz[inz,1],kron(My[iny,Ny],Sx[inx,1])) .+ kron(Mz[inz,1],kron(Sy[iny,Ny],Mx[inx,1])) .+ kron(Sz[inz,1],kron(My[iny,Ny],Mx[inx,1])))
        term_u_N00 = u_N00*(kron(Mz[inz,1],kron(My[iny,1],Sx[inx,Nx])) .+ kron(Mz[inz,1],kron(Sy[iny,1],Mx[inx,Nx])) .+ kron(Sz[inz,1],kron(My[iny,1],Mx[inx,Nx])))
        term_u_0NN = u_0NN*(kron(Mz[inz,Nz],kron(My[iny,Ny],Sx[inx,1])) .+ kron(Mz[inz,Nz],kron(Sy[iny,Ny],Mx[inx,1])) .+ kron(Sz[inz,Nz],kron(My[iny,Ny],Mx[inx,1])))
        term_u_NN0 = u_NN0*(kron(Mz[inz,1],kron(My[iny,Ny],Sx[inx,Nx])) .+ kron(Mz[inz,1],kron(Sy[iny,Ny],Mx[inx,Nx])) .+ kron(Sz[inz,1],kron(My[iny,Ny],Mx[inx,Nx])))
        term_u_N0N = u_N0N*(kron(Mz[inz,Nz],kron(My[iny,1],Sx[inx,Nx])) .+ kron(Mz[inz,Nz],kron(Sy[iny,1],Mx[inx,Nx])) .+ kron(Sz[inz,Nz],kron(My[iny,1],Mx[inx,Nx])))
        term_u_NNN = u_NNN*(kron(Mz[inz,Nz],kron(My[iny,Ny],Sx[inx,Nx])) .+ kron(Mz[inz,Nz],kron(Sy[iny,Ny],Mx[inx,Nx])) .+ kron(Sz[inz,Nz],kron(My[iny,Ny],Mx[inx,Nx])))

        b = term_u_inin0 .+ term_u_ininN .+ term_u_in0in .+
            term_u_inNin .+ term_u_0inin .+ term_u_Ninin .+ 
            term_u_in00 .+ term_u_in0N .+ term_u_inN0 .+ term_u_inNN .+
            term_u_0in0 .+ term_u_0inN .+ term_u_Nin0 .+ term_u_NinN .+
            term_u_00in .+ term_u_0Nin .+ term_u_N0in .+ term_u_NNin .+
            term_u_000 .+ term_u_00N .+ term_u_0N0 .+ term_u_N00 .+
            term_u_0NN .+ term_u_NN0 .+ term_u_N0N .+ term_u_NNN

        b = reshape(b,(Nx-2,Ny-2,Nz-2))
        return b
    end
end