module Initialize
    using ..LinearAlgebra
    using ..TensorToolbox
    using ..Structs
    using ..BSplineKit
    using ..mySplines
    using ..HelperFuncs

    # Equidistant grid with N points on the periodic interval [x_min,x_max): returns the points x, the spacing dx and the length L
    function _init_domain_period(x_min::Float64,x_max::Float64,N::Int64)

        L = x_max - x_min
        dx = L/N
        # Fixed length N: x_min:dx:x_max-dx loses the last point for some N due to rounding
        x = collect(range(x_min;step=dx,length=N))
        return (x,dx,L)
    end

    # Periodic domain in x, 1D (sec:discrete_x)
    function init_domain_period(x_min::Float64,x_max::Float64,N::Int64)

        (x,dx,L) = _init_domain_period(x_min,x_max,N)
        domain = Structs.xDomain1D(x,dx,L,N)
        return domain
    end

    # Periodic domain in x = (x,y,z), 3D (sec:discrete_x), with the limits and number of grid points for each direction
    function init_domain_period(comp1_min::Float64,comp1_max::Float64,Ncomp1::Int64,
                                comp2_min::Float64,comp2_max::Float64,Ncomp2::Int64,
                                comp3_min::Float64,comp3_max::Float64,Ncomp3::Int64)

        (comp1,dcomp1,Lcomp1) = _init_domain_period(comp1_min,comp1_max,Ncomp1)
        (comp2,dcomp2,Lcomp2) = _init_domain_period(comp2_min,comp2_max,Ncomp2)
        (comp3,dcomp3,Lcomp3) = _init_domain_period(comp3_min,comp3_max,Ncomp3)

        dDom = dcomp1*dcomp2*dcomp3
        NDom = Ncomp1*Ncomp2*Ncomp3
        domain = Structs.xDomain3D(comp1,comp2,comp3,dcomp1,dcomp2,dcomp3,dDom,Lcomp1,Lcomp2,Lcomp3,Ncomp1,Ncomp2,Ncomp3,NDom)
        return domain
    end

    # N_knots equidistant breakpoints on [v_min,v_max], i.e. the distinct knots in eq:knots. N_knots = N_v - k + 2 for N_v B-splines of order k
    function _init_bsplines_knots(v_min::Float64,v_max::Float64,N_knots::Int64)

        L = v_max - v_min
        dv_knots = L/(N_knots-1)
        v_knots = collect(v_min:dv_knots:v_max)

        return (v_knots,dv_knots,L)
    end

    # B-splines of order splineorder (k in the paper) on N_knots equidistant breakpoints, 1D
    function init_bsplines(v_min::Float64,v_max::Float64,N_knots::Int64,
                           splineorder::Int64,boundconds)

        (v_knots,_,_) = _init_bsplines_knots(v_min,v_max,N_knots)

        BSplines = mySplines.compute_bsplines(v_knots,splineorder,boundconds)
        return BSplines
    end

    # B-splines in the directions v_x, v_y, v_z (3D), each with its own limits, number of breakpoints, order and boundary conditions
    function init_bsplines(comp1_min::Float64,comp1_max::Float64,Ncomp1_knots::Int64,splineorder_comp1::Int64,
                           comp2_min::Float64,comp2_max::Float64,Ncomp2_knots::Int64,splineorder_comp2::Int64,
                           comp3_min::Float64,comp3_max::Float64,Ncomp3_knots::Int64,splineorder_comp3::Int64,
                           bconds_comp1,bconds_comp2,bconds_comp3)

        (comp1_knots,_,_) = _init_bsplines_knots(comp1_min,comp1_max,Ncomp1_knots)
        (comp2_knots,_,_) = _init_bsplines_knots(comp2_min,comp2_max,Ncomp2_knots)
        (comp3_knots,_,_) = _init_bsplines_knots(comp3_min,comp3_max,Ncomp3_knots)

        BSplines = mySplines.compute_bsplines(comp1_knots,comp2_knots,comp3_knots,splineorder_comp1,splineorder_comp2,splineorder_comp3,bconds_comp1,bconds_comp2,bconds_comp3)
        return BSplines
    end

    # Collocation points of the B-splines on [v_min,v_max]: returns the points v, their spacings dv, the length L and the number N = N_v of B-splines
    function _init_domain_nonperiod(v_min::Float64,v_max::Float64,bsplines::RecombinedBSplineBasis)

        v = collocation_points(bsplines)
        L = v_max - v_min
        N = length(v)
        dv = v[2:end] .- v[1:end-1]

        return (v,dv,L,N)
    end

    # Domain in v, 1D
    function init_domain_nonperiod(v_min::Float64,v_max::Float64,BSplines::mySplines.BSplines1D)

        (v,dv,L,N) = _init_domain_nonperiod(v_min,v_max,BSplines.bsplines)

        vdomain = Structs.vDomain1D(v,dv,L,N)
        return vdomain
    end

    # Domain in v = (v_x,v_y,v_z), 3D
    function init_domain_nonperiod(comp1_min::Float64,comp1_max::Float64,comp2_min::Float64,comp2_max::Float64,
                                   comp3_min::Float64,comp3_max::Float64,BSplines::mySplines.BSplines3D)

        (comp1,dcomp1,Lcomp1,Ncomp1) = _init_domain_nonperiod(comp1_min,comp1_max,BSplines.bsplines_comp1)
        (comp2,dcomp2,Lcomp2,Ncomp2) = _init_domain_nonperiod(comp2_min,comp2_max,BSplines.bsplines_comp2)
        (comp3,dcomp3,Lcomp3,Ncomp3) = _init_domain_nonperiod(comp3_min,comp3_max,BSplines.bsplines_comp3)

        NDom = Ncomp1*Ncomp2*Ncomp3
        vdomain = Structs.vDomain3D(comp1,comp2,comp3,dcomp1,dcomp2,dcomp3,Lcomp1,Lcomp2,Lcomp3,Ncomp1,Ncomp2,Ncomp3,NDom)
        return vdomain
    end

    # Sets the coefficients of the Rosenbluth potentials of f to zero, with the size of f.Vcoefs, i.e. for the current rank
    function reinit_rosbluth!(f::Structs.fSVD3D)
        Vcoefs = f.Vcoefs
        (N1,N2,N3,r) = size(Vcoefs)

        f.phicoefs = zeros((N1,N2,N3,r))
        f.psicoefs = zeros((N1,N2,N3,r))
    end

    # Values of the initial value f_0(x,v) = funcx(x) funcv(v) on the grid, size (Nx,Nv) (1D, for the tests)
    function compute_fInit(x::Vector{Float64},v::Vector{Float64},funcx::Function,funcv::Function)

        fx = funcx.(x)
        fv = funcv.(v)

        fInit = fx.*fv'
        return fInit
    end

    # Low-rank factors X, S, V of f_0(x,v) = funcx(x) funcv(v) in 1D, as in 3D (see below). Returns (X,Vcoefs,S)
    function compute_fInit_svd(x::Vector{Float64},v::Vector{Float64},r::Int64,funcx::Function,funcv::Function,
                               BSplines_v::mySplines.BSplines1D,GalerkinMatrices_v::mySplines.GalerkinMatrices1D;polydeg = nothing::Union{Nothing,Int64})

        Nx = length(x)
        Nv = length(v)

        BSplines_v = BSplines_v.bsplines
        Mv = GalerkinMatrices_v.M

        fx = funcx.(x) # shape (Nx,)
        X = [fx zeros((Nx,r-1))] # shape (Nx,r)
        QRX = LinearAlgebra.qr(X)
        (X,Sx) = (Matrix(QRX.Q),Matrix(QRX.R))

        rhs = galerkin_projection(funcv,BSplines_v)
        Vcoefs = Mv\rhs
        Vcoefs = [Vcoefs zeros((Nv,r-1))] # shape (Nv,r)
        (Vcoefs,Sv) = mySplines.qr(Vcoefs,GalerkinMatrices_v)

        S = Sx*transpose(Sv) # shape (r,r)

        return (X,Vcoefs,S)
    end

    # The same as Structs.fSVD3D for particles of charge kap and mass m, i.e. the initial value of a simulation in 3D
    function compute_fInit_svd(xdomain::Structs.xDomain3D,vdomain::Structs.vDomain3D,r::Int64,funcx::Function,funcv::Function,
                               bsplines::mySplines.NTuple{3,RecombinedBSplineBasis},quadpoints::NTuple{3,Vector{Float64}},
                               quadweights::NTuple{3,Vector{Float64}},GalerkinMatrices_v::mySplines.GalerkinMatrices3D,
                               kap::Int64,m::Float64)

        (X,Vcoefs,phicoefs,psicoefs,S) = compute_fInit_svd(xdomain,vdomain,r,funcx,funcv,bsplines,quadpoints,quadweights,GalerkinMatrices_v)
        (Nx,Ny,Nz,_) = size(X)
        (Nvx,Nvy,Nvz,_) = size(Vcoefs)
        NxDom = Nx*Ny*Nz
        NvDom = Nvx*Nvy*Nvz
        fInit_svd = Structs.fSVD3D(S,X,Vcoefs,phicoefs,psicoefs,r,Nx,Ny,Nz,NxDom,Nvx,Nvy,Nvz,NvDom,kap,m)

        return fInit_svd
    end

    # Low-rank factors of the initial value f_0(x,v) = funcx(x) funcv(v) in 3D (eq:f_lowrank). f_0 has rank 1; it is written with rank r by adding
    # zero columns, which the QR decompositions in x and v turn into orthonormal functions (with zero singular values).
    # Returns (X,Vcoefs,phicoefs,psicoefs,S), where the Rosenbluth potentials are set to zero
    function compute_fInit_svd(xdomain::Structs.xDomain3D,vdomain::Structs.vDomain3D,r::Int64,funcx::Function,funcv::Function,
                               bsplines::mySplines.NTuple{3,RecombinedBSplineBasis},quadpoints::NTuple{3,Vector{Float64}},
                               quadweights::NTuple{3,Vector{Float64}},GalerkinMatrices_v::mySplines.GalerkinMatrices3D)

        x = xdomain.comp1
        y = xdomain.comp2
        z = xdomain.comp3
        Nx = xdomain.Ncomp1
        Ny = xdomain.Ncomp2
        Nz = xdomain.Ncomp3
        NxDom = xdomain.NDom

        Nvx = vdomain.Ncomp1
        Nvy = vdomain.Ncomp2
        Nvz = vdomain.Ncomp3
        NvDom = vdomain.NDom

        (bsplinesvx,bsplinesvy,bsplinesvz) = bsplines
        splineordervx = BSplineKit.order(bsplinesvx) 
        splineordervy = BSplineKit.order(bsplinesvy) 
        splineordervz = BSplineKit.order(bsplinesvz) 
        @assert (splineordervx == splineordervy) && (splineordervy == splineordervz)
        splineorder = splineordervx

        Mvx = GalerkinMatrices_v.Mcomp1
        Mvy = GalerkinMatrices_v.Mcomp2
        Mvz = GalerkinMatrices_v.Mcomp3

        fx = reshape(funcx(x,y,z),(NxDom,1))
        X = [fx zeros((NxDom,r-1))] # shape (Nx*Ny*Nz,r)
        QRX = qr(X)
        (X,Sx) = (Matrix(QRX.Q),Matrix(QRX.R))
        X = reshape(X,(Nx,Ny,Nz,r))

        # Two ways to compute the B-splines coefficients are
        # by setting up and inverting the collocation matrix or
        # the mass matrix. B-splines of order 2 are equivalent to
        # linear langrange polynomials, which are nodal basis
        # functions and for which the collocation matrix is the identity.
        # Hence, for these B-splines, acquire the coefficients by setting
        # them equal to the function values directly. For B-splines
        # of higher order, compute the coefficients by inverting the mass matrix.
        if splineorder == 2
            vx_coll = bsplinesvx.B.t[2:end-1]
            vy_coll = bsplinesvy.B.t[2:end-1]
            vz_coll = bsplinesvz.B.t[2:end-1]
            Vcoefs = reshape(funcv(vx_coll,vy_coll,vz_coll),(NvDom,1)) # shape (Nvx*Nvy*Nvz,1)
        else
            rhs = reshape(mySplines.integrate_bsplines_gaussquad(funcv,bsplines,quadpoints,quadweights),(Nvx,Nvy,Nvz,1))
            Vcoefs = reshape(mySplines.sptdm(rhs,Mvx,Mvy,Mvz),(NvDom,1)) # shape (Nvx*Nvy*Nvz,1)
        end
        Vcoefs = [Vcoefs zeros((NvDom,r-1))] # shape (Nvx*Nvy*Nvz,r)
        Vcoefs = reshape(Vcoefs,(Nvx,Nvy,Nvz,r)) # shape (Nvx,Nvy,Nvz,r)
        (Vcoefs,Sv) = mySplines.qr(Vcoefs,GalerkinMatrices_v)
        phicoefs = zeros(size(Vcoefs))
        psicoefs = zeros(size(Vcoefs))

        S = Sx*Sv' # shape (r,r)

        return (X,Vcoefs,phicoefs,psicoefs,S)
    end

    # x-dependent factor 1 + α cos(a x) of the initial value in 1D
    function compute_fx(x::Real,alpha::Real,a::Real)
        fx = 1 + alpha*cos(a*x)
        return fx
    end

    # x-dependent factor 1 + α cos(a x) + β cos(b y) + γ cos(c z) of the initial values of linear Landau damping (eq:initialvalue_linearlandau:
    # α = β = γ, a = b = c) and the two-stream instability (eq:initialvalue_two-stream: γ = 0). α = β = γ = 0 gives a constant in x
    function compute_fx(x::Vector{N},y::Vector{N},z::Vector{N},
                        alpha::Real,beta::Real,gamma::Real,a::Real,b::Real,c::Real) where N <: Real

        Nx = length(x)
        Ny = length(y)
        Nz = length(z)

        x = reshape(x,(Nx,1,1))
        y = reshape(y,(1,Ny,1))
        z = reshape(z,(1,1,Nz))

        fx = (1 .+ alpha*cos.(a*x) .+ beta*cos.(b*y) .+ gamma*cos.(c*z))
        return fx
    end

    # Maxwellian (m/(2π))^(1/2) exp(-m v²/2) in 1D
    function compute_fv1(v::Real,m::Real)
        fv = sqrt(0.5*m/pi)*exp(-0.5*m*v^2)
        return fv
    end

    # Maxwellian (m/(2π))^(3/2) exp(-m |v|²/2) in 3D, the v-dependent factor in eq:initialvalue_linearlandau for m = 1
    function compute_fv1(vx::Vector{N},vy::Vector{N},vz::Vector{N},m::Real) where N <: Real

        Nvx = length(vx)
        Nvy = length(vy)
        Nvz = length(vz)

        vx = reshape(vx,(Nvx,1,1))
        vy = reshape(vy,(1,Nvy,1))
        vz = reshape(vz,(1,1,Nvz))

        fv = ((0.5*m/pi)^(1.5))*exp.(-0.5*m*(vx.^2 .+ vy.^2 .+ vz.^2))
        return fv
    end

    # Product over the directions of two Maxwellians shifted by ±v_0 = ±(v0x,v0y,v0z), normalized to mass 1: the v-dependent factor in
    # eq:initialvalue_two-stream for m = 1 and v0z = 0
    function compute_fv3(vx::Vector{N},vy::Vector{N},vz::Vector{N},
                         v0x::Real,v0y::Real,v0z::Real,m::Real) where N <: Real

        Nvx = length(vx)
        Nvy = length(vy)
        Nvz = length(vz)

        vx = reshape(vx,(Nvx,1,1))
        vy = reshape(vy,(1,Nvy,1))
        vz = reshape(vz,(1,1,Nvz))

        fvx = exp.(-0.5*m*(vx.-v0x).^2) .+ exp.(-0.5*m*(vx.+v0x).^2)
        fvy = exp.(-0.5*m*(vy.-v0y).^2) .+ exp.(-0.5*m*(vy.+v0y).^2)
        fvz = exp.(-0.5*m*(vz.-v0z).^2) .+ exp.(-0.5*m*(vz.+v0z).^2)
        fv = ((0.5*m/pi)^(1.5)/8)*fvx.*fvy.*fvz
        return fv
    end
end