module Initialize
    using ..LinearAlgebra
    using ..TensorToolbox
    using ..Structs
    using ..BSplineKit
    using ..mySplines
    using ..HelperFuncs

    function _init_domain_period(x_min::Float64,x_max::Float64,N::Int64)

        L = x_max - x_min
        dx = L/N
        x = collect(x_min:dx:x_max-dx)
        return (x,dx,L)
    end

    function init_domain_period(x_min::Float64,x_max::Float64,N::Int64)

        (x,dx,L) = _init_domain_period(x_min,x_max,N)
        domain = Structs.xDomain1D(x,dx,L,N)
        return domain
    end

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

    function _init_bsplines_knots(v_min::Float64,v_max::Float64,N_knots::Int64)

        L = v_max - v_min
        dv_knots = L/(N_knots-1)
        v_knots = collect(v_min:dv_knots:v_max)

        return (v_knots,dv_knots,L)
    end

    function init_bsplines(v_min::Float64,v_max::Float64,N_knots::Int64,
                           splineorder::Int64,boundconds)

        (v_knots,_,_) = _init_bsplines_knots(v_min,v_max,N_knots)

        BSplines = mySplines.compute_bsplines(v_knots,splineorder,boundconds)
        return BSplines
    end

    function init_bsplines(v_knots::AbstractVector{Float64},splineorder::Int64,boundconds)

        BSplines = mySplines.compute_bsplines(v_knots,splineorder,boundconds)
        return BSplines
    end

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

    function init_bsplines(comp1_knots::AbstractVector{Float64},splineorder_comp1::Int64,bconds_comp1,
                           comp2_knots::AbstractVector{Float64},splineorder_comp2::Int64,bconds_comp2,
                           comp3_knots::AbstractVector{Float64},splineorder_comp3::Int64,bconds_comp3)

        BSplines = mySplines.compute_bsplines(comp1_knots,comp2_knots,comp3_knots,splineorder_comp1,splineorder_comp2,splineorder_comp3,bconds_comp1,bconds_comp2,bconds_comp3)
        return BSplines
    end

    function _init_domain_nonperiod(v_min::Float64,v_max::Float64,bsplines::RecombinedBSplineBasis)

        v = collocation_points(bsplines)
        L = v_max - v_min
        N = length(v)
        dv = v[2:end] .- v[1:end-1]

        return (v,dv,L,N)
    end

    function init_domain_nonperiod(v_min::Float64,v_max::Float64,BSplines::mySplines.BSplines1D)

        (v,dv,L,N) = _init_domain_nonperiod(v_min,v_max,BSplines.bsplines)

        vdomain = Structs.vDomain1D(v,dv,L,N)
        return vdomain
    end

    function init_domain_nonperiod(comp1_min::Float64,comp1_max::Float64,comp2_min::Float64,comp2_max::Float64,
                                   comp3_min::Float64,comp3_max::Float64,BSplines::mySplines.BSplines3D)

        (comp1,dcomp1,Lcomp1,Ncomp1) = _init_domain_nonperiod(comp1_min,comp1_max,BSplines.bsplines_comp1)
        (comp2,dcomp2,Lcomp2,Ncomp2) = _init_domain_nonperiod(comp2_min,comp2_max,BSplines.bsplines_comp2)
        (comp3,dcomp3,Lcomp3,Ncomp3) = _init_domain_nonperiod(comp3_min,comp3_max,BSplines.bsplines_comp3)

        NDom = Ncomp1*Ncomp2*Ncomp3
        vdomain = Structs.vDomain3D(comp1,comp2,comp3,dcomp1,dcomp2,dcomp3,Lcomp1,Lcomp2,Lcomp3,Ncomp1,Ncomp2,Ncomp3,NDom)
        return vdomain
    end

    #function init_dynlowrank_coefs(fMu::Structs.fSVD3D)
    #    XMu = fMu.X
    #    VMucoefs = fMu.Vcoefs

    #    (Nx,Ny,Nz,r1) = size(XMu)
    #    (Nvx,Nvy,Nvz,r2) = size(VMucoefs)

    #    @assert r1 == r2

    #    e1Mu = zeros((3,r2,r2))
    #    e2Mu = zeros((3,r2,r2))
    #    f0 = zeros((3,Nx,Ny,Nz))
    #    e11Mu = zeros((r2,r2,r2))
    #    g0Mu = zeros((Nx,Ny,Nz,r2))
    #    CoefsXupdate = Structs.CoefficientsXupdate3D_oneColl(e1Mu,e2Mu,f0,e11Mu,g0Mu)

    #    e6Mu = zeros((3,r1,r1))
    #    f1Mu = zeros((3,r1,r1))
    #    e9Mu = zeros((r1,r1,r1))
    #    e10Mu = zeros((Nvx,Nvy,Nvz,r1,r1))
    #    g1Mu = zeros((Nvx,Nvy,Nvz,r1))
    #    CoefsVupdate = Structs.CoefficientsVupdate3D_oneColl(e6Mu,f1Mu,e9Mu,e10Mu,g1Mu)

    #    g2Mu = zeros((r1,r2))
    #    CoefsSupdate = Structs.CoefficientsSupdate3D_oneColl(e1Mu,e2Mu,e6Mu,f1Mu,e9Mu,e11Mu,g2Mu)

    #    return(CoefsXupdate,CoefsVupdate,CoefsSupdate)
    #end

    function reinit_rosbluth!(f::Structs.fSVD3D_Rosbluth)
        Vcoefs = f.Vcoefs
        (N1,N2,N3,r) = size(Vcoefs)

        f.phicoefs = zeros((N1,N2,N3,r))
        f.psicoefs = zeros((N1,N2,N3,r))
    end

    function reinit_rosbluth!(f::Structs.fSVD3D_RosbluthDerivs)
        Vcoefs = f.Vcoefs
        (N1,N2,N3,r) = size(Vcoefs)

        HessPsiCoefs = f.HessPsiCoefs
        if typeof(HessPsiCoefs) == Structs.HessPsiCoefs_Symm
            (GradPhiCoefs_reinit,HessPsiCoefs_reinit) = init_rosbluthderivs(N1,N2,N3,r;hess_symm=true)
        else
            (GradPhiCoefs_reinit,HessPsiCoefs_reinit) = init_rosbluthderivs(N1,N2,N3,r;hess_symm=false)
        end

        f.GradPhiCoefs = GradPhiCoefs_reinit
        f.HessPsiCoefs = HessPsiCoefs_reinit
    end

    function init_rosbluthderivs(N1::Int64,N2::Int64,N3::Int64,r::Int64;hess_symm=true::Bool)

        gradphi1coefs = zeros((N1,N2,N3,r))
        gradphi2coefs = zeros((N1,N2,N3,r))
        gradphi3coefs = zeros((N1,N2,N3,r))
        GradPhiCoefs = Structs.GradPhiCoefs(gradphi1coefs,gradphi2coefs,gradphi3coefs)

        if hess_symm
            hesspsi11coefs = zeros((N1,N2,N3,r)); hesspsi12coefs = zeros((N1,N2,N3,r)); hesspsi13coefs = zeros((N1,N2,N3,r))
            hesspsi22coefs = zeros((N1,N2,N3,r)); hesspsi23coefs = zeros((N1,N2,N3,r))
            hesspsi33coefs = zeros((N1,N2,N3,r))
            HessPsiCoefs = Structs.HessPsiCoefs_Symm(hesspsi11coefs,hesspsi12coefs,hesspsi13coefs,
                                                     hesspsi22coefs,hesspsi23coefs,hesspsi33coefs)
        else
            hesspsi11coefs = zeros((N1,N2,N3,r));  hesspsi12coefs = zeros((N1,N2,N3,r));  hesspsi13coefs = zeros((N1,N2,N3,r));
            hesspsi21coefs = zeros((N1,N2,N3,r));  hesspsi22coefs = zeros((N1,N2,N3,r));  hesspsi23coefs = zeros((N1,N2,N3,r));
            hesspsi31coefs = zeros((N1,N2,N3,r));  hesspsi32coefs = zeros((N1,N2,N3,r));  hesspsi33coefs = zeros((N1,N2,N3,r));
            HessPsiCoefs = Structs.HessPsiCoefs_NoSymm(hesspsi11coefs,hesspsi12coefs,hesspsi13coefs,
                                                       hesspsi21coefs,hesspsi22coefs,hesspsi23coefs,
                                                       hesspsi31coefs,hesspsi32coefs,hesspsi33coefs)
        end

        return (GradPhiCoefs,HessPsiCoefs)
    end

    function compute_fInit(x::Vector{Float64},v::Vector{Float64},funcx::Function,funcv::Function)

        fx = funcx.(x)
        fv = funcv.(v)

        fInit = fx.*fv'
        return fInit
    end

    function compute_fInit(x::Vector{Float64},y::Vector{Float64},z::Vector{Float64},vx::Vector{Float64},vy::Vector{Float64},vz::Vector{Float64},
                           funcx::Function,funcv::Function)

        fx = funcx(x,y,z)
        fv = funcv(vx,vy,vz)

        fInit = fx .* reshape(fv,(1,1,1,size(fv)...))
        return fInit
    end

    function compute_fInit_svd(x::Vector{Float64},v::Vector{Float64},r::Int64,funcx::Function,funcv::Function,
                               BSplines_v::mySplines.BSplines1D,GalerkinMatrices_v::mySplines.GalerkinMatrices1D;polydeg = nothing::Union{Nothing,Int64})

        Nx = length(x)
        Nv = length(v)

        BSplines_v = BSplines_v.bsplines
        Mv = GalerkinMatrices_v.M00

        fx = funcx.(x) # shape (Nx,)
        X = [fx zeros((Nx,r-1))] # shape (Nx,rx)
        QRX = LinearAlgebra.qr(X)
        (X,Sx) = (Matrix(QRX.Q),Matrix(QRX.R))

        b = galerkin_projection(funcv,BSplines_v)
        Vcoefs = Mv\b
        Vcoefs = [Vcoefs zeros((Nv,r-1))] # shape (Nv,rv)
        (Vcoefs,Sv) = mySplines.qr(Vcoefs,GalerkinMatrices_v)

        S = Sx*transpose(Sv) # shape (rx,rv)

        return (X,Vcoefs,S)
    end

    function compute_fInit_svd(xdomain::Structs.xDomain3D,vdomain::Structs.vDomain3D,r::Int64,funcx::Function,funcv::Function,
                               bsplines::mySplines.NTuple{3,RecombinedBSplineBasis},quadpoints::NTuple{3,Vector{Float64}},
                               quadweights::NTuple{3,Vector{Float64}},GalerkinMatrices_v::mySplines.GalerkinMatrices3D,
                               kap::Int64,m::Float64;rosbluth_derivs=false::Bool,hess_symm=true::Bool)

        (X,Vcoefs,PhiCoefs,PsiCoefs,S) = compute_fInit_svd(xdomain,vdomain,r,funcx,funcv,bsplines,quadpoints,quadweights,GalerkinMatrices_v;rosbluth_derivs=rosbluth_derivs,hess_symm=hess_symm)
        (Nx,Ny,Nz,_) = size(X)
        (Nvx,Nvy,Nvz,_) = size(Vcoefs)
        NxDom = Nx*Ny*Nz
        NvDom = Nvx*Nvy*Nvz
        if rosbluth_derivs
            fInit_svd = Structs.fSVD3D_RosbluthDerivs(S,X,Vcoefs,PhiCoefs,PsiCoefs,r,Nx,Ny,Nz,NxDom,Nvx,Nvy,Nvz,NvDom,kap,m)
        else
            fInit_svd = Structs.fSVD3D_Rosbluth(S,X,Vcoefs,PhiCoefs,PsiCoefs,r,Nx,Ny,Nz,NxDom,Nvx,Nvy,Nvz,NvDom,kap,m)
        end

        return fInit_svd
    end

    function compute_fInit_svd(xdomain::Structs.xDomain3D,vdomain::Structs.vDomain3D,r::Int64,funcx::Function,funcv::Function,
                               bsplines::mySplines.NTuple{3,RecombinedBSplineBasis},quadpoints::NTuple{3,Vector{Float64}},
                               quadweights::NTuple{3,Vector{Float64}},GalerkinMatrices_v::mySplines.GalerkinMatrices3D;
                               rosbluth_derivs=false::Bool,hess_symm=true::Bool)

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

        Mvx = GalerkinMatrices_v.Mcomp1_00
        Mvy = GalerkinMatrices_v.Mcomp2_00
        Mvz = GalerkinMatrices_v.Mcomp3_00

        fx = reshape(funcx(x,y,z),(NxDom,1))
        X = [fx zeros((NxDom,r-1))] # shape (Nx*Ny*Nz,rx)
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
            b = reshape(mySplines.integrate_bsplines_gaussquad(funcv,bsplines,quadpoints,quadweights),(Nvx,Nvy,Nvz,1))
            Vcoefs = reshape(mySplines.sptdm(b,Mvx,Mvy,Mvz),(NvDom,1)) # shape (Nvx*Nvy*Nvz,1)
        end
        Vcoefs = [Vcoefs zeros((NvDom,r-1))] # shape (Nvx*Nvy*Nvz,rv)
        Vcoefs = reshape(Vcoefs,(Nvx,Nvy,Nvz,r)) # shape (Nvx,Nvy,Nvz,rv)
        (Vcoefs,Sv) = mySplines.qr(Vcoefs,GalerkinMatrices_v)
        if rosbluth_derivs
            (PhiCoefs,PsiCoefs) = init_rosbluthderivs(Nvx,Nvy,Nvz,r;hess_symm=hess_symm)
        else
            PhiCoefs = zeros(size(Vcoefs))
            PsiCoefs = zeros(size(Vcoefs))
        end

        S = Sx*Sv' # shape (rx,rv)

        return (X,Vcoefs,PhiCoefs,PsiCoefs,S)
    end

    function compute_fx(x::Real,alpha::Real,a::Real)
        fx = 1 + alpha*cos(a*x)
        return fx
    end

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

    function compute_fx2(x::Vector{N},y::Vector{N},z::Vector{N},
                         alpha::Real,beta::Real,gamma::Real,a::Real,b::Real,c::Real) where N <: Real

        Nx = length(x)
        Ny = length(y)
        Nz = length(z)

        x = reshape(x,(Nx,1,1))
        y = reshape(y,(1,Ny,1))
        z = reshape(z,(1,1,Nz))

        fx = (1 .+ alpha*sin.(a*x) .+ beta*sin.(b*y) .+ gamma*sin.(c*z))
        return fx
    end

    function compute_fv1(v::Real,m::Real)
        fv = sqrt(0.5*m/pi)*exp(-0.5*m*v^2)
        return fv
    end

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

    function compute_fv2(vx::Vector{N},vy::Vector{N},vz::Vector{N},m::Real) where N <: Real

        Nvx = length(vx)
        Nvy = length(vy)
        Nvz = length(vz)

        vx = reshape(vx,(Nvx,1,1))
        vy = reshape(vy,(1,Nvy,1))
        vz = reshape(vz,(1,1,Nvz))

        fv = (m/(12*sqrt(2)*pi^(1.5))) * exp.(-0.5*m*vx.^2).*(1 .+ 5*vx.^2) .* exp.(-0.5*m*(vy.^2 .+ vz.^2))
        return fv
    end

    function compute_fv3(vx::Vector{N},vy::Vector{N},vz::Vector{N},
                         ux::Real,uy::Real,uz::Real,m::Real) where N <: Real

        Nvx = length(vx)
        Nvy = length(vy)
        Nvz = length(vz)

        vx = reshape(vx,(Nvx,1,1))
        vy = reshape(vy,(1,Nvy,1))
        vz = reshape(vz,(1,1,Nvz))

        fvx = exp.(-0.5*m*(vx.-ux).^2) .+ exp.(-0.5*m*(vx.+ux).^2)
        fvy = exp.(-0.5*m*(vy.-uy).^2) .+ exp.(-0.5*m*(vy.+uy).^2)
        fvz = exp.(-0.5*m*(vz.-uz).^2) .+ exp.(-0.5*m*(vz.+uz).^2)
        fv = ((0.5*m/pi)^(1.5)/8)*fvx.*fvy.*fvz
        return fv
    end

    function compute_fv4(v::Real,coefs::Vector{N},modes::Vector{N},gamm::Real,D::Real) where N <: Real
        fv = HelperFuncs.compute_W0(v,coefs,modes,gamm,D)
        return fv
    end

    #function compute_gInit(xdomain::Structs.Domain2D,vdomain::Structs.Domain2D,kap1::Int64,kap2::Int64,m1::Float64,m2::Float64,alpha1::Float64,beta1::Float64,a1::Float64,b1::Float64,alpha2::Float64,beta2::Float64,a2::Float64,b2::Float64,gam::Float64,epsl::Float64)

    #    x = xdomain.comp1
    #    y = xdomain.comp2
    #    Nx = xdomain.Ncomp1
    #    Ny = xdomain.Ncomp2
    #    NxDom = xdomain.NDom

    #    v = vdomain.comp1
    #    w = vdomain.comp2
    #    Nv = vdomain.Ncomp1
    #    Nw = vdomain.Ncomp2
    #    NvDom = vdomain.NDom

    #    gx1_p1 = 1 .+ alpha1*cos.(a1*x) .+ beta1*cos.(b1*transpose(y))
    #    gx1_p2 = 1 .+ alpha2*cos.(a2*x) .+ beta2*cos.(b2*transpose(y))
    #    gx1 = ttt(gx1_p1,gx1_p2)
    #    gx1 = reshape(gx1,(NxDom,NxDom))
    #    gx2 = kap1*kap2*gam*ttt(exp.(-epsl^2*(x.-transpose(x)).^2/2),exp.(-epsl^2*(y.-transpose(y)).^2/2))
    #    gx2 = permutedims(gx2,[1,3,2,4])
    #    gx2 = reshape(gx2,(NxDom,NxDom))
    #    #gx2 = ones((NxDom,NxDom))
    #        
    #    gv1_p1 = m1/(2*pi)*exp.(-(m1*(v.+transpose(w)).^2)/2)
    #    gv1_p2 = m2/(2*pi)*exp.(-(m2*(v.+transpose(w)).^2)/2)
    #    gv1 = ttt(gv1_p1,gv1_p2)
    #    gv1 = reshape(gv1,(NvDom,NvDom))
    #        
    #    gx1gx2gv1 = ttt(gx1.*gx2,gv1)
    #    gx1gx2gv1 = permutedims(gx1gx2gv1,[1,3,2,4])
    #        
    #    gx3_comp1 = x .- transpose(x)
    #    gx3_comp2 = y .- transpose(y)
    #    gv2_comp1 = v .- transpose(v)
    #    gv2_comp2 = w .- transpose(w)
    #        
    #    gx3gv2_term1 = ttt(gx3_comp1,gv2_comp1)
    #    gx3gv2_term2 = ttt(gx3_comp2,gv2_comp2)
    #    gx3gv2 = zeros((Nx,Nx,Nv,Nv,Ny,Ny,Nw,Nw))
    #    for j1 = 1:Ny
    #        for j2 = 1:Ny
    #            for j3 = 1:Nw
    #                for j4 = 1:Nw
    #                    gx3gv2[:,:,:,:,j1,j2,j3,j4] = gx3gv2_term1 .+ gx3gv2_term2[j1,j2,j3,j4]
    #                end
    #            end
    #        end
    #    end
    #    gx3gv2 = permutedims(gx3gv2,[1,5,2,6,3,7,4,8])
    #    gx3gv2 = reshape(gx3gv2,(NxDom,NxDom,NvDom,NvDom))
    #    gx3gv2 = permutedims(gx3gv2,[1,3,2,4])
    #    
    #    g = gx1gx2gv1.*gx3gv2

    #    return g
    #end

    #function compute_gInit_symmTuck(g0::Array{Float64,4},xdomain::Structs.Domain2D,vdomain::Structs.Domain2D,r1::Int64,r2::Int64,kap1::Int64,kap2::Int64,m1::Float64,m2::Float64)

    #    Nx = xdomain.Ncomp1
    #    Ny = xdomain.Ncomp2
    #    NxDom = xdomain.NDom
    #    Nv = vdomain.Ncomp1
    #    Nw = vdomain.Ncomp2
    #    NvDom = vdomain.NDom

    #    (C,Xt,Vt) = hosvd_symm(g0,r1,r2)
    #    Xt = reshape(Xt,(Nx,Ny,r1))
    #    Vt = reshape(Vt,(Nv,Nw,r2))

    #    g_struct = Structs.gSymmTuck2D(C,Xt,Vt,r1,r2,Nx,Ny,NxDom,Nv,Nw,NvDom,kap1,kap2,m1,m2)

    #    return g_struct
    #end

    #function compute_gInit_tuck(g0::Array{Float64,4},xdomain::Structs.Domain2D,vdomain::Structs.Domain2D,r1::Int64,r2::Int64,kap1::Int64,kap2::Int64,m1::Float64,m2::Float64)

    #    Nx = xdomain.Ncomp1
    #    Ny = xdomain.Ncomp2
    #    NxDom = xdomain.NDom
    #    Nv = vdomain.Ncomp1
    #    Nw = vdomain.Ncomp2
    #    NvDom = vdomain.NDom

    #    g0_tuck = hosvd(g0,reqrank=[r1,r2,r1,r2])
    #    C = g0_tuck.cten
    #    Xt1 = reshape(g0_tuck.fmat[1],(Nx,Ny,r1))
    #    Vt1 = reshape(g0_tuck.fmat[2],(Nv,Nw,r2))
    #    Xt2 = reshape(g0_tuck.fmat[3],(Nx,Ny,r1))
    #    Vt2 = reshape(g0_tuck.fmat[4],(Nv,Nw,r2))

    #    g_struct = Structs.gTuck2D(C,Xt1,Vt1,Xt2,Vt2,r1,r2,Nx,Ny,NxDom,Nv,Nw,NvDom,kap1,kap2,m1,m2)

    #    return g_struct
    #end

    #function hosvd_symm(A::Array{Float64,4},r1::Int64,r2::Int64)

    #    rowInd = [1]; colInds = [2,3,4]

    #    Mat1A = tenmat(A,row=rowInd,col=colInds)
    #    SVDMat1A = svd(Mat1A)
    #    U1 = SVDMat1A.U[:,1:r1]
    #    U1T = Matrix(transpose(U1))

    #    permInds = [2,1,4,3]
    #    Aperm = permutedims(A,permInds)
    #    Mat2A = tenmat(Aperm,row=rowInd,col=colInds)
    #    SVDMat2A = svd(Mat2A)
    #    U2 = SVDMat2A.U[:,1:r2]
    #    U2T = Matrix(transpose(U2))

    #    C = ttm(A,[U1T,U2T,U1T,U2T],[1,2,3,4])

    #    return (C,U1,U2)
    #end

end