using ..Test
using ..LinearAlgebra
using ..TensorToolbox
using ..BSplineKit
using ..Trapz
using ..Structs
using ..Fourier
using ..mySplines
using ..Initialize
using ..InnerProducts
using ..Coefficients
using ..TwoParticle
using ..Integrators

# Vanishing boundary values for phi and psi. The general type with six faces is needed if the number of B-splines differs between the directions.
# The tensors are only read, so that opposite faces share one array to save memory
function zero_boundarytensors(N1::Int64,N2::Int64,N3::Int64)
    T_xy = zeros(N1,N2,N1,N2,N3)
    T_xz = zeros(N1,N3,N1,N2,N3)
    T_yz = zeros(N2,N3,N1,N2,N3)
    return InhomoDirichlet.BoundaryTensors3D_Rosbluth_NoSymm(T_xy,T_xy,T_xz,T_xz,T_yz,T_yz)
end

# 3D counterpart of runtests_dynlowrank1D1D, with vanishing boundary values of the Rosenbluth potentials. The collision term is tested
# with exact values of e6 = <X,X X>, e5 = <V,C[V,V]> and the coefficients g1, g2, g3
runtests_dynlowrank3D3D(;tolerance=1e-3::Float64) = @testset verbose = true "[3D3D] TESTS FOR DYNLOWRANK WITH FOURIER AND B-SPLINES BASES" begin

    @testset "Initial value" begin

        m = 1.0; kappa = -1; a = 0.5; b = a; c = a; alpha = 0.01; beta = alpha; gamma = alpha
        x_min = 0.0; x_max = 2*pi/a
        y_min = 0.0; y_max = 2*pi/b
        z_min = 0.0; z_max = 2*pi/c

        v_min = -8.0; v_max = 8.0
        vx_min = v_min; vx_max = v_max
        vy_min = v_min; vy_max = v_max
        vz_min = v_min; vz_max = v_max

        N = 64
        Nx = N; Ny = N; Nz = N
        Nv_knots = 128
        Nvx_knots = Nv_knots; Nvy_knots = Nv_knots; Nvz_knots = Nv_knots
        splineorder = 4
        splineorder_vx = splineorder; splineorder_vy = splineorder; splineorder_vz = splineorder
        r = 4

        # Initial value f(x,v) = funcx(x)*funcv(v)
        funcx(x::Vector{Float64},y::Vector{Float64},z::Vector{Float64}) = Initialize.compute_fx(x,y,z,alpha,beta,gamma,a,b,c)
        funcv(vx::Vector{Float64},vy::Vector{Float64},vz::Vector{Float64}) = Initialize.compute_fv1(vx,vy,vz,m)

        xdomain = Initialize.init_domain_period(x_min,x_max,Nx,y_min,y_max,Ny,z_min,z_max,Nz)
        x = xdomain.comp1; y = xdomain.comp2; z = xdomain.comp3
        Nx = xdomain.Ncomp1; Ny = xdomain.Ncomp2; Nz = xdomain.Ncomp3; NxDom = xdomain.NDom
        Lx = xdomain.Lcomp1; Ly = xdomain.Lcomp2; Lz = xdomain.Lcomp3
        dx = xdomain.dcomp1; dy = xdomain.dcomp2; dz = xdomain.dcomp3; dxDom = xdomain.dDom

        boundcondsvx = Nothing()
        boundcondsvy = Nothing()
        boundcondsvz = Nothing()
        BSplines_v = Initialize.init_bsplines(vx_min,vx_max,Nvx_knots,splineorder_vx,
                                                vy_min,vy_max,Nvy_knots,splineorder_vy,
                                                vz_min,vz_max,Nvz_knots,splineorder_vz,
                                                boundcondsvx,boundcondsvy,boundcondsvz)
        bsplines_vx = BSplines_v.bsplines_comp1; bsplines_vy = BSplines_v.bsplines_comp2; bsplines_vz = BSplines_v.bsplines_comp3
        vdomain = Initialize.init_domain_nonperiod(v_min,v_max,v_min,v_max,v_min,v_max,BSplines_v)
        vx = vdomain.comp1; vy = vdomain.comp2; vz = vdomain.comp3
        Nvx = vdomain.Ncomp1; Nvy = vdomain.Ncomp2; Nvz = vdomain.Ncomp3; NvDom = vdomain.NDom
        dvx = vdomain.dcomp1; dvy = vdomain.dcomp2; dvz = vdomain.dcomp3
        Nvx_eval = 2*Nvx; Nvy_eval = Nvx_eval; Nvz_eval = Nvx_eval
        dvx_eval = (v_max-v_min)/(Nvx_eval-1); dvy_eval = (v_max-v_min)/(Nvy_eval-1); dvz_eval = (v_max-v_min)/(Nvz_eval-1)
        vx_eval = collect(v_min:dvx_eval:v_max); vy_eval = collect(v_min:dvy_eval:v_max); vz_eval = collect(v_min:dvz_eval:v_max)

        # Gaussian quadrature parameters
        Nvx_quad = cld(2*splineorder_vx-1,2); Nvy_quad = cld(2*splineorder_vy-1,2); Nvz_quad = cld(2*splineorder_vz-1,2)
        (vx_quad,vx_weights) = gausslegendre(Nvx_quad); (vy_quad,vy_weights) = gausslegendre(Nvy_quad); (vz_quad,vz_weights) = gausslegendre(Nvz_quad)
        bsplines3 = (bsplines_vx,bsplines_vy,bsplines_vz)
        quadpoints3 = (vx_quad,vy_quad,vz_quad)
        quadweights3 = (vx_weights,vy_weights,vz_weights)

        EvaluationMatrices_v = mySplines.compute_evaluation_matrices(vx_eval,vy_eval,vz_eval,BSplines_v)
        GalerkinMatrices_v = mySplines.compute_galerkin_matrices(BSplines_v)
        SplinesDLRintegs_v = mySplines.compute_dynlowrank_integrals(BSplines_v)
        Bvx = EvaluationMatrices_v.Bcomp1; Bvy = EvaluationMatrices_v.Bcomp2; Bvz = EvaluationMatrices_v.Bcomp3

        fxInit_true = funcx(x,y,z)
        fvInit_true = funcv(vx_eval,vy_eval,vz_eval)

        (X,Vcoefs,phicoefs,psicoefs,S) = Initialize.compute_fInit_svd(xdomain,vdomain,r,funcx,funcv,bsplines3,quadpoints3,quadweights3,GalerkinMatrices_v)
        fInit_svd = Structs.fSVD3D(S,X,Vcoefs,phicoefs,psicoefs,r,Nx,Ny,Nz,NxDom,Nvx,Nvy,Nvz,NvDom,kappa,m)
        fxInit1 = dropdims(Coefficients.compute_rho_tenop(fInit_svd,SplinesDLRintegs_v))
        TensorOperations.@tensor V[n1,n2,n3,i2] := Vcoefs[l1,l2,l3,i2] * Bvx[n1,l1] * Bvy[n2,l2] * Bvz[n3,l3]
        TensorOperations.@tensor begin
            fxInit2[m1,m2,m3] := (X[m1,m2,m3,i1] * S[i1,i2]) * trapz((vx_eval,vy_eval,vz_eval,:),V)[i2]
            fvInit[n1,n2,n3] := (dropdims(sum(X,dims=(1,2,3))*(dx*dy*dz)/(Lx*Ly*Lz))[i1] * S[i1,i2]) * V[n1,n2,n3,i2]
        end

        error_fxInit1 = norm(fxInit_true.-fxInit1)*sqrt(dx*dy*dz)/(norm(fxInit_true)*sqrt(dx*dy*dz))
        error_fxInit2 = norm(fxInit_true.-fxInit2)*sqrt(dx*dy*dz)/(norm(fxInit_true)*sqrt(dx*dy*dz))
        error_fvInit = sqrt(trapz((vx_eval,vy_eval,vz_eval),(fvInit_true.-fvInit).^2))/sqrt(trapz((vx_eval,vy_eval,vz_eval),fvInit_true.^2))
        @test error_fxInit1 <= tolerance
        @test error_fxInit2 <= tolerance
        @test error_fvInit <= tolerance
        #println("error_fxInit1 = ",error_fxInit1)
        #println("error_fxInit2 = ",error_fxInit2)
        #println("error_fvInit = ",error_fvInit)
    end

    @testset "Orthonormality" begin

        m = 1.0; kappa = -1; a = 0.5; b = a; c = a; alpha = 0.01; beta = alpha; gamma = alpha
        x_min = 0.0; x_max = 2*pi/a
        y_min = 0.0; y_max = 2*pi/b
        z_min = 0.0; z_max = 2*pi/c
                
        v_min = -8.0; v_max = 8.0
        vx_min = v_min; vx_max = v_max
        vy_min = v_min; vy_max = v_max
        vz_min = v_min; vz_max = v_max
                
        N = 64
        Nx = N; Ny = N; Nz = N
        Nv_knots = 64
        Nvx_knots = Nv_knots; Nvy_knots = Nv_knots; Nvz_knots = Nv_knots
        splineorder = 4
        splineorder_vx = splineorder; splineorder_vy = splineorder; splineorder_vz = splineorder
        r = 5
                
        # Initial value f(x,v) = funcx(x)*funcv(v)
        funcx(x::Vector{Float64},y::Vector{Float64},z::Vector{Float64}) = Initialize.compute_fx(x,y,z,alpha,beta,gamma,a,b,c)
        funcv(vx::Vector{Float64},vy::Vector{Float64},vz::Vector{Float64}) = Initialize.compute_fv1(vx,vy,vz,m)
                
        xdomain = Initialize.init_domain_period(x_min,x_max,Nx,y_min,y_max,Ny,z_min,z_max,Nz)
        (FourierCoefsGradient_x,FourierCoefsHessian_x,FourierCoefsPoisson_x) = Fourier.init_fouriercoefs(xdomain)
        x = xdomain.comp1; y = xdomain.comp2; z = xdomain.comp3
        Nx = xdomain.Ncomp1; Ny = xdomain.Ncomp2; Nz = xdomain.Ncomp3; NxDom = xdomain.NDom
        Lx = xdomain.Lcomp1; Ly = xdomain.Lcomp2; Lz = xdomain.Lcomp3
        dx = xdomain.dcomp1; dy = xdomain.dcomp2; dz = xdomain.dcomp3; dxDom = xdomain.dDom
                
        boundcondsvx = Nothing()
        boundcondsvy = Nothing()
        boundcondsvz = Nothing()
        BSplines_v = Initialize.init_bsplines(vx_min,vx_max,Nvx_knots,splineorder_vx,
                                                vy_min,vy_max,Nvy_knots,splineorder_vy,
                                                vz_min,vz_max,Nvz_knots,splineorder_vz,
                                                boundcondsvx,boundcondsvy,boundcondsvz)
        bsplines_vx = BSplines_v.bsplines_comp1; bsplines_vy = BSplines_v.bsplines_comp2; bsplines_vz = BSplines_v.bsplines_comp3
        vdomain = Initialize.init_domain_nonperiod(v_min,v_max,v_min,v_max,v_min,v_max,BSplines_v)
        vx = vdomain.comp1; vy = vdomain.comp2; vz = vdomain.comp3
        Nvx = vdomain.Ncomp1; Nvy = vdomain.Ncomp2; Nvz = vdomain.Ncomp3; NvDom = vdomain.NDom
        dvx = vdomain.dcomp1; dvy = vdomain.dcomp2; dvz = vdomain.dcomp3
        Nvx_eval = 2*Nvx; Nvy_eval = Nvx_eval; Nvz_eval = Nvx_eval
        dvx_eval = (v_max-v_min)/(Nvx_eval-1); dvy_eval = (v_max-v_min)/(Nvy_eval-1); dvz_eval = (v_max-v_min)/(Nvz_eval-1)
        vx_eval = collect(v_min:dvx_eval:v_max); vy_eval = collect(v_min:dvy_eval:v_max); vz_eval = collect(v_min:dvz_eval:v_max)
                
        # Gaussian quadrature parameters
        Nvx_quad = cld(2*splineorder_vx-1,2); Nvy_quad = cld(2*splineorder_vy-1,2); Nvz_quad = cld(2*splineorder_vz-1,2)
        (vx_quad,vx_weights) = gausslegendre(Nvx_quad); (vy_quad,vy_weights) = gausslegendre(Nvy_quad); (vz_quad,vz_weights) = gausslegendre(Nvz_quad)
        bsplines3 = (bsplines_vx,bsplines_vy,bsplines_vz)
        quadpoints3 = (vx_quad,vy_quad,vz_quad)
        quadweights3 = (vx_weights,vy_weights,vz_weights)
                
        EvaluationMatrices_v = mySplines.compute_evaluation_matrices(vx_eval,vy_eval,vz_eval,BSplines_v)
        GalerkinMatrices_v = mySplines.compute_galerkin_matrices(BSplines_v)
        SplinesDLRintegs_v = mySplines.compute_dynlowrank_integrals(BSplines_v)
        Bvx = EvaluationMatrices_v.Bcomp1; Bvy = EvaluationMatrices_v.Bcomp2; Bvz = EvaluationMatrices_v.Bcomp3
                
        (X,Vcoefs,phicoefs,psicoefs,S) = Initialize.compute_fInit_svd(xdomain,vdomain,r,funcx,funcv,bsplines3,quadpoints3,quadweights3,GalerkinMatrices_v)
        fInit_svd = Structs.fSVD3D(S,X,Vcoefs,phicoefs,psicoefs,r,Nx,Ny,Nz,NxDom,Nvx,Nvy,Nvz,NvDom,kappa,m)
        S = fInit_svd.S
        X = fInit_svd.X
        Vcoefs = fInit_svd.Vcoefs
                
        Ir = eye(r)
                
        XTX = InnerProducts.compute_e0_tenop(X,X)
        error_XTX = norm(Ir.-XTX)/norm(Ir)
        @test error_XTX <= tolerance
        #println("error_XTX = ",error_XTX)
                
        VTV = InnerProducts.compute_e0_tenop(Vcoefs,Vcoefs,GalerkinMatrices_v)
        error_VTV = norm(Ir.-VTV)/norm(Ir)
        @test error_VTV <= tolerance
        #println("error_VTV = ",error_VTV)
    end

    @testset "Poisson and advection in x" begin

        # Exact electric field E for the density given by compute_fx (cosines with amplitudes alpha, beta, gamma)
        function compute_Etrue(x::Vector{Float64},y::Vector{Float64},z::Vector{Float64},
                                alpha::Float64,beta::Float64,gamma::Float64,a::Float64,b::Float64,c::Float64)
            Nx = length(x); Ny = length(y); Nz = length(z)
            x = reshape(x,(Nx,1,1,1)); y = reshape(y,(1,Ny,1,1)); z = reshape(z,(1,1,Nz,1))
            oneslikex = ones(size(x)); oneslikey = ones(size(y)); oneslikez = ones(size(z))
        
            E = zeros((3,Nx,Ny,Nz,1))
            E[1,:,:,:,:] = -(alpha/a)*sin.(a*x).*oneslikey.*oneslikez
            E[2,:,:,:,:] = -(beta/b)*oneslikex.*sin.(b*y).*oneslikez
            E[3,:,:,:,:] = -(gamma/c)*oneslikex.*oneslikey.*sin.(c*z)
            return E
        end

        m = 1.0; kappa = -1; a = 0.5; b = a; c = a; alpha = 0.01; beta = alpha; gamma = alpha
        @assert (a == b) && (b == c)
        @assert (alpha == beta) && (beta == gamma)
        x_min = 0.0; x_max = 2*pi/a
        y_min = 0.0; y_max = 2*pi/b
        z_min = 0.0; z_max = 2*pi/c

        v_min = -8.0; v_max = 8.0
        vx_min = v_min; vx_max = v_max
        vy_min = v_min; vy_max = v_max
        vz_min = v_min; vz_max = v_max

        N = 64
        Nx = N; Ny = N; Nz = N
        Nv_knots = 64
        Nvx_knots = Nv_knots; Nvy_knots = Nv_knots; Nvz_knots = Nv_knots
        splineorder = 4
        splineorder_vx = splineorder; splineorder_vy = splineorder; splineorder_vz = splineorder
        r = 1

        # Initial value f(x,v) = funcx(x)*funcv(v)
        funcx(x::Vector{Float64},y::Vector{Float64},z::Vector{Float64}) = Initialize.compute_fx(x,y,z,alpha,beta,gamma,a,b,c)
        funcv(vx::Vector{Float64},vy::Vector{Float64},vz::Vector{Float64}) = Initialize.compute_fv1(vx,vy,vz,m)

        xdomain = Initialize.init_domain_period(x_min,x_max,Nx,y_min,y_max,Ny,z_min,z_max,Nz)
        (FourierCoefsGradient_x,FourierCoefsHessian_x,FourierCoefsPoisson_x) = Fourier.init_fouriercoefs(xdomain)
        x = xdomain.comp1; y = xdomain.comp2; z = xdomain.comp3
        Nx = xdomain.Ncomp1; Ny = xdomain.Ncomp2; Nz = xdomain.Ncomp3; NxDom = xdomain.NDom
        Lx = xdomain.Lcomp1; Ly = xdomain.Lcomp2; Lz = xdomain.Lcomp3
        dx = xdomain.dcomp1; dy = xdomain.dcomp2; dz = xdomain.dcomp3; dxDom = xdomain.dDom
        E_true = compute_Etrue(x,y,z,alpha,beta,gamma,a,b,c)

        boundcondsvx = Nothing()
        boundcondsvy = Nothing()
        boundcondsvz = Nothing()
        BSplines_v = Initialize.init_bsplines(vx_min,vx_max,Nvx_knots,splineorder_vx,
                                                vy_min,vy_max,Nvy_knots,splineorder_vy,
                                                vz_min,vz_max,Nvz_knots,splineorder_vz,
                                                boundcondsvx,boundcondsvy,boundcondsvz)
        bsplines_vx = BSplines_v.bsplines_comp1; bsplines_vy = BSplines_v.bsplines_comp2; bsplines_vz = BSplines_v.bsplines_comp3
        vdomain = Initialize.init_domain_nonperiod(v_min,v_max,v_min,v_max,v_min,v_max,BSplines_v)
        vx = vdomain.comp1; vy = vdomain.comp2; vz = vdomain.comp3
        Nvx = vdomain.Ncomp1; Nvy = vdomain.Ncomp2; Nvz = vdomain.Ncomp3; NvDom = vdomain.NDom

        # Gaussian quadrature parameters
        Nvx_quad = cld(2*splineorder_vx-1,2); Nvy_quad = cld(2*splineorder_vy-1,2); Nvz_quad = cld(2*splineorder_vz-1,2)
        (vx_quad,vx_weights) = gausslegendre(Nvx_quad); (vy_quad,vy_weights) = gausslegendre(Nvy_quad); (vz_quad,vz_weights) = gausslegendre(Nvz_quad)
        bsplines3 = (bsplines_vx,bsplines_vy,bsplines_vz)
        quadpoints3 = (vx_quad,vy_quad,vz_quad)
        quadweights3 = (vx_weights,vy_weights,vz_weights)

        GalerkinMatrices_v = mySplines.compute_galerkin_matrices(BSplines_v)
        SplinesDLRintegs_v = mySplines.compute_dynlowrank_integrals(BSplines_v)
        (X,Vcoefs,phicoefs,psicoefs,S) = Initialize.compute_fInit_svd(xdomain,vdomain,r,funcx,funcv,bsplines3,quadpoints3,quadweights3,GalerkinMatrices_v)
        fInit_svd = Structs.fSVD3D(S,X,Vcoefs,phicoefs,psicoefs,r,Nx,Ny,Nz,NxDom,Nvx,Nvy,Nvz,NvDom,kappa,m)

        advections = [("off","off","off"),("ones","ones","ones"),("zeros","zeros","zeros"),
                        ("ones","zeros","zeros"),("zeros","ones","zeros"),("zeros","zeros","ones"),
                        ("ones","ones","zeros"),("ones","zeros","ones"),("zeros","ones","ones")]
        len_advecs = length(advections)

        # Append true values of components of E, which each have three axes, for each advection case along the fourth axis
        Es_true = zeros((3,Nx,Ny,Nz,len_advecs))
        ones3D = ones((Nx,Ny,Nz))
        zeros3D = zeros((Nx,Ny,Nz))
        Es_true[1,:,:,:,:] = [E_true[1,:,:,:,1];;;;ones3D;;;;zeros3D;;;;
                                ones3D;;;;zeros3D;;;;zeros3D;;;;
                                ones3D;;;;ones3D;;;;zeros3D]
        Es_true[2,:,:,:,:] = [E_true[2,:,:,:,1];;;;ones3D;;;;zeros3D;;;;
                                zeros3D;;;;ones3D;;;;zeros3D;;;;
                                ones3D;;;;zeros3D;;;;ones3D]
        Es_true[3,:,:,:,:] = [E_true[3,:,:,:,1];;;;ones3D;;;;zeros3D;;;;
                                zeros3D;;;;zeros3D;;;;ones3D;;;;
                                zeros3D;;;;ones3D;;;;ones3D]
        @assert len_advecs == size(Es_true)[end]
        @testset "advection = $(advections[n])" for n = eachindex(advections)
            E = Coefficients.compute_E_tenop(fInit_svd,SplinesDLRintegs_v,FourierCoefsPoisson_x;advection=advections[n])
            error_E = norm(Es_true[:,:,:,:,n].-E)*sqrt(dx*dy*dz/3)
            norm_E_true = norm(Es_true[:,:,:,:,n])*sqrt(dx*dy*dz/3)
            if norm_E_true > 0.0
                error_E = error_E/norm_E_true
            end
            @test error_E <= tolerance
            #println("error_E = ",error_E)
        end
    end

    @testset verbose = false "K- and L-steps: advection coefficients in x and v" begin

        # Exact electric field E for the density given by compute_fx (cosines with amplitudes alpha, beta, gamma)
        function compute_Etrue(x::Vector{Float64},y::Vector{Float64},z::Vector{Float64},
                                alpha::Float64,beta::Float64,gamma::Float64,a::Float64,b::Float64,c::Float64)
            Nx = length(x); Ny = length(y); Nz = length(z)
            x = reshape(x,(Nx,1,1,1)); y = reshape(y,(1,Ny,1,1)); z = reshape(z,(1,1,Nz,1))
            oneslikex = ones(size(x)); oneslikey = ones(size(y)); oneslikez = ones(size(z))
        
            E = zeros((3,Nx,Ny,Nz,1))
            E[1,:,:,:,:] = -(alpha/a)*sin.(a*x).*oneslikey.*oneslikez
            E[2,:,:,:,:] = -(beta/b)*oneslikex.*sin.(b*y).*oneslikez
            E[3,:,:,:,:] = -(gamma/c)*oneslikex.*oneslikey.*sin.(c*z)
            return E
        end

        tol_CG = 1e-8
        cg_maxiters = 200
        apply_poisson = mySplines.apply_poisson1_tenop_nobconds

        m = 1.0; kappa = -1; a = 0.5; b = a; c = a; alpha = 0.01; beta = alpha; gamma = alpha
        @assert (a == b) && (b == c)
        @assert (alpha == beta) && (beta == gamma)
        x_min = 0.0; x_max = 2*pi/a
        y_min = 0.0; y_max = 2*pi/b
        z_min = 0.0; z_max = 2*pi/c

        v_min = -8.0; v_max = 8.0
        vx_min = v_min; vx_max = v_max
        vy_min = v_min; vy_max = v_max
        vz_min = v_min; vz_max = v_max

        N = 32
        Nx = N + 4; Ny = N - 4; Nz = N
        Nv_knots = 32
        Nvx_knots = Nv_knots - 2; Nvy_knots = Nv_knots + 2; Nvz_knots = Nv_knots + 4
        splineorder = 4
        splineorder_vx = splineorder; splineorder_vy = splineorder; splineorder_vz = splineorder
        r = 1

        # Initial value f(x,v) = funcx(x)*funcv(v)
        funcx(x::Vector{Float64},y::Vector{Float64},z::Vector{Float64}) = Initialize.compute_fx(x,y,z,alpha,beta,gamma,a,b,c)
        funcv(vx::Vector{Float64},vy::Vector{Float64},vz::Vector{Float64}) = Initialize.compute_fv1(vx,vy,vz,m)

        xdomain = Initialize.init_domain_period(x_min,x_max,Nx,y_min,y_max,Ny,z_min,z_max,Nz)
        (FourierCoefsGradient_x,FourierCoefsHessian_x,FourierCoefsPoisson_x) = Fourier.init_fouriercoefs(xdomain)
        x = xdomain.comp1; y = xdomain.comp2; z = xdomain.comp3
        Nx = xdomain.Ncomp1; Ny = xdomain.Ncomp2; Nz = xdomain.Ncomp3; NxDom = xdomain.NDom
        Lx = xdomain.Lcomp1; Ly = xdomain.Lcomp2; Lz = xdomain.Lcomp3
        dx = xdomain.dcomp1; dy = xdomain.dcomp2; dz = xdomain.dcomp3; dxDom = xdomain.dDom
        E_true = compute_Etrue(x,y,z,alpha,beta,gamma,a,b,c)

        boundcondsvx = Nothing()
        boundcondsvy = Nothing()
        boundcondsvz = Nothing()
        BSplines_v = Initialize.init_bsplines(vx_min,vx_max,Nvx_knots,splineorder_vx,
                                                vy_min,vy_max,Nvy_knots,splineorder_vy,
                                                vz_min,vz_max,Nvz_knots,splineorder_vz,
                                                boundcondsvx,boundcondsvy,boundcondsvz)
        bsplines_vx = BSplines_v.bsplines_comp1; bsplines_vy = BSplines_v.bsplines_comp2; bsplines_vz = BSplines_v.bsplines_comp3
        vdomain = Initialize.init_domain_nonperiod(v_min,v_max,v_min,v_max,v_min,v_max,BSplines_v)
        vx = vdomain.comp1; vy = vdomain.comp2; vz = vdomain.comp3
        Nvx = vdomain.Ncomp1; Nvy = vdomain.Ncomp2; Nvz = vdomain.Ncomp3; NvDom = vdomain.NDom

        # Gaussian quadrature parameters
        Nvx_quad = cld(2*splineorder_vx-1,2); Nvy_quad = cld(2*splineorder_vy-1,2); Nvz_quad = cld(2*splineorder_vz-1,2)
        (vx_quad,vx_weights) = gausslegendre(Nvx_quad); (vy_quad,vy_weights) = gausslegendre(Nvy_quad); (vz_quad,vz_weights) = gausslegendre(Nvz_quad)
        bsplines3 = (bsplines_vx,bsplines_vy,bsplines_vz)
        quadpoints3 = (vx_quad,vy_quad,vz_quad)
        quadweights3 = (vx_weights,vy_weights,vz_weights)

        BoundaryTensorsPhi = zero_boundarytensors(Nvx,Nvy,Nvz)
        BoundaryTensorsPsi = BoundaryTensorsPhi

        GalerkinMatrices_v = mySplines.compute_galerkin_matrices(BSplines_v)
        GalerkinTensors_v = mySplines.compute_galerkin_tensors(BSplines_v)
        SplinesDLRintegs_v = mySplines.compute_dynlowrank_integrals(BSplines_v)
        ConjGradParams_XVupdate = mySplines.initialize_cg_parameters((Nvx-2,Nvy-2,Nvz-2),r,apply_poisson,apply_poisson,tol_CG,cg_maxiters)
        (X,Vcoefs,phicoefs,psicoefs,S) = Initialize.compute_fInit_svd(xdomain,vdomain,r,funcx,funcv,bsplines3,quadpoints3,quadweights3,GalerkinMatrices_v)
        fInit_svd = Structs.fSVD3D(S,X,Vcoefs,phicoefs,psicoefs,r,Nx,Ny,Nz,NxDom,Nvx,Nvy,Nvz,NvDom,kappa,m)

        advections = [("ones","ones","ones"),("zeros","zeros","zeros"),
                        ("ones","zeros","zeros"),("zeros","ones","zeros"),("zeros","zeros","ones"),
                        ("ones","ones","zeros"),("ones","zeros","ones"),("zeros","ones","ones")]
        len_advecs = length(advections)

        Mvx = GalerkinMatrices_v.Mcomp1; Mvy = GalerkinMatrices_v.Mcomp2; Mvz = GalerkinMatrices_v.Mcomp3
        Ovx = zeros((Nvx,Nvx)); Ovy = zeros((Nvy,Nvy)); Ovz = zeros((Nvz,Nvz))
        # Append true values of Mbaris (i = vx,vy,vz), which each have two axes, for each advection case along the third axis.
        # Then copy along the fourth axis to account for double-loops over the advection cases
        Mbarvxs_true = [[Mvx;;;Ovx;;;Mvx;;;Ovx;;;Ovx;;;Mvx;;;Mvx;;;Ovx];;;;
                        [Mvx;;;Ovx;;;Mvx;;;Ovx;;;Ovx;;;Mvx;;;Mvx;;;Ovx];;;;
                        [Mvx;;;Ovx;;;Mvx;;;Ovx;;;Ovx;;;Mvx;;;Mvx;;;Ovx];;;;
                        [Mvx;;;Ovx;;;Mvx;;;Ovx;;;Ovx;;;Mvx;;;Mvx;;;Ovx];;;;
                        [Mvx;;;Ovx;;;Mvx;;;Ovx;;;Ovx;;;Mvx;;;Mvx;;;Ovx];;;;
                        [Mvx;;;Ovx;;;Mvx;;;Ovx;;;Ovx;;;Mvx;;;Mvx;;;Ovx];;;;
                        [Mvx;;;Ovx;;;Mvx;;;Ovx;;;Ovx;;;Mvx;;;Mvx;;;Ovx];;;;
                        [Mvx;;;Ovx;;;Mvx;;;Ovx;;;Ovx;;;Mvx;;;Mvx;;;Ovx]]
        Mbarvys_true = [[Mvy;;;Ovy;;;Ovy;;;Mvy;;;Ovy;;;Mvy;;;Ovy;;;Mvy];;;;
                        [Mvy;;;Ovy;;;Ovy;;;Mvy;;;Ovy;;;Mvy;;;Ovy;;;Mvy];;;;
                        [Mvy;;;Ovy;;;Ovy;;;Mvy;;;Ovy;;;Mvy;;;Ovy;;;Mvy];;;;
                        [Mvy;;;Ovy;;;Ovy;;;Mvy;;;Ovy;;;Mvy;;;Ovy;;;Mvy];;;;
                        [Mvy;;;Ovy;;;Ovy;;;Mvy;;;Ovy;;;Mvy;;;Ovy;;;Mvy];;;;
                        [Mvy;;;Ovy;;;Ovy;;;Mvy;;;Ovy;;;Mvy;;;Ovy;;;Mvy];;;;
                        [Mvy;;;Ovy;;;Ovy;;;Mvy;;;Ovy;;;Mvy;;;Ovy;;;Mvy];;;;
                        [Mvy;;;Ovy;;;Ovy;;;Mvy;;;Ovy;;;Mvy;;;Ovy;;;Mvy]]
        Mbarvzs_true = [[Mvz;;;Ovz;;;Ovz;;;Ovz;;;Mvz;;;Ovz;;;Mvz;;;Mvz];;;;
                        [Mvz;;;Ovz;;;Ovz;;;Ovz;;;Mvz;;;Ovz;;;Mvz;;;Mvz];;;;
                        [Mvz;;;Ovz;;;Ovz;;;Ovz;;;Mvz;;;Ovz;;;Mvz;;;Mvz];;;;
                        [Mvz;;;Ovz;;;Ovz;;;Ovz;;;Mvz;;;Ovz;;;Mvz;;;Mvz];;;;
                        [Mvz;;;Ovz;;;Ovz;;;Ovz;;;Mvz;;;Ovz;;;Mvz;;;Mvz];;;;
                        [Mvz;;;Ovz;;;Ovz;;;Ovz;;;Mvz;;;Ovz;;;Mvz;;;Mvz];;;;
                        [Mvz;;;Ovz;;;Ovz;;;Ovz;;;Mvz;;;Ovz;;;Mvz;;;Mvz];;;;
                        [Mvz;;;Ovz;;;Ovz;;;Ovz;;;Mvz;;;Ovz;;;Mvz;;;Mvz]]

        ones3D = ones((Nx,Ny,Nz))
        zeros3D = zeros((Nx,Ny,Nz))
        # Append true values of components of E, which each have three axes, for each advection case along the fourth axis
        # Then copy along the fifth axis to account for double-loops over the advection cases
        Es_true = zeros((3,Nx,Ny,Nz,len_advecs,len_advecs))
        Es_true[1,:,:,:,:,:] = [[ones3D;;;;zeros3D;;;;ones3D;;;;zeros3D;;;;zeros3D;;;;ones3D;;;;ones3D;;;;zeros3D];;;;;
                                    [ones3D;;;;zeros3D;;;;ones3D;;;;zeros3D;;;;zeros3D;;;;ones3D;;;;ones3D;;;;zeros3D];;;;;
                                    [ones3D;;;;zeros3D;;;;ones3D;;;;zeros3D;;;;zeros3D;;;;ones3D;;;;ones3D;;;;zeros3D];;;;;
                                    [ones3D;;;;zeros3D;;;;ones3D;;;;zeros3D;;;;zeros3D;;;;ones3D;;;;ones3D;;;;zeros3D];;;;;
                                    [ones3D;;;;zeros3D;;;;ones3D;;;;zeros3D;;;;zeros3D;;;;ones3D;;;;ones3D;;;;zeros3D];;;;;
                                    [ones3D;;;;zeros3D;;;;ones3D;;;;zeros3D;;;;zeros3D;;;;ones3D;;;;ones3D;;;;zeros3D];;;;;
                                    [ones3D;;;;zeros3D;;;;ones3D;;;;zeros3D;;;;zeros3D;;;;ones3D;;;;ones3D;;;;zeros3D];;;;;
                                    [ones3D;;;;zeros3D;;;;ones3D;;;;zeros3D;;;;zeros3D;;;;ones3D;;;;ones3D;;;;zeros3D]]
        Es_true[2,:,:,:,:,:] = [[ones3D;;;;zeros3D;;;;zeros3D;;;;ones3D;;;;zeros3D;;;;ones3D;;;;zeros3D;;;;ones3D];;;;;
                                    [ones3D;;;;zeros3D;;;;zeros3D;;;;ones3D;;;;zeros3D;;;;ones3D;;;;zeros3D;;;;ones3D];;;;;
                                    [ones3D;;;;zeros3D;;;;zeros3D;;;;ones3D;;;;zeros3D;;;;ones3D;;;;zeros3D;;;;ones3D];;;;;
                                    [ones3D;;;;zeros3D;;;;zeros3D;;;;ones3D;;;;zeros3D;;;;ones3D;;;;zeros3D;;;;ones3D];;;;;
                                    [ones3D;;;;zeros3D;;;;zeros3D;;;;ones3D;;;;zeros3D;;;;ones3D;;;;zeros3D;;;;ones3D];;;;;
                                    [ones3D;;;;zeros3D;;;;zeros3D;;;;ones3D;;;;zeros3D;;;;ones3D;;;;zeros3D;;;;ones3D];;;;;
                                    [ones3D;;;;zeros3D;;;;zeros3D;;;;ones3D;;;;zeros3D;;;;ones3D;;;;zeros3D;;;;ones3D];;;;;
                                    [ones3D;;;;zeros3D;;;;zeros3D;;;;ones3D;;;;zeros3D;;;;ones3D;;;;zeros3D;;;;ones3D]]
        Es_true[3,:,:,:,:,:] = [[ones3D;;;;zeros3D;;;;zeros3D;;;;zeros3D;;;;ones3D;;;;zeros3D;;;;ones3D;;;;ones3D];;;;;
                                    [ones3D;;;;zeros3D;;;;zeros3D;;;;zeros3D;;;;ones3D;;;;zeros3D;;;;ones3D;;;;ones3D];;;;;
                                    [ones3D;;;;zeros3D;;;;zeros3D;;;;zeros3D;;;;ones3D;;;;zeros3D;;;;ones3D;;;;ones3D];;;;;
                                    [ones3D;;;;zeros3D;;;;zeros3D;;;;zeros3D;;;;ones3D;;;;zeros3D;;;;ones3D;;;;ones3D];;;;;
                                    [ones3D;;;;zeros3D;;;;zeros3D;;;;zeros3D;;;;ones3D;;;;zeros3D;;;;ones3D;;;;ones3D];;;;;
                                    [ones3D;;;;zeros3D;;;;zeros3D;;;;zeros3D;;;;ones3D;;;;zeros3D;;;;ones3D;;;;ones3D];;;;;
                                    [ones3D;;;;zeros3D;;;;zeros3D;;;;zeros3D;;;;ones3D;;;;zeros3D;;;;ones3D;;;;ones3D];;;;;
                                    [ones3D;;;;zeros3D;;;;zeros3D;;;;zeros3D;;;;ones3D;;;;zeros3D;;;;ones3D;;;;ones3D]]

        Ir = eye(r)
        Or = zeros((r,r))
        # Append true values of components of e1 and e4, which each have two axes, for each advection case along the third axis
        # Then copy along the fourth axis to account for double-loops over the advection cases
        e1s_true = zeros((3,r,r,len_advecs,len_advecs))
        e1s_true[1,:,:,:,:] = [[Ir;;;Or;;;Ir;;;Or;;;Or;;;Ir;;;Ir;;;Or];;;;
                                [Ir;;;Or;;;Ir;;;Or;;;Or;;;Ir;;;Ir;;;Or];;;;
                                [Ir;;;Or;;;Ir;;;Or;;;Or;;;Ir;;;Ir;;;Or];;;;
                                [Ir;;;Or;;;Ir;;;Or;;;Or;;;Ir;;;Ir;;;Or];;;;
                                [Ir;;;Or;;;Ir;;;Or;;;Or;;;Ir;;;Ir;;;Or];;;;
                                [Ir;;;Or;;;Ir;;;Or;;;Or;;;Ir;;;Ir;;;Or];;;;
                                [Ir;;;Or;;;Ir;;;Or;;;Or;;;Ir;;;Ir;;;Or];;;;
                                [Ir;;;Or;;;Ir;;;Or;;;Or;;;Ir;;;Ir;;;Or]]
        e1s_true[2,:,:,:,:] = [[Ir;;;Or;;;Or;;;Ir;;;Or;;;Ir;;;Or;;;Ir];;;;
                                [Ir;;;Or;;;Or;;;Ir;;;Or;;;Ir;;;Or;;;Ir];;;;
                                [Ir;;;Or;;;Or;;;Ir;;;Or;;;Ir;;;Or;;;Ir];;;;
                                [Ir;;;Or;;;Or;;;Ir;;;Or;;;Ir;;;Or;;;Ir];;;;
                                [Ir;;;Or;;;Or;;;Ir;;;Or;;;Ir;;;Or;;;Ir];;;;
                                [Ir;;;Or;;;Or;;;Ir;;;Or;;;Ir;;;Or;;;Ir];;;;
                                [Ir;;;Or;;;Or;;;Ir;;;Or;;;Ir;;;Or;;;Ir];;;;
                                [Ir;;;Or;;;Or;;;Ir;;;Or;;;Ir;;;Or;;;Ir]]
        e1s_true[3,:,:,:,:] = [[Ir;;;Or;;;Or;;;Or;;;Ir;;;Or;;;Ir;;;Ir];;;;
                                [Ir;;;Or;;;Or;;;Or;;;Ir;;;Or;;;Ir;;;Ir];;;;
                                [Ir;;;Or;;;Or;;;Or;;;Ir;;;Or;;;Ir;;;Ir];;;;
                                [Ir;;;Or;;;Or;;;Or;;;Ir;;;Or;;;Ir;;;Ir];;;;
                                [Ir;;;Or;;;Or;;;Or;;;Ir;;;Or;;;Ir;;;Ir];;;;
                                [Ir;;;Or;;;Or;;;Or;;;Ir;;;Or;;;Ir;;;Ir];;;;
                                [Ir;;;Or;;;Or;;;Or;;;Ir;;;Or;;;Ir;;;Ir];;;;
                                [Ir;;;Or;;;Or;;;Or;;;Ir;;;Or;;;Ir;;;Ir]]
        e4s_true = zeros((3,r,r,len_advecs,len_advecs))
        e4s_true[1,:,:,:,:] = [[Ir;;;Or;;;Ir;;;Or;;;Or;;;Ir;;;Ir;;;Or];;;;
                                [Ir;;;Or;;;Ir;;;Or;;;Or;;;Ir;;;Ir;;;Or];;;;
                                [Ir;;;Or;;;Ir;;;Or;;;Or;;;Ir;;;Ir;;;Or];;;;
                                [Ir;;;Or;;;Ir;;;Or;;;Or;;;Ir;;;Ir;;;Or];;;;
                                [Ir;;;Or;;;Ir;;;Or;;;Or;;;Ir;;;Ir;;;Or];;;;
                                [Ir;;;Or;;;Ir;;;Or;;;Or;;;Ir;;;Ir;;;Or];;;;
                                [Ir;;;Or;;;Ir;;;Or;;;Or;;;Ir;;;Ir;;;Or];;;;
                                [Ir;;;Or;;;Ir;;;Or;;;Or;;;Ir;;;Ir;;;Or]]
        e4s_true[2,:,:,:,:] = [[Ir;;;Or;;;Or;;;Ir;;;Or;;;Ir;;;Or;;;Ir];;;;
                                [Ir;;;Or;;;Or;;;Ir;;;Or;;;Ir;;;Or;;;Ir];;;;
                                [Ir;;;Or;;;Or;;;Ir;;;Or;;;Ir;;;Or;;;Ir];;;;
                                [Ir;;;Or;;;Or;;;Ir;;;Or;;;Ir;;;Or;;;Ir];;;;
                                [Ir;;;Or;;;Or;;;Ir;;;Or;;;Ir;;;Or;;;Ir];;;;
                                [Ir;;;Or;;;Or;;;Ir;;;Or;;;Ir;;;Or;;;Ir];;;;
                                [Ir;;;Or;;;Or;;;Ir;;;Or;;;Ir;;;Or;;;Ir];;;;
                                [Ir;;;Or;;;Or;;;Ir;;;Or;;;Ir;;;Or;;;Ir]]
        e4s_true[3,:,:,:,:] = [[Ir;;;Or;;;Or;;;Or;;;Ir;;;Or;;;Ir;;;Ir];;;;
                                [Ir;;;Or;;;Or;;;Or;;;Ir;;;Or;;;Ir;;;Ir];;;;
                                [Ir;;;Or;;;Or;;;Or;;;Ir;;;Or;;;Ir;;;Ir];;;;
                                [Ir;;;Or;;;Or;;;Or;;;Ir;;;Or;;;Ir;;;Ir];;;;
                                [Ir;;;Or;;;Or;;;Or;;;Ir;;;Or;;;Ir;;;Ir];;;;
                                [Ir;;;Or;;;Or;;;Or;;;Ir;;;Or;;;Ir;;;Ir];;;;
                                [Ir;;;Or;;;Or;;;Or;;;Ir;;;Or;;;Ir;;;Ir];;;;
                                [Ir;;;Or;;;Or;;;Or;;;Ir;;;Or;;;Ir;;;Ir]]

        @assert size(Mbarvxs_true)[end-1:end] == (len_advecs,len_advecs)
        @assert size(Mbarvys_true)[end-1:end] == (len_advecs,len_advecs)
        @assert size(Mbarvzs_true)[end-1:end] == (len_advecs,len_advecs)
        @assert size(Es_true)[end-1:end] == (len_advecs,len_advecs)
        @assert size(e1s_true)[end-1:end] == (len_advecs,len_advecs)
        @assert size(e4s_true)[end-1:end] == (len_advecs,len_advecs)
        @testset verbose = true "" for m = eachindex(advections) 
            @testset verbose = true "(advection_x,advection_v) = ($(advections[m]),$(advections[n]))" for n = eachindex(advections)
                #println("($m,$n)")
                SplinesDLRintegs_v = mySplines.compute_dynlowrank_integrals(BSplines_v;advection=advections[m])
                (CoefsXupdate,CoefsVupdate) = TwoParticle.compute_coefficients_XVupdate(fInit_svd,FourierCoefsGradient_x,FourierCoefsPoisson_x,GalerkinMatrices_v,BoundaryTensorsPhi,
                                                                                        BoundaryTensorsPsi,GalerkinTensors_v,SplinesDLRintegs_v,ConjGradParams_XVupdate;advection_v=advections[n])
            
                Mbarvx = SplinesDLRintegs_v.Mbarcomp1
                error_Mbarvx = norm(Mbarvxs_true[:,:,m,n].-Mbarvx)/sqrt(Nvx*Nvx)
                norm_Mbarvx_true = norm(Mbarvxs_true[:,:,m,n])/sqrt(Nvx*Nvx)
                if norm_Mbarvx_true > 0.0
                    error_Mbarvx = error_Mbarvx/norm_Mbarvx_true
                end
                @test error_Mbarvx <= tolerance
                #println("error_Mbarvx = ",error_Mbarvx)
            
                Mbarvy = SplinesDLRintegs_v.Mbarcomp2
                error_Mbarvy = norm(Mbarvys_true[:,:,m,n].-Mbarvy)/sqrt(Nvy*Nvy)
                norm_Mbarvy_true = norm(Mbarvys_true[:,:,m,n])/sqrt(Nvy*Nvy)
                if norm_Mbarvy_true > 0.0
                    error_Mbarvy = error_Mbarvy/norm_Mbarvy_true
                end
                @test error_Mbarvy <= tolerance
                #println("error_Mbarvy = ",error_Mbarvy)
            
                Mbarvz = SplinesDLRintegs_v.Mbarcomp3
                error_Mbarvz = norm(Mbarvzs_true[:,:,m,n].-Mbarvz)/sqrt(Nvz*Nvz)
                norm_Mbarvz_true = norm(Mbarvzs_true[:,:,m,n])/sqrt(Nvz*Nvz)
                if norm_Mbarvz_true > 0.0
                    error_Mbarvz = error_Mbarvz/norm_Mbarvz_true
                end
                @test error_Mbarvz <= tolerance
                #println("error_Mbarvz = ",error_Mbarvz)
            
                E = CoefsXupdate.E
                error_E = norm(Es_true[:,:,:,:,n,m].-E)*sqrt(dx*dy*dz/3)
                norm_E_true = norm(Es_true[:,:,:,:,n,m])*sqrt(dx*dy*dz/3)
                if norm_E_true > 0.0
                    error_E = error_E/norm_E_true
                end
                @test error_E <= tolerance
                #println("error_E = ",error_E)
            
                e1 = CoefsXupdate.e1
                error_e1 = norm(e1s_true[:,:,:,m,n].-e1)/sqrt(3*r*r)
                norm_e1_true = norm(e1s_true[:,:,:,m,n])/sqrt(3*r*r)
                if norm_e1_true > 0.0
                    error_e1 = error_e1/norm_e1_true
                end
                @test error_e1 <= tolerance
                #println("error_e1 = ",error_e1)
            
                e4 = CoefsVupdate.e4
                error_e4 = norm(e4s_true[:,:,:,n,m].-e4)/sqrt(3*r*r)
                norm_e4_true = norm(e4s_true[:,:,:,n,m])/sqrt(3*r*r)
                if norm_e4_true > 0.0
                    error_e4 = error_e4/norm_e4_true
                end
                @test error_e4 <= tolerance
                #println("error_e4 = ",error_e4)
            end
        end
    end

    @testset verbose = false "S-step: advection coefficients in x and v" begin

        tol_CG = 1e-8
        cg_maxiters = 200
        apply_poisson = mySplines.apply_poisson1_tenop_nobconds

        m = 1.0; kappa = -1; a = 0.5; b = a; c = a; alpha = 0.01; beta = alpha; gamma = alpha
        @assert (a == b) && (b == c)
        @assert (alpha == beta) && (beta == gamma)
        x_min = 0.0; x_max = 2*pi/a
        y_min = 0.0; y_max = 2*pi/b
        z_min = 0.0; z_max = 2*pi/c

        v_min = -8.0; v_max = 8.0
        vx_min = v_min; vx_max = v_max
        vy_min = v_min; vy_max = v_max
        vz_min = v_min; vz_max = v_max

        N = 32
        Nx = N + 4; Ny = N - 4; Nz = N
        Nv_knots = 32
        Nvx_knots = Nv_knots - 2; Nvy_knots = Nv_knots + 2; Nvz_knots = Nv_knots + 4
        splineorder = 4
        splineorder_vx = splineorder; splineorder_vy = splineorder; splineorder_vz = splineorder
        r = 1

        # Initial value f(x,v) = funcx(x)*funcv(v)
        funcx(x::Vector{Float64},y::Vector{Float64},z::Vector{Float64}) = Initialize.compute_fx(x,y,z,alpha,beta,gamma,a,b,c)
        funcv(vx::Vector{Float64},vy::Vector{Float64},vz::Vector{Float64}) = Initialize.compute_fv1(vx,vy,vz,m)

        xdomain = Initialize.init_domain_period(x_min,x_max,Nx,y_min,y_max,Ny,z_min,z_max,Nz)
        (FourierCoefsGradient_x,FourierCoefsHessian_x,FourierCoefsPoisson_x) = Fourier.init_fouriercoefs(xdomain)
        x = xdomain.comp1; y = xdomain.comp2; z = xdomain.comp3
        Nx = xdomain.Ncomp1; Ny = xdomain.Ncomp2; Nz = xdomain.Ncomp3; NxDom = xdomain.NDom
        Lx = xdomain.Lcomp1; Ly = xdomain.Lcomp2; Lz = xdomain.Lcomp3
        dx = xdomain.dcomp1; dy = xdomain.dcomp2; dz = xdomain.dcomp3; dxDom = xdomain.dDom

        boundcondsvx = Nothing()
        boundcondsvy = Nothing()
        boundcondsvz = Nothing()
        BSplines_v = Initialize.init_bsplines(vx_min,vx_max,Nvx_knots,splineorder_vx,
                                                vy_min,vy_max,Nvy_knots,splineorder_vy,
                                                vz_min,vz_max,Nvz_knots,splineorder_vz,
                                                boundcondsvx,boundcondsvy,boundcondsvz)
        bsplines_vx = BSplines_v.bsplines_comp1; bsplines_vy = BSplines_v.bsplines_comp2; bsplines_vz = BSplines_v.bsplines_comp3
        vdomain = Initialize.init_domain_nonperiod(v_min,v_max,v_min,v_max,v_min,v_max,BSplines_v)
        vx = vdomain.comp1; vy = vdomain.comp2; vz = vdomain.comp3
        Nvx = vdomain.Ncomp1; Nvy = vdomain.Ncomp2; Nvz = vdomain.Ncomp3; NvDom = vdomain.NDom

        # Gaussian quadrature parameters
        Nvx_quad = cld(2*splineorder_vx-1,2); Nvy_quad = cld(2*splineorder_vy-1,2); Nvz_quad = cld(2*splineorder_vz-1,2)
        (vx_quad,vx_weights) = gausslegendre(Nvx_quad); (vy_quad,vy_weights) = gausslegendre(Nvy_quad); (vz_quad,vz_weights) = gausslegendre(Nvz_quad)
        bsplines3 = (bsplines_vx,bsplines_vy,bsplines_vz)
        quadpoints3 = (vx_quad,vy_quad,vz_quad)
        quadweights3 = (vx_weights,vy_weights,vz_weights)

        BoundaryTensorsPhi = zero_boundarytensors(Nvx,Nvy,Nvz)
        BoundaryTensorsPsi = BoundaryTensorsPhi

        GalerkinMatrices_v = mySplines.compute_galerkin_matrices(BSplines_v)
        GalerkinTensors_v = mySplines.compute_galerkin_tensors(BSplines_v)
        SplinesDLRintegs_v = mySplines.compute_dynlowrank_integrals(BSplines_v)
        ConjGradParams_Supdate = mySplines.initialize_cg_parameters((Nvx-2,Nvy-2,Nvz-2),r,apply_poisson,apply_poisson,tol_CG,cg_maxiters)
        (X,Vcoefs,phicoefs,psicoefs,S) = Initialize.compute_fInit_svd(xdomain,vdomain,r,funcx,funcv,bsplines3,quadpoints3,quadweights3,GalerkinMatrices_v)
        fInit_svd = Structs.fSVD3D(S,X,Vcoefs,phicoefs,psicoefs,r,Nx,Ny,Nz,NxDom,Nvx,Nvy,Nvz,NvDom,kappa,m)

        advections = [("ones","ones","ones"),("zeros","zeros","zeros"),
                        ("ones","zeros","zeros"),("zeros","ones","zeros"),("zeros","zeros","ones"),
                        ("ones","ones","zeros"),("ones","zeros","ones"),("zeros","ones","ones")]
        len_advecs = length(advections)

        Ir = eye(r)
        Or = zeros((r,r))
        # Append true values of components of e1 and e4, which each have two axes, for each advection case along the third axis
        # Then copy along the fourth axis to account for double-loops over the advection cases
        e1s_true = zeros((3,r,r,len_advecs,len_advecs))
        e1s_true[1,:,:,:,:] = [[Ir;;;Or;;;Ir;;;Or;;;Or;;;Ir;;;Ir;;;Or];;;;
                                [Ir;;;Or;;;Ir;;;Or;;;Or;;;Ir;;;Ir;;;Or];;;;
                                [Ir;;;Or;;;Ir;;;Or;;;Or;;;Ir;;;Ir;;;Or];;;;
                                [Ir;;;Or;;;Ir;;;Or;;;Or;;;Ir;;;Ir;;;Or];;;;
                                [Ir;;;Or;;;Ir;;;Or;;;Or;;;Ir;;;Ir;;;Or];;;;
                                [Ir;;;Or;;;Ir;;;Or;;;Or;;;Ir;;;Ir;;;Or];;;;
                                [Ir;;;Or;;;Ir;;;Or;;;Or;;;Ir;;;Ir;;;Or];;;;
                                [Ir;;;Or;;;Ir;;;Or;;;Or;;;Ir;;;Ir;;;Or]]
        e1s_true[2,:,:,:,:] = [[Ir;;;Or;;;Or;;;Ir;;;Or;;;Ir;;;Or;;;Ir];;;;
                                [Ir;;;Or;;;Or;;;Ir;;;Or;;;Ir;;;Or;;;Ir];;;;
                                [Ir;;;Or;;;Or;;;Ir;;;Or;;;Ir;;;Or;;;Ir];;;;
                                [Ir;;;Or;;;Or;;;Ir;;;Or;;;Ir;;;Or;;;Ir];;;;
                                [Ir;;;Or;;;Or;;;Ir;;;Or;;;Ir;;;Or;;;Ir];;;;
                                [Ir;;;Or;;;Or;;;Ir;;;Or;;;Ir;;;Or;;;Ir];;;;
                                [Ir;;;Or;;;Or;;;Ir;;;Or;;;Ir;;;Or;;;Ir];;;;
                                [Ir;;;Or;;;Or;;;Ir;;;Or;;;Ir;;;Or;;;Ir]]
        e1s_true[3,:,:,:,:] = [[Ir;;;Or;;;Or;;;Or;;;Ir;;;Or;;;Ir;;;Ir];;;;
                                [Ir;;;Or;;;Or;;;Or;;;Ir;;;Or;;;Ir;;;Ir];;;;
                                [Ir;;;Or;;;Or;;;Or;;;Ir;;;Or;;;Ir;;;Ir];;;;
                                [Ir;;;Or;;;Or;;;Or;;;Ir;;;Or;;;Ir;;;Ir];;;;
                                [Ir;;;Or;;;Or;;;Or;;;Ir;;;Or;;;Ir;;;Ir];;;;
                                [Ir;;;Or;;;Or;;;Or;;;Ir;;;Or;;;Ir;;;Ir];;;;
                                [Ir;;;Or;;;Or;;;Or;;;Ir;;;Or;;;Ir;;;Ir];;;;
                                [Ir;;;Or;;;Or;;;Or;;;Ir;;;Or;;;Ir;;;Ir]]
        e4s_true = zeros((3,r,r,len_advecs,len_advecs))
        e4s_true[1,:,:,:,:] = [[Ir;;;Or;;;Ir;;;Or;;;Or;;;Ir;;;Ir;;;Or];;;;
                                [Ir;;;Or;;;Ir;;;Or;;;Or;;;Ir;;;Ir;;;Or];;;;
                                [Ir;;;Or;;;Ir;;;Or;;;Or;;;Ir;;;Ir;;;Or];;;;
                                [Ir;;;Or;;;Ir;;;Or;;;Or;;;Ir;;;Ir;;;Or];;;;
                                [Ir;;;Or;;;Ir;;;Or;;;Or;;;Ir;;;Ir;;;Or];;;;
                                [Ir;;;Or;;;Ir;;;Or;;;Or;;;Ir;;;Ir;;;Or];;;;
                                [Ir;;;Or;;;Ir;;;Or;;;Or;;;Ir;;;Ir;;;Or];;;;
                                [Ir;;;Or;;;Ir;;;Or;;;Or;;;Ir;;;Ir;;;Or]]
        e4s_true[2,:,:,:,:] = [[Ir;;;Or;;;Or;;;Ir;;;Or;;;Ir;;;Or;;;Ir];;;;
                                [Ir;;;Or;;;Or;;;Ir;;;Or;;;Ir;;;Or;;;Ir];;;;
                                [Ir;;;Or;;;Or;;;Ir;;;Or;;;Ir;;;Or;;;Ir];;;;
                                [Ir;;;Or;;;Or;;;Ir;;;Or;;;Ir;;;Or;;;Ir];;;;
                                [Ir;;;Or;;;Or;;;Ir;;;Or;;;Ir;;;Or;;;Ir];;;;
                                [Ir;;;Or;;;Or;;;Ir;;;Or;;;Ir;;;Or;;;Ir];;;;
                                [Ir;;;Or;;;Or;;;Ir;;;Or;;;Ir;;;Or;;;Ir];;;;
                                [Ir;;;Or;;;Or;;;Ir;;;Or;;;Ir;;;Or;;;Ir]]
        e4s_true[3,:,:,:,:] = [[Ir;;;Or;;;Or;;;Or;;;Ir;;;Or;;;Ir;;;Ir];;;;
                                [Ir;;;Or;;;Or;;;Or;;;Ir;;;Or;;;Ir;;;Ir];;;;
                                [Ir;;;Or;;;Or;;;Or;;;Ir;;;Or;;;Ir;;;Ir];;;;
                                [Ir;;;Or;;;Or;;;Or;;;Ir;;;Or;;;Ir;;;Ir];;;;
                                [Ir;;;Or;;;Or;;;Or;;;Ir;;;Or;;;Ir;;;Ir];;;;
                                [Ir;;;Or;;;Or;;;Or;;;Ir;;;Or;;;Ir;;;Ir];;;;
                                [Ir;;;Or;;;Or;;;Or;;;Ir;;;Or;;;Ir;;;Ir];;;;
                                [Ir;;;Or;;;Or;;;Or;;;Ir;;;Or;;;Ir;;;Ir]]

        @assert size(e1s_true)[end-1:end] == (len_advecs,len_advecs)
        @assert size(e4s_true)[end-1:end] == (len_advecs,len_advecs)
        @testset verbose = true "" for m = eachindex(advections) 
            @testset verbose = true "(advection_x,advection_v) = ($(advections[m]),$(advections[n]))" for n = eachindex(advections)
                #println("($m,$n)")
                SplinesDLRintegs_v = mySplines.compute_dynlowrank_integrals(BSplines_v;advection=advections[m])
                CoefsSupdate = TwoParticle.compute_coefficients_Supdate(fInit_svd,FourierCoefsGradient_x,FourierCoefsPoisson_x,GalerkinMatrices_v,BoundaryTensorsPhi,
                                                                        BoundaryTensorsPsi,GalerkinTensors_v,SplinesDLRintegs_v,ConjGradParams_Supdate;advection_v=advections[n])
            
                e1 = CoefsSupdate.e1
                error_e1 = norm(e1s_true[:,:,:,m,n].-e1)/sqrt(3*r*r)
                norm_e1_true = norm(e1s_true[:,:,:,m,n])/sqrt(3*r*r)
                if norm_e1_true > 0.0
                    error_e1 = error_e1/norm_e1_true
                end
                @test error_e1 <= tolerance
                #println("error_e1 = ",error_e1)
            
                e4 = CoefsSupdate.e4
                error_e4 = norm(e4s_true[:,:,:,n,m].-e4)/sqrt(3*r*r)
                norm_e4_true = norm(e4s_true[:,:,:,n,m])/sqrt(3*r*r)
                if norm_e4_true > 0.0
                    error_e4 = error_e4/norm_e4_true
                end
                @test error_e4 <= tolerance
                #println("error_e4 = ",error_e4)
            end
        end
    end

    @testset verbose = false "Timestep in updating X(x,t), V(v,t), and S(t) individually" begin

        test_tolerance = 1e-5
        tol_CG = 1e-8
        cg_maxiters = 200
        apply_poisson = mySplines.apply_poisson1_tenop_nobconds
        timeInteg = Integrators.rungekutta

        m = 1.0; kappa = -1; a = 0.5; b = a; c = a; alpha = 0.01; beta = alpha; gamma = alpha
        @assert (a == b) && (b == c)
        @assert (alpha == beta) && (beta == gamma)
        x_min = 0.0; x_max = 2*pi/a
        y_min = 0.0; y_max = 2*pi/b
        z_min = 0.0; z_max = 2*pi/c

        v_min = -8.0; v_max = 8.0
        vx_min = v_min; vx_max = v_max
        vy_min = v_min; vy_max = v_max
        vz_min = v_min; vz_max = v_max

        N = 32
        Nx = N + 4; Ny = N - 4; Nz = N
        Nv_knots = 32
        Nvx_knots = Nv_knots - 2; Nvy_knots = Nv_knots + 2; Nvz_knots = Nv_knots + 4
        splineorder = 4
        splineorder_vx = splineorder; splineorder_vy = splineorder; splineorder_vz = splineorder
        r = 5

        # Initial value f(x,v) = funcx(x)*funcv(v)
        funcx(x::Vector{Float64},y::Vector{Float64},z::Vector{Float64}) = Initialize.compute_fx(x,y,z,alpha,beta,gamma,a,b,c)
        funcv(vx::Vector{Float64},vy::Vector{Float64},vz::Vector{Float64}) = Initialize.compute_fv1(vx,vy,vz,m)

        xdomain = Initialize.init_domain_period(x_min,x_max,Nx,y_min,y_max,Ny,z_min,z_max,Nz)
        (FourierCoefsGradient_x,FourierCoefsHessian_x,FourierCoefsPoisson_x) = Fourier.init_fouriercoefs(xdomain)
        x = xdomain.comp1; y = xdomain.comp2; z = xdomain.comp3
        Nx = xdomain.Ncomp1; Ny = xdomain.Ncomp2; Nz = xdomain.Ncomp3; NxDom = xdomain.NDom
        Lx = xdomain.Lcomp1; Ly = xdomain.Lcomp2; Lz = xdomain.Lcomp3
        dx = xdomain.dcomp1; dy = xdomain.dcomp2; dz = xdomain.dcomp3; dxDom = xdomain.dDom

        boundcondsvx = Nothing()
        boundcondsvy = Nothing()
        boundcondsvz = Nothing()
        BSplines_v = Initialize.init_bsplines(vx_min,vx_max,Nvx_knots,splineorder_vx,
                                                vy_min,vy_max,Nvy_knots,splineorder_vy,
                                                vz_min,vz_max,Nvz_knots,splineorder_vz,
                                                boundcondsvx,boundcondsvy,boundcondsvz)
        bsplines_vx = BSplines_v.bsplines_comp1; bsplines_vy = BSplines_v.bsplines_comp2; bsplines_vz = BSplines_v.bsplines_comp3
        vdomain = Initialize.init_domain_nonperiod(v_min,v_max,v_min,v_max,v_min,v_max,BSplines_v)
        vx = vdomain.comp1; vy = vdomain.comp2; vz = vdomain.comp3
        Nvx = vdomain.Ncomp1; Nvy = vdomain.Ncomp2; Nvz = vdomain.Ncomp3; NvDom = vdomain.NDom

        # Gaussian quadrature parameters
        Nvx_quad = cld(2*splineorder_vx-1,2); Nvy_quad = cld(2*splineorder_vy-1,2); Nvz_quad = cld(2*splineorder_vz-1,2)
        (vx_quad,vx_weights) = gausslegendre(Nvx_quad); (vy_quad,vy_weights) = gausslegendre(Nvy_quad); (vz_quad,vz_weights) = gausslegendre(Nvz_quad)
        bsplines3 = (bsplines_vx,bsplines_vy,bsplines_vz)
        quadpoints3 = (vx_quad,vy_quad,vz_quad)
        quadweights3 = (vx_weights,vy_weights,vz_weights)

        BoundaryTensorsPhi = zero_boundarytensors(Nvx,Nvy,Nvz)
        BoundaryTensorsPsi = BoundaryTensorsPhi

        GalerkinMatrices_v = mySplines.compute_galerkin_matrices(BSplines_v)
        GalerkinTensors_v = mySplines.compute_galerkin_tensors(BSplines_v)
        SplinesDLRintegs_v = mySplines.compute_dynlowrank_integrals(BSplines_v)
        ConjGradParams_XVupdate = mySplines.initialize_cg_parameters((Nvx-2,Nvy-2,Nvz-2),r,apply_poisson,apply_poisson,tol_CG,cg_maxiters)
        ConjGradParams_Supdate = mySplines.initialize_cg_parameters((Nvx-2,Nvy-2,Nvz-2),r,apply_poisson,apply_poisson,tol_CG,cg_maxiters)
        (X,Vcoefs,phicoefs,psicoefs,S) = Initialize.compute_fInit_svd(xdomain,vdomain,r,funcx,funcv,bsplines3,quadpoints3,quadweights3,GalerkinMatrices_v)
        fInit_svd = Structs.fSVD3D(S,X,Vcoefs,phicoefs,psicoefs,r,Nx,Ny,Nz,NxDom,Nvx,Nvy,Nvz,NvDom,kappa,m)

        Ir = eye(r)
        dts = [0.0,1.0]
        advections = [("off","off","off"),("ones","ones","ones")]
        @testset verbose = true "dt = $(dts[n]), advection = $(advections[n])" for n = eachindex(dts)
            SplinesDLRintegs_v = mySplines.compute_dynlowrank_integrals(BSplines_v;advection=advections[n])
            (CoefsXupdate,CoefsVupdate) = TwoParticle.compute_coefficients_XVupdate(fInit_svd,FourierCoefsGradient_x,FourierCoefsPoisson_x,GalerkinMatrices_v,BoundaryTensorsPhi,
                                                                                    BoundaryTensorsPsi,GalerkinTensors_v,SplinesDLRintegs_v,ConjGradParams_XVupdate;advection_v=advections[n])
            CoefsSupdate = TwoParticle.compute_coefficients_Supdate(fInit_svd,FourierCoefsGradient_x,FourierCoefsPoisson_x,GalerkinMatrices_v,BoundaryTensorsPhi,
                                                                    BoundaryTensorsPsi,GalerkinTensors_v,SplinesDLRintegs_v,ConjGradParams_Supdate;advection_v=advections[n])
        
            TensorOperations.@tensor K[m1,m2,m3,i2] := X[m1,m2,m3,i1] * S[i1,i2] 
            Knew = timeInteg(K_in->TwoParticle.Kstep(K_in,FourierCoefsGradient_x,CoefsXupdate,kappa,m,0.0),K,dts[n])
            K = reshape(K,(Nx*Ny*Nz,r))
            Knew = reshape(Knew,(Nx*Ny*Nz,r))
            QR_Knew = LinearAlgebra.qr(Knew)
            Xnew = Matrix(QR_Knew.Q)
            Mmat = Xnew'*reshape(X,(Nx*Ny*Nz,r))
            XTXnew = Xnew'*Xnew
            error_K = norm(K.-Knew)/norm(K)
            error_XTXnew = norm(Ir.-XTXnew)/norm(Ir)
            if dts[n] == 0.0
                @test error_K <= test_tolerance
            else
                @test error_K > test_tolerance
            end
            @test error_XTXnew <= test_tolerance
            #println("error_K = ",error_K)
            #println("error_XTXnew = ",error_XTXnew)

            TensorOperations.@tensor Lcoefs[l1,l2,l3,i1] := Vcoefs[l1,l2,l3,i2] * S[i1,i2]
            Lcoefsnew = timeInteg(Lcoefs_in->TwoParticle.Lstep(Lcoefs_in,GalerkinMatrices_v,SplinesDLRintegs_v,CoefsVupdate,kappa,m,0.0),Lcoefs,dts[n])
            (Vcoefsnew,_) = mySplines.qr(Lcoefsnew,GalerkinMatrices_v)
            Nmat = InnerProducts.compute_e0_tenop(Vcoefsnew,Vcoefs,GalerkinMatrices_v)
            VTVnew = InnerProducts.compute_e0_tenop(Vcoefsnew,Vcoefsnew,GalerkinMatrices_v)
            error_Lcoefs = norm(Lcoefs.-Lcoefsnew)/norm(Lcoefs)
            error_VTVnew = norm(Ir.-VTVnew)/norm(Ir)
            if dts[n] == 0.0
                @test error_Lcoefs <= test_tolerance
            else
                @test error_Lcoefs > test_tolerance
            end
            @test error_VTVnew <= test_tolerance
            #println("error_Lcoefs = ",error_Lcoefs)
            #println("error_VTVnew = ",error_VTVnew)

            Snew = timeInteg(S_in->TwoParticle.Sstep_BUG(S_in,CoefsSupdate,kappa,m,0.0),S,dts[n])
            error_S = norm(S.-Snew)/norm(S)
            if dts[n] == 0.0
                @test error_S <= test_tolerance
            else
                @test error_S > test_tolerance
            end
            # println("error_S = ",error_S)
        end
    end

    @testset verbose = false "Timestep in updating f(x,v,t)" begin

        tol_CG = 1e-8
        cg_maxiters = 200
        apply_poisson = mySplines.apply_poisson1_tenop_nobconds
        timeInteg = Integrators.rungekutta

        m = 1.0; kappa = -1; a = 0.5; b = a; c = a; alpha = 0.01; beta = alpha; gamma = alpha
        @assert (a == b) && (b == c)
        @assert (alpha == beta) && (beta == gamma)
        x_min = 0.0; x_max = 2*pi/a
        y_min = 0.0; y_max = 2*pi/b
        z_min = 0.0; z_max = 2*pi/c

        v_min = -8.0; v_max = 8.0
        vx_min = v_min; vx_max = v_max
        vy_min = v_min; vy_max = v_max
        vz_min = v_min; vz_max = v_max

        N = 16
        Nx = N + 4; Ny = N - 4; Nz = N
        Nv_knots = 16
        Nvx_knots = Nv_knots - 2; Nvy_knots = Nv_knots + 2; Nvz_knots = Nv_knots + 4
        splineorder = 4
        splineorder_vx = splineorder; splineorder_vy = splineorder; splineorder_vz = splineorder
        r = 5

        # Initial value f(x,v) = funcx(x)*funcv(v)
        funcx(x::Vector{Float64},y::Vector{Float64},z::Vector{Float64}) = Initialize.compute_fx(x,y,z,alpha,beta,gamma,a,b,c)
        funcv(vx::Vector{Float64},vy::Vector{Float64},vz::Vector{Float64}) = Initialize.compute_fv1(vx,vy,vz,m)

        xdomain = Initialize.init_domain_period(x_min,x_max,Nx,y_min,y_max,Ny,z_min,z_max,Nz)
        (FourierCoefsGradient_x,FourierCoefsHessian_x,FourierCoefsPoisson_x) = Fourier.init_fouriercoefs(xdomain)
        x = xdomain.comp1; y = xdomain.comp2; z = xdomain.comp3
        Nx = xdomain.Ncomp1; Ny = xdomain.Ncomp2; Nz = xdomain.Ncomp3; NxDom = xdomain.NDom
        Lx = xdomain.Lcomp1; Ly = xdomain.Lcomp2; Lz = xdomain.Lcomp3
        dx = xdomain.dcomp1; dy = xdomain.dcomp2; dz = xdomain.dcomp3; dxDom = xdomain.dDom

        boundcondsvx = Nothing()
        boundcondsvy = Nothing()
        boundcondsvz = Nothing()
        BSplines_v = Initialize.init_bsplines(vx_min,vx_max,Nvx_knots,splineorder_vx,
                                                vy_min,vy_max,Nvy_knots,splineorder_vy,
                                                vz_min,vz_max,Nvz_knots,splineorder_vz,
                                                boundcondsvx,boundcondsvy,boundcondsvz)
        bsplines_vx = BSplines_v.bsplines_comp1; bsplines_vy = BSplines_v.bsplines_comp2; bsplines_vz = BSplines_v.bsplines_comp3
        vdomain = Initialize.init_domain_nonperiod(v_min,v_max,v_min,v_max,v_min,v_max,BSplines_v)
        vx = vdomain.comp1; vy = vdomain.comp2; vz = vdomain.comp3
        Nvx = vdomain.Ncomp1; Nvy = vdomain.Ncomp2; Nvz = vdomain.Ncomp3; NvDom = vdomain.NDom
        Nvx_eval = 2*Nvx; Nvy_eval = Nvx_eval; Nvz_eval = Nvx_eval
        dvx_eval = (v_max-v_min)/(Nvx_eval-1); dvy_eval = (v_max-v_min)/(Nvy_eval-1); dvz_eval = (v_max-v_min)/(Nvz_eval-1)
        vx_eval = collect(v_min:dvx_eval:v_max); vy_eval = collect(v_min:dvy_eval:v_max); vz_eval = collect(v_min:dvz_eval:v_max)

        # Gaussian quadrature parameters
        Nvx_quad = cld(2*splineorder_vx-1,2); Nvy_quad = cld(2*splineorder_vy-1,2); Nvz_quad = cld(2*splineorder_vz-1,2)
        (vx_quad,vx_weights) = gausslegendre(Nvx_quad); (vy_quad,vy_weights) = gausslegendre(Nvy_quad); (vz_quad,vz_weights) = gausslegendre(Nvz_quad)
        bsplines3 = (bsplines_vx,bsplines_vy,bsplines_vz)
        quadpoints3 = (vx_quad,vy_quad,vz_quad)
        quadweights3 = (vx_weights,vy_weights,vz_weights)

        BoundaryTensorsPhi = zero_boundarytensors(Nvx,Nvy,Nvz)
        BoundaryTensorsPsi = BoundaryTensorsPhi

        EvaluationMatrices_v = mySplines.compute_evaluation_matrices(vx_eval,vy_eval,vz_eval,BSplines_v)
        GalerkinMatrices_v = mySplines.compute_galerkin_matrices(BSplines_v)
        GalerkinTensors_v = mySplines.compute_galerkin_tensors(BSplines_v)
        SplinesDLRintegs_v = mySplines.compute_dynlowrank_integrals(BSplines_v)
        ConjGradParams_XVupdate = mySplines.initialize_cg_parameters((Nvx-2,Nvy-2,Nvz-2),r,apply_poisson,apply_poisson,tol_CG,cg_maxiters)
        ConjGradParams_Supdate = mySplines.initialize_cg_parameters((Nvx-2,Nvy-2,Nvz-2),r,apply_poisson,apply_poisson,tol_CG,cg_maxiters)
        (X,Vcoefs,phicoefs,psicoefs,S) = Initialize.compute_fInit_svd(xdomain,vdomain,r,funcx,funcv,bsplines3,quadpoints3,quadweights3,GalerkinMatrices_v)
        fInit_svd = Structs.fSVD3D(S,X,Vcoefs,phicoefs,psicoefs,r,Nx,Ny,Nz,NxDom,Nvx,Nvy,Nvz,NvDom,kappa,m)

        Bvx = EvaluationMatrices_v.Bcomp1; Bvy = EvaluationMatrices_v.Bcomp2; Bvz = EvaluationMatrices_v.Bcomp3
        TensorOperations.@tensor f_full[m1,m2,m3,n1,n2,n3] := (X[m1,m2,m3,i1] * S[i1,i2]) * (Vcoefs[l1,l2,l3,i2] * Bvx[n1,l1] * Bvy[n2,l2] * Bvz[n3,l3])

        Ir = eye(r)
        dts = [0.0,1.0]
        advections = [("off","off","off"),("ones","ones","ones")]
        @testset verbose = true "dt = $(dts[n]), advection = $(advections[n])" for n = eachindex(dts)
            SplinesDLRintegs_v = mySplines.compute_dynlowrank_integrals(BSplines_v;advection=advections[n])
            fnew = deepcopy(fInit_svd)
            TwoParticle.updatef_BUG_fixedrank!(fnew,fInit_svd,FourierCoefsGradient_x,FourierCoefsPoisson_x,GalerkinMatrices_v,BoundaryTensorsPhi,BoundaryTensorsPsi,GalerkinTensors_v,SplinesDLRintegs_v,ConjGradParams_XVupdate,ConjGradParams_Supdate,timeInteg,dts[n],0.0;advection_v=advections[n])
            Xnew = fnew.X
            Vcoefsnew = fnew.Vcoefs
            Snew = fnew.S
            TensorOperations.@tensor fnew_full[m1,m2,m3,n1,n2,n3] := (Xnew[m1,m2,m3,i1] * Snew[i1,i2]) * (Vcoefsnew[l1,l2,l3,i2] * Bvx[n1,l1] * Bvy[n2,l2] * Bvz[n3,l3])
            error_f = sqrt(trapz((vx_eval,vy_eval,vz_eval),dropdims(sum((f_full.-fnew_full).^2*dx*dy*dz,dims=(1,2,3))))) / sqrt(trapz((vx_eval,vy_eval,vz_eval),dropdims(sum(f_full.^2*dx*dy*dz,dims=(1,2,3)))))
            if dts[n] == 0.0
                @test error_f <= tolerance
            else
                @test error_f > tolerance
            end
            #println("error_f = ",error_f)
        end
    end

    @testset verbose = true "Landau collision term" begin
        # Product of cos(a*x)^2 over the three directions
        function testfuncx(x::Vector{N},y::Vector{N},z::Vector{N},a::Real) where N <: Real
            x = reshape(x,(length(x),1,1)); y = reshape(y,(1,length(y),1)); z = reshape(z,(1,1,length(z)))
            fx = cos.(a*x).^2 .* cos.(a*y).^2 .* cos.(a*z).^2
            return fx
        end

        # gamm*|v|^2/2 on the tensor grid (vx,vy,vz)
        function testfuncv(vx::Vector{N},vy::Vector{N},vz::Vector{N},gamm::Real) where N <: Real
            vx = reshape(vx,(length(vx),1,1)); vy = reshape(vy,(1,length(vy),1)); vz = reshape(vz,(1,1,length(vz)))
            fv = 0.5*gamm*(vx.^2 .+ vy.^2 .+ vz.^2)
            return fv
        end

        m = 1.0; kappa = -1; a = 0.5; alpha = 0.01
        x_min = 0.0; x_max = 2*pi/a
        y_min = 0.0; y_max = 2*pi/a
        z_min = 0.0; z_max = 2*pi/a

        v_min = -8.0; v_max = 8.0
        vx_min = v_min; vx_max = v_max
        vy_min = v_min; vy_max = v_max
        vz_min = v_min; vz_max = v_max

        N = 32
        Nx = N
        Ny = N
        Nz = N
        Nv_knots = 50
        Nvx_knots = Nv_knots
        Nvy_knots = Nv_knots
        Nvz_knots = Nv_knots
        splineorder = 6
        splineorder_vx = splineorder
        splineorder_vy = splineorder
        splineorder_vz = splineorder
        r = 2
        @assert r == 2 "test assumes r == 2, actual value: $(r)"

        advection_x = ("off","off","off")
        advection_v = ("off","off","off")

        xdomain = Initialize.init_domain_period(x_min,x_max,Nx,y_min,y_max,Ny,z_min,z_max,Nz)
        (FourierCoefsGradient_x,FourierCoefsHessian_x,FourierCoefsPoisson_x) = Fourier.init_fouriercoefs(xdomain)

        boundcondsvx = Nothing()
        boundcondsvy = Nothing()
        boundcondsvz = Nothing()
        BSplines_v = Initialize.init_bsplines(vx_min,vx_max,Nvx_knots,splineorder_vx,
                                              vy_min,vy_max,Nvy_knots,splineorder_vy,
                                              vz_min,vz_max,Nvz_knots,splineorder_vz,
                                              boundcondsvx,boundcondsvy,boundcondsvz)
        bsplinesvx = BSplines_v.bsplines_comp1
        bsplinesvy = BSplines_v.bsplines_comp2
        bsplinesvz = BSplines_v.bsplines_comp3
        vdomain = Initialize.init_domain_nonperiod(v_min,v_max,v_min,v_max,v_min,v_max,BSplines_v)

        # Gaussian quadrature parameters
        Nvx_quad = cld(2*splineorder_vx-1,2)
        Nvy_quad = cld(2*splineorder_vy-1,2)
        Nvz_quad = cld(2*splineorder_vz-1,2)
        (vx_quad,vx_weights) = gausslegendre(Nvx_quad)
        (vy_quad,vy_weights) = gausslegendre(Nvy_quad)
        (vz_quad,vz_weights) = gausslegendre(Nvz_quad)
        bsplines3 = (bsplinesvx,bsplinesvy,bsplinesvz)
        quadpoints3 = (vx_quad,vy_quad,vz_quad)
        quadweights3 = (vx_weights,vy_weights,vz_weights)

        x = xdomain.comp1
        y = xdomain.comp2
        z = xdomain.comp3
        Nx = xdomain.Ncomp1
        Ny = xdomain.Ncomp2
        Nz = xdomain.Ncomp3
        NxDom = xdomain.NDom
        Lx = xdomain.Lcomp1
        Ly = xdomain.Lcomp2
        Lz = xdomain.Lcomp3
        dx = xdomain.dcomp1
        dy = xdomain.dcomp2
        dz = xdomain.dcomp3
        dxDom = xdomain.dDom
        vx = vdomain.comp1
        vy = vdomain.comp2
        vz = vdomain.comp3
        Nvx = vdomain.Ncomp1
        Nvy = vdomain.Ncomp2
        Nvz = vdomain.Ncomp3
        NvDom = vdomain.NDom
        dvx = vdomain.dcomp1
        dvy = vdomain.dcomp2
        dvz = vdomain.dcomp3

        Nvx_eval = Nvx
        Nvy_eval = Nvx_eval
        Nvz_eval = Nvx_eval
        dvx_eval = (v_max-v_min)/(Nvx_eval-1)
        dvy_eval = (v_max-v_min)/(Nvy_eval-1)
        dvz_eval = (v_max-v_min)/(Nvz_eval-1)
        vx_eval = collect(v_min:dvx_eval:v_max)
        vy_eval = collect(v_min:dvy_eval:v_max)
        vz_eval = collect(v_min:dvz_eval:v_max)
        vs_eval = (vx_eval,vy_eval,vz_eval)

        EvaluationMatrices_v = mySplines.compute_evaluation_matrices(vx_eval,vy_eval,vz_eval,BSplines_v)
        GalerkinMatrices_v = mySplines.compute_galerkin_matrices(BSplines_v)
        GalerkinTensors_v = mySplines.compute_galerkin_tensors(BSplines_v)
        SplinesDLRintegs_v = mySplines.compute_dynlowrank_integrals(BSplines_v;advection=advection_x)

        Bvx = EvaluationMatrices_v.Bcomp1
        Bvy = EvaluationMatrices_v.Bcomp2
        Bvz = EvaluationMatrices_v.Bcomp3
        Mvx = GalerkinMatrices_v.Mcomp1
        Mvy = GalerkinMatrices_v.Mcomp2
        Mvz = GalerkinMatrices_v.Mcomp3

        # True values of integrals for (r = 2) computed using Mathematica
        e6_true =  [[[248.1060247404231,248.0874209744149];;
                            [251.7709666440345,248.0502134423985]];;;
                           [[251.7709666440345,248.0502134423985];;
                            [255.5661349097033,248.1060247404231]]]
        # True values of the projected collision term for f = fv_{i}, phi = psi = fv_{j}, with the gaussians
        # fv_{i}(v) = (i/(2*pi))^(3/2)*exp(-i*|v|^2/2), and the test function w_{k}(v) = k*|v|^2/2:
        #   int( -fv_{i}*grad(w_{k}).grad(fv_{j}) + grad(w_{k}).(Hess(fv_{j})*grad(fv_{i})) ) dv
        #     = k*int( fv_{i}*fv_{j}*( j*(1+i)*|v|^2 - i*j^2*|v|^4 ) ) dv
        e5_true = zeros((r,r,r))
        for j = 1:r, i = 1:r, k = 1:r
            s = i+j
            e5_true[k,i,j] = k*(i*j/(2*pi*s))^1.5*( 3*j*(1+i)/s - 15*i*j^2/s^2 )
        end
        fxs = cat([Initialize.compute_fx(x,y,z,alpha,alpha,alpha,i*a,i*a,i*a) for i = 1:r]...;dims=4)
        TensorOperations.@tensor g3_true[ip1,k] := e6_true[ip1,i,j] * e5_true[k,i,j]
        g1_true = zeros((Nx,Ny,Nz,r))
        for j = 1:r, i = 1:r, k = 1:r
            g1_true[:,:,:,k] .+= fxs[:,:,:,i].*fxs[:,:,:,j]*e5_true[k,i,j]
        end
        testVeval_true = zeros((Nvx_eval,Nvy_eval,Nvz_eval,r))
        testX = zeros((Nx,Ny,Nz,r))
        testVrhs = zeros((Nvx,Nvy,Nvz,r))
        for j = 1:r
            testVeval_true[:,:,:,j] = testfuncv(vx_eval,vy_eval,vz_eval,j)
            testX[:,:,:,j] = testfuncx(x,y,z,j*a)
            testVrhs[:,:,:,j] = mySplines.integrate_bsplines_gaussquad((vx,vy,vz)->testfuncv(vx,vy,vz,j),bsplines3,quadpoints3,quadweights3)
        end
        testVcoefs = mySplines.sptdm(testVrhs,Mvx,Mvy,Mvz)
        testVeval = mySplines.spttm(testVcoefs,Bvx,Bvy,Bvz)

        errors_testVeval = zeros((r,))
        for i = 1:r
                errors_testVeval[i] = sqrt(trapz((vx_eval,vy_eval,vz_eval),(testVeval_true[:,:,:,i].-testVeval[:,:,:,i]).^2))
                norm_testVeval_true = sqrt(trapz((vx_eval,vy_eval,vz_eval),testVeval_true[:,:,:,i].^2))
                if norm_testVeval_true > 0.0
                    errors_testVeval[i] = errors_testVeval[i]/norm_testVeval_true
                else
                    errors_testVeval[i] = errors_testVeval[i]/sqrt(Nvx_eval*Nvy_eval*Nvz_eval)
                end
        end
        error_testVeval = sum(errors_testVeval)/sqrt(r)
        @test error_testVeval <= tolerance
        #println("error_testVeval = ",error_testVeval)

        X = zeros((Nx,Ny,Nz,r))
        Vcoefs = zeros((Nvx,Nvy,Nvz,r))
        S = eye(r)
        for i = 1:r
            X[:,:,:,i] = Initialize.compute_fx(x,y,z,alpha,alpha,alpha,i*a,i*a,i*a)
            Vcoefs[:,:,:,i] = mySplines.sptdm(reshape(mySplines.integrate_bsplines_gaussquad((vx,vy,vz)->Initialize.compute_fv1(vx,vy,vz,i),bsplines3,quadpoints3,quadweights3),(Nvx,Nvy,Nvz,1)),Mvx,Mvy,Mvz)
        end

        e6test = InnerProducts.compute_e6_tenop(testX,X,X)*dx*dy*dz
        error_e6 = norm(e6test.-e6_true)/sqrt(r*r*r)
        @test error_e6 <= tolerance
        #println("error_e6 = ",error_e6)

        CVV = InnerProducts.compute_CVV_tenop(Vcoefs,Vcoefs,Vcoefs,GalerkinTensors_v)
        e5test = InnerProducts.compute_e5_tenop(testVcoefs,CVV)
        error_e5 = norm(e5test.-e5_true)/sqrt(r*r*r)
        @test error_e5 <= tolerance
        #println("error_e5 = ",error_e5)

        g1 = Coefficients.compute_g1_tenop(X,X,e5test,S,S)
        error_g1 = norm(g1.-g1_true)*sqrt(dx*dy*dz/r)
        @test error_g1 <= tolerance
        #println("error_g1 = ",error_g1)

        g2 = Coefficients.compute_g2_tenop(CVV,e6test,S,S)
        TensorOperations.@tensor g3_fromg2[ip1,ip2] := testVcoefs[lp1,lp2,lp3,ip2] * g2[lp1,lp2,lp3,ip1]
        g3 = Coefficients.compute_g3_tenop(S,S,e6test,e5test)

        error_g2 = norm(g3_fromg2.-g3)/sqrt(r*r)
        @test error_g2 <= tolerance
        #println("error_g2 = ",error_g2)

        error_g3fromg2 = norm(g3_fromg2.-g3_true)/sqrt(r*r)
        @test error_g3fromg2 <= tolerance
        #println("error_g3fromg2 = ",error_g3fromg2)

        error_g3 = norm(g3.-g3_true)/sqrt(r*r)
        @test error_g3 <= tolerance
        #println("error_g3 = ",error_g3)
    end
end