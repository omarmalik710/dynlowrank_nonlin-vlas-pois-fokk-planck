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

runtests_dynlowrank3D3D(;tolerance=1e-3::Float64) = @testset verbose = true "[3D3D] TESTS FOR DYNLOWRANK WITH FOURIER AND B-SPLINES BASES" begin

    @testset "Initial value" begin

        m = 1.0; kap = -1; a = 0.5; b = a; c = a; alpha = 0.01; beta = alpha; gamma = alpha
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
        fInit_svd = Structs.fSVD3D(S,X,Vcoefs,phicoefs,psicoefs,r,Nx,Ny,Nz,NxDom,Nvx,Nvy,Nvz,NvDom,kap,m)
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

        m = 1.0; kap = -1; a = 0.5; b = a; c = a; alpha = 0.01; beta = alpha; gamma = alpha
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
        fInit_svd = Structs.fSVD3D(S,X,Vcoefs,phicoefs,psicoefs,r,Nx,Ny,Nz,NxDom,Nvx,Nvy,Nvz,NvDom,kap,m)
        S = fInit_svd.S
        X = fInit_svd.X
        Vcoefs = fInit_svd.Vcoefs
                
        Ir = eye(r)
                
        XTX = InnerProducts.compute_c0_tenop(X,X)
        error_XTX = norm(Ir.-XTX)/norm(Ir)
        @test error_XTX <= tolerance
        #println("error_XTX = ",error_XTX)
                
        VTV = InnerProducts.compute_c0_tenop(Vcoefs,Vcoefs,GalerkinMatrices_v)
        error_VTV = norm(Ir.-VTV)/norm(Ir)
        @test error_VTV <= tolerance
        #println("error_VTV = ",error_VTV)
    end

    @testset "Poisson and advection in x" begin

        function compute_f0true(x::Vector{Float64},y::Vector{Float64},z::Vector{Float64},
                                alpha::Float64,beta::Float64,gamma::Float64,a::Float64,b::Float64,c::Float64)
            Nx = length(x); Ny = length(y); Nz = length(z)
            x = reshape(x,(Nx,1,1,1)); y = reshape(y,(1,Ny,1,1)); z = reshape(z,(1,1,Nz,1))
            oneslikex = ones(size(x)); oneslikey = ones(size(y)); oneslikez = ones(size(z))
        
            f0 = zeros((3,Nx,Ny,Nz,1))
            f0[1,:,:,:,:] = -(alpha/a)*sin.(a*x).*oneslikey.*oneslikez
            f0[2,:,:,:,:] = -(beta/b)*oneslikex.*sin.(b*y).*oneslikez
            f0[3,:,:,:,:] = -(gamma/c)*oneslikex.*oneslikey.*sin.(c*z)
            return f0
        end

        m = 1.0; kap = -1; a = 0.5; b = a; c = a; alpha = 0.01; beta = alpha; gamma = alpha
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

        funcx(x::Vector{Float64},y::Vector{Float64},z::Vector{Float64}) = Initialize.compute_fx(x,y,z,alpha,beta,gamma,a,b,c)
        funcv(vx::Vector{Float64},vy::Vector{Float64},vz::Vector{Float64}) = Initialize.compute_fv1(vx,vy,vz,m)

        xdomain = Initialize.init_domain_period(x_min,x_max,Nx,y_min,y_max,Ny,z_min,z_max,Nz)
        (FourierCoefsGradient_x,FourierCoefsHessian_x,FourierCoefsPoisson_x) = Fourier.init_fouriercoefs(xdomain)
        x = xdomain.comp1; y = xdomain.comp2; z = xdomain.comp3
        Nx = xdomain.Ncomp1; Ny = xdomain.Ncomp2; Nz = xdomain.Ncomp3; NxDom = xdomain.NDom
        Lx = xdomain.Lcomp1; Ly = xdomain.Lcomp2; Lz = xdomain.Lcomp3
        dx = xdomain.dcomp1; dy = xdomain.dcomp2; dz = xdomain.dcomp3; dxDom = xdomain.dDom
        f0_true = compute_f0true(x,y,z,alpha,beta,gamma,a,b,c)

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
        fInit_svd = Structs.fSVD3D(S,X,Vcoefs,phicoefs,psicoefs,r,Nx,Ny,Nz,NxDom,Nvx,Nvy,Nvz,NvDom,kap,m)

        advections = [("off","off","off"),("ones","ones","ones"),("zeros","zeros","zeros"),
                        ("ones","zeros","zeros"),("zeros","ones","zeros"),("zeros","zeros","ones"),
                        ("ones","ones","zeros"),("ones","zeros","ones"),("zeros","ones","ones")]
        len_advecs = length(advections)

        # Append true values of components of f0, which each have three axes, for each advection case along the fourth axis
        f0s_true = zeros((3,Nx,Ny,Nz,len_advecs))
        ones3D = ones((Nx,Ny,Nz))
        zeros3D = zeros((Nx,Ny,Nz))
        f0s_true[1,:,:,:,:] = [f0_true[1,:,:,:,1];;;;ones3D;;;;zeros3D;;;;
                                ones3D;;;;zeros3D;;;;zeros3D;;;;
                                ones3D;;;;ones3D;;;;zeros3D]
        f0s_true[2,:,:,:,:] = [f0_true[2,:,:,:,1];;;;ones3D;;;;zeros3D;;;;
                                zeros3D;;;;ones3D;;;;zeros3D;;;;
                                ones3D;;;;zeros3D;;;;ones3D]
        f0s_true[3,:,:,:,:] = [f0_true[3,:,:,:,1];;;;ones3D;;;;zeros3D;;;;
                                zeros3D;;;;zeros3D;;;;ones3D;;;;
                                zeros3D;;;;ones3D;;;;ones3D]
        @assert len_advecs == size(f0s_true)[end]
        @testset "advection = $(advections[n])" for n = eachindex(advections)
            f0 = Coefficients.compute_f0_tenop(fInit_svd,SplinesDLRintegs_v,FourierCoefsPoisson_x;advection=advections[n])
            error_f0 = norm(f0s_true[:,:,:,:,n].-f0)*sqrt(dx*dy*dz/3)
            norm_f0_true = norm(f0s_true[:,:,:,:,n])*sqrt(dx*dy*dz/3)
            if norm_f0_true > 0.0
                error_f0 = error_f0/norm_f0_true
            end
            @test error_f0 <= tolerance
            #println("error_f0 = ",error_f0)
        end
    end

    @testset verbose = false "K- and L-steps: advection coefficients in x and v" begin

        function compute_f0true(x::Vector{Float64},y::Vector{Float64},z::Vector{Float64},
                                alpha::Float64,beta::Float64,gamma::Float64,a::Float64,b::Float64,c::Float64)
            Nx = length(x); Ny = length(y); Nz = length(z)
            x = reshape(x,(Nx,1,1,1)); y = reshape(y,(1,Ny,1,1)); z = reshape(z,(1,1,Nz,1))
            oneslikex = ones(size(x)); oneslikey = ones(size(y)); oneslikez = ones(size(z))
        
            f0 = zeros((3,Nx,Ny,Nz,1))
            f0[1,:,:,:,:] = -(alpha/a)*sin.(a*x).*oneslikey.*oneslikez
            f0[2,:,:,:,:] = -(beta/b)*oneslikex.*sin.(b*y).*oneslikez
            f0[3,:,:,:,:] = -(gamma/c)*oneslikex.*oneslikey.*sin.(c*z)
            return f0
        end

        cg_tol = 1e-8
        cg_maxiters = 200
        apply_sylvester_nobconds = mySplines.apply_poisson1_tenop_nobconds

        m = 1.0; kap = -1; a = 0.5; b = a; c = a; alpha = 0.01; beta = alpha; gamma = alpha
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

        funcx(x::Vector{Float64},y::Vector{Float64},z::Vector{Float64}) = Initialize.compute_fx(x,y,z,alpha,beta,gamma,a,b,c)
        funcv(vx::Vector{Float64},vy::Vector{Float64},vz::Vector{Float64}) = Initialize.compute_fv1(vx,vy,vz,m)

        xdomain = Initialize.init_domain_period(x_min,x_max,Nx,y_min,y_max,Ny,z_min,z_max,Nz)
        (FourierCoefsGradient_x,FourierCoefsHessian_x,FourierCoefsPoisson_x) = Fourier.init_fouriercoefs(xdomain)
        x = xdomain.comp1; y = xdomain.comp2; z = xdomain.comp3
        Nx = xdomain.Ncomp1; Ny = xdomain.Ncomp2; Nz = xdomain.Ncomp3; NxDom = xdomain.NDom
        Lx = xdomain.Lcomp1; Ly = xdomain.Lcomp2; Lz = xdomain.Lcomp3
        dx = xdomain.dcomp1; dy = xdomain.dcomp2; dz = xdomain.dcomp3; dxDom = xdomain.dDom
        f0_true = compute_f0true(x,y,z,alpha,beta,gamma,a,b,c)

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
        ConjGradParams_XVupdate = mySplines.initialize_cg_parameters((Nvx-2,Nvy-2,Nvz-2),r,apply_sylvester_nobconds,apply_sylvester_nobconds,cg_tol,cg_maxiters)
        (X,Vcoefs,phicoefs,psicoefs,S) = Initialize.compute_fInit_svd(xdomain,vdomain,r,funcx,funcv,bsplines3,quadpoints3,quadweights3,GalerkinMatrices_v)
        fInit_svd = Structs.fSVD3D(S,X,Vcoefs,phicoefs,psicoefs,r,Nx,Ny,Nz,NxDom,Nvx,Nvy,Nvz,NvDom,kap,m)

        advections = [("ones","ones","ones"),("zeros","zeros","zeros"),
                        ("ones","zeros","zeros"),("zeros","ones","zeros"),("zeros","zeros","ones"),
                        ("ones","ones","zeros"),("ones","zeros","ones"),("zeros","ones","ones")]
        len_advecs = length(advections)

        Mvx = GalerkinMatrices_v.Mcomp1_00; Mvy = GalerkinMatrices_v.Mcomp2_00; Mvz = GalerkinMatrices_v.Mcomp3_00
        Ovx = zeros((Nvx,Nvx)); Ovy = zeros((Nvy,Nvy)); Ovz = zeros((Nvz,Nvz))
        # Append true values of b1is (i = vx,vy,vz), which each have two axes, for each advection case along the third axis.
        # Then copy along the fourth axis to account for double-loops over the advection cases
        b1vxs_true = [[Mvx;;;Ovx;;;Mvx;;;Ovx;;;Ovx;;;Mvx;;;Mvx;;;Ovx];;;;
                        [Mvx;;;Ovx;;;Mvx;;;Ovx;;;Ovx;;;Mvx;;;Mvx;;;Ovx];;;;
                        [Mvx;;;Ovx;;;Mvx;;;Ovx;;;Ovx;;;Mvx;;;Mvx;;;Ovx];;;;
                        [Mvx;;;Ovx;;;Mvx;;;Ovx;;;Ovx;;;Mvx;;;Mvx;;;Ovx];;;;
                        [Mvx;;;Ovx;;;Mvx;;;Ovx;;;Ovx;;;Mvx;;;Mvx;;;Ovx];;;;
                        [Mvx;;;Ovx;;;Mvx;;;Ovx;;;Ovx;;;Mvx;;;Mvx;;;Ovx];;;;
                        [Mvx;;;Ovx;;;Mvx;;;Ovx;;;Ovx;;;Mvx;;;Mvx;;;Ovx];;;;
                        [Mvx;;;Ovx;;;Mvx;;;Ovx;;;Ovx;;;Mvx;;;Mvx;;;Ovx]]
        b1vys_true = [[Mvy;;;Ovy;;;Ovy;;;Mvy;;;Ovy;;;Mvy;;;Ovy;;;Mvy];;;;
                        [Mvy;;;Ovy;;;Ovy;;;Mvy;;;Ovy;;;Mvy;;;Ovy;;;Mvy];;;;
                        [Mvy;;;Ovy;;;Ovy;;;Mvy;;;Ovy;;;Mvy;;;Ovy;;;Mvy];;;;
                        [Mvy;;;Ovy;;;Ovy;;;Mvy;;;Ovy;;;Mvy;;;Ovy;;;Mvy];;;;
                        [Mvy;;;Ovy;;;Ovy;;;Mvy;;;Ovy;;;Mvy;;;Ovy;;;Mvy];;;;
                        [Mvy;;;Ovy;;;Ovy;;;Mvy;;;Ovy;;;Mvy;;;Ovy;;;Mvy];;;;
                        [Mvy;;;Ovy;;;Ovy;;;Mvy;;;Ovy;;;Mvy;;;Ovy;;;Mvy];;;;
                        [Mvy;;;Ovy;;;Ovy;;;Mvy;;;Ovy;;;Mvy;;;Ovy;;;Mvy]]
        b1vzs_true = [[Mvz;;;Ovz;;;Ovz;;;Ovz;;;Mvz;;;Ovz;;;Mvz;;;Mvz];;;;
                        [Mvz;;;Ovz;;;Ovz;;;Ovz;;;Mvz;;;Ovz;;;Mvz;;;Mvz];;;;
                        [Mvz;;;Ovz;;;Ovz;;;Ovz;;;Mvz;;;Ovz;;;Mvz;;;Mvz];;;;
                        [Mvz;;;Ovz;;;Ovz;;;Ovz;;;Mvz;;;Ovz;;;Mvz;;;Mvz];;;;
                        [Mvz;;;Ovz;;;Ovz;;;Ovz;;;Mvz;;;Ovz;;;Mvz;;;Mvz];;;;
                        [Mvz;;;Ovz;;;Ovz;;;Ovz;;;Mvz;;;Ovz;;;Mvz;;;Mvz];;;;
                        [Mvz;;;Ovz;;;Ovz;;;Ovz;;;Mvz;;;Ovz;;;Mvz;;;Mvz];;;;
                        [Mvz;;;Ovz;;;Ovz;;;Ovz;;;Mvz;;;Ovz;;;Mvz;;;Mvz]]

        ones3D = ones((Nx,Ny,Nz))
        zeros3D = zeros((Nx,Ny,Nz))
        # Append true values of components of f0, which each have three axes, for each advection case along the fourth axis
        # Then copy along the fifth axis to account for double-loops over the advection cases
        f0s_true = zeros((3,Nx,Ny,Nz,len_advecs,len_advecs))
        f0s_true[1,:,:,:,:,:] = [[ones3D;;;;zeros3D;;;;ones3D;;;;zeros3D;;;;zeros3D;;;;ones3D;;;;ones3D;;;;zeros3D];;;;;
                                    [ones3D;;;;zeros3D;;;;ones3D;;;;zeros3D;;;;zeros3D;;;;ones3D;;;;ones3D;;;;zeros3D];;;;;
                                    [ones3D;;;;zeros3D;;;;ones3D;;;;zeros3D;;;;zeros3D;;;;ones3D;;;;ones3D;;;;zeros3D];;;;;
                                    [ones3D;;;;zeros3D;;;;ones3D;;;;zeros3D;;;;zeros3D;;;;ones3D;;;;ones3D;;;;zeros3D];;;;;
                                    [ones3D;;;;zeros3D;;;;ones3D;;;;zeros3D;;;;zeros3D;;;;ones3D;;;;ones3D;;;;zeros3D];;;;;
                                    [ones3D;;;;zeros3D;;;;ones3D;;;;zeros3D;;;;zeros3D;;;;ones3D;;;;ones3D;;;;zeros3D];;;;;
                                    [ones3D;;;;zeros3D;;;;ones3D;;;;zeros3D;;;;zeros3D;;;;ones3D;;;;ones3D;;;;zeros3D];;;;;
                                    [ones3D;;;;zeros3D;;;;ones3D;;;;zeros3D;;;;zeros3D;;;;ones3D;;;;ones3D;;;;zeros3D]]
        f0s_true[2,:,:,:,:,:] = [[ones3D;;;;zeros3D;;;;zeros3D;;;;ones3D;;;;zeros3D;;;;ones3D;;;;zeros3D;;;;ones3D];;;;;
                                    [ones3D;;;;zeros3D;;;;zeros3D;;;;ones3D;;;;zeros3D;;;;ones3D;;;;zeros3D;;;;ones3D];;;;;
                                    [ones3D;;;;zeros3D;;;;zeros3D;;;;ones3D;;;;zeros3D;;;;ones3D;;;;zeros3D;;;;ones3D];;;;;
                                    [ones3D;;;;zeros3D;;;;zeros3D;;;;ones3D;;;;zeros3D;;;;ones3D;;;;zeros3D;;;;ones3D];;;;;
                                    [ones3D;;;;zeros3D;;;;zeros3D;;;;ones3D;;;;zeros3D;;;;ones3D;;;;zeros3D;;;;ones3D];;;;;
                                    [ones3D;;;;zeros3D;;;;zeros3D;;;;ones3D;;;;zeros3D;;;;ones3D;;;;zeros3D;;;;ones3D];;;;;
                                    [ones3D;;;;zeros3D;;;;zeros3D;;;;ones3D;;;;zeros3D;;;;ones3D;;;;zeros3D;;;;ones3D];;;;;
                                    [ones3D;;;;zeros3D;;;;zeros3D;;;;ones3D;;;;zeros3D;;;;ones3D;;;;zeros3D;;;;ones3D]]
        f0s_true[3,:,:,:,:,:] = [[ones3D;;;;zeros3D;;;;zeros3D;;;;zeros3D;;;;ones3D;;;;zeros3D;;;;ones3D;;;;ones3D];;;;;
                                    [ones3D;;;;zeros3D;;;;zeros3D;;;;zeros3D;;;;ones3D;;;;zeros3D;;;;ones3D;;;;ones3D];;;;;
                                    [ones3D;;;;zeros3D;;;;zeros3D;;;;zeros3D;;;;ones3D;;;;zeros3D;;;;ones3D;;;;ones3D];;;;;
                                    [ones3D;;;;zeros3D;;;;zeros3D;;;;zeros3D;;;;ones3D;;;;zeros3D;;;;ones3D;;;;ones3D];;;;;
                                    [ones3D;;;;zeros3D;;;;zeros3D;;;;zeros3D;;;;ones3D;;;;zeros3D;;;;ones3D;;;;ones3D];;;;;
                                    [ones3D;;;;zeros3D;;;;zeros3D;;;;zeros3D;;;;ones3D;;;;zeros3D;;;;ones3D;;;;ones3D];;;;;
                                    [ones3D;;;;zeros3D;;;;zeros3D;;;;zeros3D;;;;ones3D;;;;zeros3D;;;;ones3D;;;;ones3D];;;;;
                                    [ones3D;;;;zeros3D;;;;zeros3D;;;;zeros3D;;;;ones3D;;;;zeros3D;;;;ones3D;;;;ones3D]]

        Ir = eye(r)
        Or = zeros((r,r))
        # Append true values of components of e1 and f1, which each have two axes, for each advection case along the third axis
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
        f1s_true = zeros((3,r,r,len_advecs,len_advecs))
        f1s_true[1,:,:,:,:] = [[Ir;;;Or;;;Ir;;;Or;;;Or;;;Ir;;;Ir;;;Or];;;;
                                [Ir;;;Or;;;Ir;;;Or;;;Or;;;Ir;;;Ir;;;Or];;;;
                                [Ir;;;Or;;;Ir;;;Or;;;Or;;;Ir;;;Ir;;;Or];;;;
                                [Ir;;;Or;;;Ir;;;Or;;;Or;;;Ir;;;Ir;;;Or];;;;
                                [Ir;;;Or;;;Ir;;;Or;;;Or;;;Ir;;;Ir;;;Or];;;;
                                [Ir;;;Or;;;Ir;;;Or;;;Or;;;Ir;;;Ir;;;Or];;;;
                                [Ir;;;Or;;;Ir;;;Or;;;Or;;;Ir;;;Ir;;;Or];;;;
                                [Ir;;;Or;;;Ir;;;Or;;;Or;;;Ir;;;Ir;;;Or]]
        f1s_true[2,:,:,:,:] = [[Ir;;;Or;;;Or;;;Ir;;;Or;;;Ir;;;Or;;;Ir];;;;
                                [Ir;;;Or;;;Or;;;Ir;;;Or;;;Ir;;;Or;;;Ir];;;;
                                [Ir;;;Or;;;Or;;;Ir;;;Or;;;Ir;;;Or;;;Ir];;;;
                                [Ir;;;Or;;;Or;;;Ir;;;Or;;;Ir;;;Or;;;Ir];;;;
                                [Ir;;;Or;;;Or;;;Ir;;;Or;;;Ir;;;Or;;;Ir];;;;
                                [Ir;;;Or;;;Or;;;Ir;;;Or;;;Ir;;;Or;;;Ir];;;;
                                [Ir;;;Or;;;Or;;;Ir;;;Or;;;Ir;;;Or;;;Ir];;;;
                                [Ir;;;Or;;;Or;;;Ir;;;Or;;;Ir;;;Or;;;Ir]]
        f1s_true[3,:,:,:,:] = [[Ir;;;Or;;;Or;;;Or;;;Ir;;;Or;;;Ir;;;Ir];;;;
                                [Ir;;;Or;;;Or;;;Or;;;Ir;;;Or;;;Ir;;;Ir];;;;
                                [Ir;;;Or;;;Or;;;Or;;;Ir;;;Or;;;Ir;;;Ir];;;;
                                [Ir;;;Or;;;Or;;;Or;;;Ir;;;Or;;;Ir;;;Ir];;;;
                                [Ir;;;Or;;;Or;;;Or;;;Ir;;;Or;;;Ir;;;Ir];;;;
                                [Ir;;;Or;;;Or;;;Or;;;Ir;;;Or;;;Ir;;;Ir];;;;
                                [Ir;;;Or;;;Or;;;Or;;;Ir;;;Or;;;Ir;;;Ir];;;;
                                [Ir;;;Or;;;Or;;;Or;;;Ir;;;Or;;;Ir;;;Ir]]

        @assert size(b1vxs_true)[end-1:end] == (len_advecs,len_advecs)
        @assert size(b1vys_true)[end-1:end] == (len_advecs,len_advecs)
        @assert size(b1vzs_true)[end-1:end] == (len_advecs,len_advecs)
        @assert size(f0s_true)[end-1:end] == (len_advecs,len_advecs)
        @assert size(e1s_true)[end-1:end] == (len_advecs,len_advecs)
        @assert size(f1s_true)[end-1:end] == (len_advecs,len_advecs)
        @testset verbose = true "" for m = eachindex(advections) 
            @testset verbose = true "(advection_x,advection_v) = ($(advections[m]),$(advections[n]))" for n = eachindex(advections)
                #println("($m,$n)")
                SplinesDLRintegs_v = mySplines.compute_dynlowrank_integrals(BSplines_v;advection=advections[m])
                (CoefsXupdate,CoefsVupdate) = TwoParticle.compute_coefficients_XVupdate(fInit_svd,FourierCoefsGradient_x,FourierCoefsPoisson_x,GalerkinMatrices_v,BoundaryTensorsPhi,
                                                                                        BoundaryTensorsPsi,GalerkinTensors_v,SplinesDLRintegs_v,ConjGradParams_XVupdate;advection_v=advections[n])
            
                b1vx = SplinesDLRintegs_v.b1comp1
                error_b1vx = norm(b1vxs_true[:,:,m,n].-b1vx)/sqrt(Nvx*Nvx)
                norm_b1vx_true = norm(b1vxs_true[:,:,m,n])/sqrt(Nvx*Nvx)
                if norm_b1vx_true > 0.0
                    error_b1vx = error_b1vx/norm_b1vx_true
                end
                @test error_b1vx <= tolerance
                #println("error_b1vx = ",error_b1vx)
            
                b1vy = SplinesDLRintegs_v.b1comp2
                error_b1vy = norm(b1vys_true[:,:,m,n].-b1vy)/sqrt(Nvy*Nvy)
                norm_b1vy_true = norm(b1vys_true[:,:,m,n])/sqrt(Nvy*Nvy)
                if norm_b1vy_true > 0.0
                    error_b1vy = error_b1vy/norm_b1vy_true
                end
                @test error_b1vy <= tolerance
                #println("error_b1vy = ",error_b1vy)
            
                b1vz = SplinesDLRintegs_v.b1comp3
                error_b1vz = norm(b1vzs_true[:,:,m,n].-b1vz)/sqrt(Nvz*Nvz)
                norm_b1vz_true = norm(b1vzs_true[:,:,m,n])/sqrt(Nvz*Nvz)
                if norm_b1vz_true > 0.0
                    error_b1vz = error_b1vz/norm_b1vz_true
                end
                @test error_b1vz <= tolerance
                #println("error_b1vz = ",error_b1vz)
            
                f0 = CoefsXupdate.f0
                error_f0 = norm(f0s_true[:,:,:,:,n,m].-f0)*sqrt(dx*dy*dz/3)
                norm_f0_true = norm(f0s_true[:,:,:,:,n,m])*sqrt(dx*dy*dz/3)
                if norm_f0_true > 0.0
                    error_f0 = error_f0/norm_f0_true
                end
                @test error_f0 <= tolerance
                #println("error_f0 = ",error_f0)
            
                e1 = CoefsXupdate.e1Mu
                error_e1 = norm(e1s_true[:,:,:,m,n].-e1)/sqrt(3*r*r)
                norm_e1_true = norm(e1s_true[:,:,:,m,n])/sqrt(3*r*r)
                if norm_e1_true > 0.0
                    error_e1 = error_e1/norm_e1_true
                end
                @test error_e1 <= tolerance
                #println("error_e1 = ",error_e1)
            
                f1 = CoefsVupdate.f1Mu
                error_f1 = norm(f1s_true[:,:,:,n,m].-f1)/sqrt(3*r*r)
                norm_f1_true = norm(f1s_true[:,:,:,n,m])/sqrt(3*r*r)
                if norm_f1_true > 0.0
                    error_f1 = error_f1/norm_f1_true
                end
                @test error_f1 <= tolerance
                #println("error_f1 = ",error_f1)
            end
        end
    end

    @testset verbose = false "S-step: advection coefficients in x and v" begin

        cg_tol = 1e-8
        cg_maxiters = 200
        apply_sylvester_nobconds = mySplines.apply_poisson1_tenop_nobconds

        m = 1.0; kap = -1; a = 0.5; b = a; c = a; alpha = 0.01; beta = alpha; gamma = alpha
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
        ConjGradParams_Supdate = mySplines.initialize_cg_parameters((Nvx-2,Nvy-2,Nvz-2),r,apply_sylvester_nobconds,apply_sylvester_nobconds,cg_tol,cg_maxiters)
        (X,Vcoefs,phicoefs,psicoefs,S) = Initialize.compute_fInit_svd(xdomain,vdomain,r,funcx,funcv,bsplines3,quadpoints3,quadweights3,GalerkinMatrices_v)
        fInit_svd = Structs.fSVD3D(S,X,Vcoefs,phicoefs,psicoefs,r,Nx,Ny,Nz,NxDom,Nvx,Nvy,Nvz,NvDom,kap,m)

        advections = [("ones","ones","ones"),("zeros","zeros","zeros"),
                        ("ones","zeros","zeros"),("zeros","ones","zeros"),("zeros","zeros","ones"),
                        ("ones","ones","zeros"),("ones","zeros","ones"),("zeros","ones","ones")]
        len_advecs = length(advections)

        Ir = eye(r)
        Or = zeros((r,r))
        # Append true values of components of e1 and f1, which each have two axes, for each advection case along the third axis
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
        f1s_true = zeros((3,r,r,len_advecs,len_advecs))
        f1s_true[1,:,:,:,:] = [[Ir;;;Or;;;Ir;;;Or;;;Or;;;Ir;;;Ir;;;Or];;;;
                                [Ir;;;Or;;;Ir;;;Or;;;Or;;;Ir;;;Ir;;;Or];;;;
                                [Ir;;;Or;;;Ir;;;Or;;;Or;;;Ir;;;Ir;;;Or];;;;
                                [Ir;;;Or;;;Ir;;;Or;;;Or;;;Ir;;;Ir;;;Or];;;;
                                [Ir;;;Or;;;Ir;;;Or;;;Or;;;Ir;;;Ir;;;Or];;;;
                                [Ir;;;Or;;;Ir;;;Or;;;Or;;;Ir;;;Ir;;;Or];;;;
                                [Ir;;;Or;;;Ir;;;Or;;;Or;;;Ir;;;Ir;;;Or];;;;
                                [Ir;;;Or;;;Ir;;;Or;;;Or;;;Ir;;;Ir;;;Or]]
        f1s_true[2,:,:,:,:] = [[Ir;;;Or;;;Or;;;Ir;;;Or;;;Ir;;;Or;;;Ir];;;;
                                [Ir;;;Or;;;Or;;;Ir;;;Or;;;Ir;;;Or;;;Ir];;;;
                                [Ir;;;Or;;;Or;;;Ir;;;Or;;;Ir;;;Or;;;Ir];;;;
                                [Ir;;;Or;;;Or;;;Ir;;;Or;;;Ir;;;Or;;;Ir];;;;
                                [Ir;;;Or;;;Or;;;Ir;;;Or;;;Ir;;;Or;;;Ir];;;;
                                [Ir;;;Or;;;Or;;;Ir;;;Or;;;Ir;;;Or;;;Ir];;;;
                                [Ir;;;Or;;;Or;;;Ir;;;Or;;;Ir;;;Or;;;Ir];;;;
                                [Ir;;;Or;;;Or;;;Ir;;;Or;;;Ir;;;Or;;;Ir]]
        f1s_true[3,:,:,:,:] = [[Ir;;;Or;;;Or;;;Or;;;Ir;;;Or;;;Ir;;;Ir];;;;
                                [Ir;;;Or;;;Or;;;Or;;;Ir;;;Or;;;Ir;;;Ir];;;;
                                [Ir;;;Or;;;Or;;;Or;;;Ir;;;Or;;;Ir;;;Ir];;;;
                                [Ir;;;Or;;;Or;;;Or;;;Ir;;;Or;;;Ir;;;Ir];;;;
                                [Ir;;;Or;;;Or;;;Or;;;Ir;;;Or;;;Ir;;;Ir];;;;
                                [Ir;;;Or;;;Or;;;Or;;;Ir;;;Or;;;Ir;;;Ir];;;;
                                [Ir;;;Or;;;Or;;;Or;;;Ir;;;Or;;;Ir;;;Ir];;;;
                                [Ir;;;Or;;;Or;;;Or;;;Ir;;;Or;;;Ir;;;Ir]]

        @assert size(e1s_true)[end-1:end] == (len_advecs,len_advecs)
        @assert size(f1s_true)[end-1:end] == (len_advecs,len_advecs)
        @testset verbose = true "" for m = eachindex(advections) 
            @testset verbose = true "(advection_x,advection_v) = ($(advections[m]),$(advections[n]))" for n = eachindex(advections)
                #println("($m,$n)")
                SplinesDLRintegs_v = mySplines.compute_dynlowrank_integrals(BSplines_v;advection=advections[m])
                CoefsSupdate = TwoParticle.compute_coefficients_Supdate(fInit_svd,FourierCoefsGradient_x,FourierCoefsPoisson_x,GalerkinMatrices_v,BoundaryTensorsPhi,
                                                                        BoundaryTensorsPsi,GalerkinTensors_v,SplinesDLRintegs_v,ConjGradParams_Supdate;advection_v=advections[n])
            
                e1 = CoefsSupdate.e1Mu
                error_e1 = norm(e1s_true[:,:,:,m,n].-e1)/sqrt(3*r*r)
                norm_e1_true = norm(e1s_true[:,:,:,m,n])/sqrt(3*r*r)
                if norm_e1_true > 0.0
                    error_e1 = error_e1/norm_e1_true
                end
                @test error_e1 <= tolerance
                #println("error_e1 = ",error_e1)
            
                f1 = CoefsSupdate.f1Mu
                error_f1 = norm(f1s_true[:,:,:,n,m].-f1)/sqrt(3*r*r)
                norm_f1_true = norm(f1s_true[:,:,:,n,m])/sqrt(3*r*r)
                if norm_f1_true > 0.0
                    error_f1 = error_f1/norm_f1_true
                end
                @test error_f1 <= tolerance
                #println("error_f1 = ",error_f1)
            end
        end
    end

    @testset verbose = false "Timestep in updating X(x,t), V(v,t), and S(t) individually" begin

        test_tolerance = 1e-5
        cg_tol = 1e-8
        cg_maxiters = 200
        apply_sylvester_nobconds = mySplines.apply_poisson1_tenop_nobconds
        timeInteg = Integrators.rungekutta

        m = 1.0; kap = -1; a = 0.5; b = a; c = a; alpha = 0.01; beta = alpha; gamma = alpha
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
        ConjGradParams_XVupdate = mySplines.initialize_cg_parameters((Nvx-2,Nvy-2,Nvz-2),r,apply_sylvester_nobconds,apply_sylvester_nobconds,cg_tol,cg_maxiters)
        ConjGradParams_Supdate = mySplines.initialize_cg_parameters((Nvx-2,Nvy-2,Nvz-2),r,apply_sylvester_nobconds,apply_sylvester_nobconds,cg_tol,cg_maxiters)
        (X,Vcoefs,phicoefs,psicoefs,S) = Initialize.compute_fInit_svd(xdomain,vdomain,r,funcx,funcv,bsplines3,quadpoints3,quadweights3,GalerkinMatrices_v)
        fInit_svd = Structs.fSVD3D(S,X,Vcoefs,phicoefs,psicoefs,r,Nx,Ny,Nz,NxDom,Nvx,Nvy,Nvz,NvDom,kap,m)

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
            Knew = timeInteg(K_in->TwoParticle.Kstep(K_in,FourierCoefsGradient_x,CoefsXupdate,kap,m,0.0),K,dts[n])
            K = reshape(K,(Nx*Ny*Nz,r))
            Knew = reshape(Knew,(Nx*Ny*Nz,r))
            QR_Knew = LinearAlgebra.qr(Knew)
            Xnew = Matrix(QR_Knew.Q)
            M1 = Xnew'*reshape(X,(Nx*Ny*Nz,r))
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

            TensorOperations.@tensor Lcoefs[n1,n2,n3,i1] := Vcoefs[n1,n2,n3,i2] * S[i1,i2]
            Lcoefsnew = timeInteg(Lcoefs_in->TwoParticle.Lstep(Lcoefs_in,GalerkinMatrices_v,SplinesDLRintegs_v,CoefsVupdate,kap,m,0.0),Lcoefs,dts[n])
            (Vcoefsnew,_) = mySplines.qr(Lcoefsnew,GalerkinMatrices_v)
            M2Mu = InnerProducts.compute_c0_tenop(Vcoefsnew,Vcoefs,GalerkinMatrices_v)
            VTVnew = InnerProducts.compute_c0_tenop(Vcoefsnew,Vcoefsnew,GalerkinMatrices_v)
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

            Snew = timeInteg(S_in->TwoParticle.Sstep_BUG(S_in,CoefsSupdate,kap,m,0.0),S,dts[n])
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

        cg_tol = 1e-8
        cg_maxiters = 200
        apply_sylvester_nobconds = mySplines.apply_poisson1_tenop_nobconds
        timeInteg = Integrators.rungekutta

        m = 1.0; kap = -1; a = 0.5; b = a; c = a; alpha = 0.01; beta = alpha; gamma = alpha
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
        ConjGradParams_XVupdate = mySplines.initialize_cg_parameters((Nvx-2,Nvy-2,Nvz-2),r,apply_sylvester_nobconds,apply_sylvester_nobconds,cg_tol,cg_maxiters)
        ConjGradParams_Supdate = mySplines.initialize_cg_parameters((Nvx-2,Nvy-2,Nvz-2),r,apply_sylvester_nobconds,apply_sylvester_nobconds,cg_tol,cg_maxiters)
        (X,Vcoefs,phicoefs,psicoefs,S) = Initialize.compute_fInit_svd(xdomain,vdomain,r,funcx,funcv,bsplines3,quadpoints3,quadweights3,GalerkinMatrices_v)
        fInit_svd = Structs.fSVD3D(S,X,Vcoefs,phicoefs,psicoefs,r,Nx,Ny,Nz,NxDom,Nvx,Nvy,Nvz,NvDom,kap,m)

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
        function testfuncx(x::Vector{N},y::Vector{N},z::Vector{N},a::Real) where N <: Real
            x = reshape(x,(length(x),1,1)); y = reshape(y,(1,length(y),1)); z = reshape(z,(1,1,length(z)))
            fx = cos.(a*x).^2 .* cos.(a*y).^2 .* cos.(a*z).^2
            return fx
        end

        function testfuncv(vx::Vector{N},vy::Vector{N},vz::Vector{N},gamm::Real) where N <: Real
            vx = reshape(vx,(length(vx),1,1)); vy = reshape(vy,(1,length(vy),1)); vz = reshape(vz,(1,1,length(vz)))
            fv = 0.5*gamm*(vx.^2 .+ vy.^2 .+ vz.^2)
            return fv
        end

        m = 1.0; kap = -1; a = 0.5; alpha = 0.01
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
        rMu = 2
        @assert rMu == 2 "test assumes rMu == 2, actual value: $(rMu)"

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
        Mvx = GalerkinMatrices_v.Mcomp1_00
        Mvy = GalerkinMatrices_v.Mcomp2_00
        Mvz = GalerkinMatrices_v.Mcomp3_00

        # True values of integrals for (rMu = 2) computed using Mathematica
        Xfxfxproj_true =  [[[248.1060247404231,248.0874209744149];;
                            [251.7709666440345,248.0502134423985]];;;
                           [[251.7709666440345,248.0502134423985];;
                            [255.5661349097033,248.1060247404231]]]
        # True values of the projected collision term for f = fv_{i}, phi = psi = fv_{j}, with the gaussians
        # fv_{i}(v) = (i/(2*pi))^(3/2)*exp(-i*|v|^2/2), and the test function w_{k}(v) = k*|v|^2/2:
        #   int( -fv_{i}*grad(w_{k}).grad(fv_{j}) + grad(w_{k}).(Hess(fv_{j})*grad(fv_{i})) ) dv
        #     = k*int( fv_{i}*fv_{j}*( j*(1+i)*|v|^2 - i*j^2*|v|^4 ) ) dv
        collVfvfvfvproj_true = zeros((rMu,rMu,rMu))
        for j = 1:rMu, i = 1:rMu, k = 1:rMu
            s = i+j
            collVfvfvfvproj_true[k,i,j] = k*(i*j/(2*pi*s))^1.5*( 3*j*(1+i)/s - 15*i*j^2/s^2 )
        end
        fxs = cat([Initialize.compute_fx(x,y,z,alpha,alpha,alpha,i*a,i*a,i*a) for i = 1:rMu]...;dims=4)
        TensorOperations.@tensor g6_true[ip1,k] := Xfxfxproj_true[ip1,i,j] * collVfvfvfvproj_true[k,i,j]
        g4_true = zeros((Nx,Ny,Nz,rMu))
        for j = 1:rMu, i = 1:rMu, k = 1:rMu
            g4_true[:,:,:,k] .+= fxs[:,:,:,i].*fxs[:,:,:,j]*collVfvfvfvproj_true[k,i,j]
        end
        testVeval_true = zeros((Nvx_eval,Nvy_eval,Nvz_eval,rMu))
        testX = zeros((Nx,Ny,Nz,rMu))
        testVrhs = zeros((Nvx,Nvy,Nvz,rMu))
        for j = 1:rMu
            testVeval_true[:,:,:,j] = testfuncv(vx_eval,vy_eval,vz_eval,j)
            testX[:,:,:,j] = testfuncx(x,y,z,j*a)
            testVrhs[:,:,:,j] = mySplines.integrate_bsplines_gaussquad((vx,vy,vz)->testfuncv(vx,vy,vz,j),bsplines3,quadpoints3,quadweights3)
        end
        testVcoefs = mySplines.sptdm(testVrhs,Mvx,Mvy,Mvz)
        testVeval = mySplines.spttm(testVcoefs,Bvx,Bvy,Bvz)

        errors_testVeval = zeros((rMu,))
        for i = 1:rMu
                errors_testVeval[i] = sqrt(trapz((vx_eval,vy_eval,vz_eval),(testVeval_true[:,:,:,i].-testVeval[:,:,:,i]).^2))
                norm_testVeval_true = sqrt(trapz((vx_eval,vy_eval,vz_eval),testVeval_true[:,:,:,i].^2))
                if norm_testVeval_true > 0.0
                    errors_testVeval[i] = errors_testVeval[i]/norm_testVeval_true
                else
                    errors_testVeval[i] = errors_testVeval[i]/sqrt(Nvx_eval*Nvy_eval*Nvz_eval)
                end
        end
        error_testVeval = sum(errors_testVeval)/sqrt(rMu)
        @test error_testVeval <= tolerance
        #println("error_testVeval = ",error_testVeval)

        alphaMu = alpha; aMu = a
        XMu = zeros((Nx,Ny,Nz,rMu))
        VMucoefs = zeros((Nvx,Nvy,Nvz,rMu))
        SMu = eye(rMu)
        for i = 1:rMu
            XMu[:,:,:,i] = Initialize.compute_fx(x,y,z,alphaMu,alphaMu,alphaMu,i*aMu,i*aMu,i*aMu)
            VMucoefs[:,:,:,i] = mySplines.sptdm(reshape(mySplines.integrate_bsplines_gaussquad((vx,vy,vz)->Initialize.compute_fv1(vx,vy,vz,i),bsplines3,quadpoints3,quadweights3),(Nvx,Nvy,Nvz,1)),Mvx,Mvy,Mvz)
        end

        e9test = InnerProducts.compute_d4_tenop(testX,XMu,XMu)*dx*dy*dz
        error_e9 = norm(e9test.-Xfxfxproj_true)/sqrt(rMu*rMu*rMu)
        @test error_e9 <= tolerance
        #println("error_e9 = ",error_e9)

        e10 = InnerProducts.compute_colltermMuChi_v_tenop(VMucoefs,VMucoefs,VMucoefs,GalerkinTensors_v)
        e11test = InnerProducts.compute_colltermMuChi_vproj_tenop(testVcoefs,e10)
        error_e10e11 = norm(e11test.-collVfvfvfvproj_true)/sqrt(rMu*rMu*rMu)
        @test error_e10e11 <= tolerance
        #println("error_e10e11 = ",error_e10e11)

        g4 = Coefficients.compute_g4_tenop(XMu,XMu,e11test,SMu,SMu)
        error_g4 = norm(g4.-g4_true)*sqrt(dx*dy*dz/rMu)
        @test error_g4 <= tolerance
        #println("error_g4 = ",error_g4)

        g5 = Coefficients.compute_g5_tenop(e10,e9test,SMu,SMu)
        TensorOperations.@tensor g6_fromg5[ip1,ip2] := testVcoefs[k1,k2,k3,ip2] * g5[k1,k2,k3,ip1]
        g6 = Coefficients.compute_g6_tenop(SMu,SMu,e9test,e11test)

        error_g5 = norm(g6_fromg5.-g6)/sqrt(rMu*rMu)
        @test error_g5 <= tolerance
        #println("error_g5 = ",error_g5)

        error_g6fromg5 = norm(g6_fromg5.-g6_true)/sqrt(rMu*rMu)
        @test error_g6fromg5 <= tolerance
        #println("error_g6fromg5 = ",error_g6fromg5)

        error_g6 = norm(g6.-g6_true)/sqrt(rMu*rMu)
        @test error_g6 <= tolerance
        #println("error_g6 = ",error_g6)
    end
end