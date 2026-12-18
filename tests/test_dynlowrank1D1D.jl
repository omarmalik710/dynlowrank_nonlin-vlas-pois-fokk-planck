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

# Tests of the low-rank representation and the BUG integrator for one dimension in x and v: initial value, orthonormality of X and V,
# electric field E, coefficients of the K-, L- and S-steps for constant advection, and single time steps
runtests_dynlowrank1D1D(;tolerance=1e-4::Float64) = @testset verbose = true "[1D1D] TESTS FOR DYNLOWRANK WITH FOURIER AND B-SPLINES BASES" begin

    @testset "Initial value" begin

        m = 1.0; kappa = -1; a = 0.5; alpha = 0.01
        x_min = 0.0; x_max = 2*pi/a
        v_min = -6.0; v_max = 6.0
        v_min = v_min/sqrt(m); v_max = v_max/sqrt(m)

        Nx = 256
        Nv_knots = 256
        Nv_eval = 2*Nv_knots
        splineorder_v = 4
        r = 10

        # Initial value f(x,v) = funcx(x)*funcv(v)
        funcx(x_in::Float64) = Initialize.compute_fx(x_in,alpha,a)
        funcv(v_in::Float64) = Initialize.compute_fv1(v_in,m)

        xdomain = Initialize.init_domain_period(x_min,x_max,Nx)
        (FourierCoefsGradient_x,FourierCoefsHessian_x,FourierCoefsPoisson_x) = Fourier.init_fouriercoefs(xdomain)
        x = xdomain.x
        Nx = xdomain.N
        dx = xdomain.dx
        Lx = xdomain.L

        boundconds = Nothing()
        BSplines_v = Initialize.init_bsplines(v_min,v_max,Nv_knots,splineorder_v,boundconds)
        vdomain = Initialize.init_domain_nonperiod(v_min,v_max,BSplines_v)
        v = vdomain.v
        Nv = vdomain.N
        dv = vdomain.dv
        Lv = vdomain.L
        dveval = Lv/(Nv_eval-1)
        veval = collect(v_min:dveval:v_max)

        EvaluationMatrices_v = mySplines.compute_evaluation_matrices(veval,BSplines_v)
        GalerkinMatrices_v = mySplines.compute_galerkin_matrices(BSplines_v)
        SplinesDLRintegs_v = mySplines.compute_dynlowrank_integrals(BSplines_v)
        Bv = EvaluationMatrices_v.B

        fInit_true = Initialize.compute_fInit(x,veval,funcx,funcv)
        fxInit_true = trapz(veval,fInit_true)
        fvInit_true = dropdims(sum(fInit_true;dims=1)*dx)/Lx

        (X,Vcoefs,S) = Initialize.compute_fInit_svd(x,v,r,funcx,funcv,BSplines_v,GalerkinMatrices_v)
        fInit_svd = Structs.fSVD1D(S,X,Vcoefs,r,Nx,Nv,kappa,m)
        V = Bv*Vcoefs
        fInit = X*S*V'
        fxInit1 = Coefficients.compute_rho(fInit_svd,SplinesDLRintegs_v)
        fxInit2 = X*S*trapz(veval,V')
        fvInit = dropdims((sum(X,dims=1)*dx/Lx)*S*V')

        error_fxInit1 = norm(fxInit_true.-fxInit1)*sqrt(dx)/(norm(fxInit_true)*sqrt(dx))
        error_fxInit2 = norm(fxInit_true.-fxInit2)*sqrt(dx)/(norm(fxInit_true)*sqrt(dx))
        error_fvInit = sqrt(trapz(veval,(fvInit_true.-fvInit).^2)/sqrt(trapz(veval,fvInit_true.^2)))
        error_fInit = sqrt(trapz(veval,(sum((fInit_true.-fInit).^2;dims=1)*dx))[1])
        @test error_fxInit1 <= tolerance
        @test error_fxInit2 <= tolerance
        @test error_fvInit <= tolerance
        @test error_fInit <= tolerance
        #println("error_fxInit1 = ",error_fxInit1)
        #println("error_fxInit2 = ",error_fxInit2)
        #println("error_fvInit = ",error_fvInit)
        #println("error_fInit = ",error_fInit)
    end

    @testset "Orthonormality" begin

        m = 1.0; kappa = -1; a = 0.5; alpha = 0.01
        x_min = 0.0; x_max = 2*pi/a
        v_min = -6.0; v_max = 6.0
        v_min = v_min/sqrt(m); v_max = v_max/sqrt(m)
                
        Nx = 256
        Nv_knots = 256
        Nv_eval = 2*Nv_knots
        splineorder_v = 4
        r = 10

        # Initial value f(x,v) = funcx(x)*funcv(v)
        funcx(x_in::Float64) = Initialize.compute_fx(x_in,alpha,a)
        funcv(v_in::Float64) = Initialize.compute_fv1(v_in,m)
                
        xdomain = Initialize.init_domain_period(x_min,x_max,Nx)
        (FourierCoefsGradient_x,FourierCoefsHessian_x,FourierCoefsPoisson_x) = Fourier.init_fouriercoefs(xdomain)
        x = xdomain.x
        Nx = xdomain.N
        dx = xdomain.dx
        Lx = xdomain.L
                
        boundconds = Nothing()
        BSplines_v = Initialize.init_bsplines(v_min,v_max,Nv_knots,splineorder_v,boundconds)
        vdomain = Initialize.init_domain_nonperiod(v_min,v_max,BSplines_v)
        v = vdomain.v
        Nv = vdomain.N
        dv = vdomain.dv
        Lv = vdomain.L
        dveval = Lv/(Nv_eval-1)
        veval = collect(v_min:dveval:v_max)
                
        EvaluationMatrices_v = mySplines.compute_evaluation_matrices(veval,BSplines_v)
        GalerkinMatrices_v = mySplines.compute_galerkin_matrices(BSplines_v)
        SplinesDLRintegs_v = mySplines.compute_dynlowrank_integrals(BSplines_v)
        Bv = EvaluationMatrices_v.B
                
        (X,Vcoefs,S) = Initialize.compute_fInit_svd(x,v,r,funcx,funcv,BSplines_v,GalerkinMatrices_v)
        fInit_svd = Structs.fSVD1D(S,X,Vcoefs,r,Nx,Nv,kappa,m)
        S = fInit_svd.S
        X = fInit_svd.X
        Vcoefs = fInit_svd.Vcoefs
        V = Bv*Vcoefs
                
        Ir = eye(r)

        XTX = X'*X
        error_XTX = norm(Ir.-XTX)/norm(Ir)
        @test error_XTX <= tolerance
        #println("error_XTX = ",error_XTX)

        VTV1 = InnerProducts.compute_e0(Vcoefs,Vcoefs,GalerkinMatrices_v)
        error_VTV1 = norm(Ir.-VTV1)/norm(Ir)
        @test error_VTV1 <= tolerance
        #println("error_VTV1 = ",error_VTV1)

        ## more B-splines => lower orthonormality error, need much more evaluation points!
        #VTV2 = zeros((r,r))
        #for i = 1:r
        #    for j = 1:r
        #        VTV2[i,j] = trapz(veval,V[:,i].*V[:,j])
        #    end
        #end
        #error_VTV2 = norm(Ir.-VTV2)/norm(Ir)
        #@test error_VTV2 <= tolerance
        ##println("error_VTV2 = ",error_VTV2)
    end

    @testset "Poisson and advection in x" begin

        # Exact electric field E for the density 1 + alpha*cos(a*x)
        function compute_Etrue(x::Vector{Float64},alpha::Float64,a::Float64,)
            E = -(alpha/a)*sin.(a*x)
            return E
        end
        
        m = 1.0; kappa = -1; alpha = 0.01
        a = 0.5
        x_min = 0.0; x_max = 2*pi/a
        v_min = -6.0; v_max = 6.0
        v_min = v_min/sqrt(m); v_max = v_max/sqrt(m)
        
        Nx = 256
        Nv_knots = 256
        splineorder_v = 4
        r = 10

        # Initial value f(x,v) = funcx(x)*funcv(v)
        funcx(x_in::Float64) = Initialize.compute_fx(x_in,alpha,a)
        funcv(v_in::Float64) = Initialize.compute_fv1(v_in,m)
        
        xdomain = Initialize.init_domain_period(x_min,x_max,Nx)
        (FourierCoefsGradient_x,FourierCoefsHessian_x,FourierCoefsPoisson_x) = Fourier.init_fouriercoefs(xdomain)
        x = xdomain.x
        Nx = xdomain.N
        dx = xdomain.dx
        Lx = xdomain.L
        E_true = compute_Etrue(x,alpha,a)
        
        # Initialize v B-splines and domain
        boundconds = Nothing()
        BSplines_v = Initialize.init_bsplines(v_min,v_max,Nv_knots,splineorder_v,boundconds)
        vdomain = Initialize.init_domain_nonperiod(v_min,v_max,BSplines_v)
        v = vdomain.v
        Nv = vdomain.N
        
        GalerkinMatrices_v = mySplines.compute_galerkin_matrices(BSplines_v)
        SplinesDLRintegs_v = mySplines.compute_dynlowrank_integrals(BSplines_v;advection="off")
        (X,Vcoefs,S) = Initialize.compute_fInit_svd(x,v,r,funcx,funcv,BSplines_v,GalerkinMatrices_v)
        f = Structs.fSVD1D(S,X,Vcoefs,r,Nx,Nv,kappa,m)

        advections = ["off","ones","zeros"]
        Es_true = [E_true;;;ones(Nx,1);;;zeros(Nx,1)]
        @testset "advection = $(advections[n])" for n = eachindex(advections)
            E = Coefficients.compute_E(f,SplinesDLRintegs_v,FourierCoefsPoisson_x;advection=advections[n])
            error_E = norm(Es_true[:,:,n].-E)*sqrt(dx)
            norm_E_true = norm(Es_true[:,:,n])*sqrt(dx)
            if norm_E_true > 0.0
                error_E = error_E/norm_E_true
            end
            @test error_E <= tolerance
            #println("error_E = ",error_E)
        end
    end

    @testset verbose = false "K- and L-steps: advection coefficients in x and v" begin

        # Exact electric field E for the density 1 + alpha*cos(a*x)
        function compute_Etrue(x::Vector{Float64},alpha::Float64,a::Float64,)
            E = -(alpha/a)*sin.(a*x)
            return E
        end
        
        m = 1.0; kappa = -1; alpha = 0.01
        a = 0.5
        x_min = 0.0; x_max = 2*pi/a
        v_min = -6.0; v_max = 6.0
        v_min = v_min/sqrt(m); v_max = v_max/sqrt(m)

        Nx = 256
        Nv_knots = 256
        splineorder_v = 4
        r = 10

        # Initial value f(x,v) = funcx(x)*funcv(v)
        funcx(x_in::Float64) = Initialize.compute_fx(x_in,alpha,a)
        funcv(v_in::Float64) = Initialize.compute_fv1(v_in,m)

        xdomain = Initialize.init_domain_period(x_min,x_max,Nx)
        (FourierCoefsGradient_x,FourierCoefsHessian_x,FourierCoefsPoisson_x) = Fourier.init_fouriercoefs(xdomain)
        x = xdomain.x
        Nx = xdomain.N
        dx = xdomain.dx
        Lx = xdomain.L
        E_true = compute_Etrue(x,alpha,a)

        # Initialize v B-splines and domain
        boundconds = Nothing()
        BSplines_v = Initialize.init_bsplines(v_min,v_max,Nv_knots,splineorder_v,boundconds)
        vdomain = Initialize.init_domain_nonperiod(v_min,v_max,BSplines_v)
        v = vdomain.v
        Nv = vdomain.N

        GalerkinMatrices_v = mySplines.compute_galerkin_matrices(BSplines_v)
        (X,Vcoefs,S) = Initialize.compute_fInit_svd(x,v,r,funcx,funcv,BSplines_v,GalerkinMatrices_v)
        f = Structs.fSVD1D(S,X,Vcoefs,r,Nx,Nv,kappa,m)

        M = GalerkinMatrices_v.M
        ONv = zeros((Nv,Nv))
        Mbars_true = [[M;;;ONv];;;;[M;;;ONv]]

        onesNx = ones((Nx,1))
        zerosNx = zeros((Nx,1))
        Es_true = [[onesNx;;;zerosNx];;;;[onesNx;;;zerosNx]]

        Ir = eye(r)
        Or = zeros((r,r))
        e1s_true = [[Ir;;;Or];;;;[Ir;;;Or]]
        e4s_true = [[Ir;;;Or];;;;[Ir;;;Or]]

        advections = ["ones","zeros"]
        len_advecs = length(advections)
        @assert size(Mbars_true)[end-1:end] == (len_advecs,len_advecs)
        @assert size(Es_true)[end-1:end] == (len_advecs,len_advecs)
        @assert size(e1s_true)[end-1:end] == (len_advecs,len_advecs)
        @assert size(e4s_true)[end-1:end] == (len_advecs,len_advecs)
        @testset verbose = true "" for m = eachindex(advections) 
            @testset verbose = true "(advection_x,advection_v) = ($(advections[m]),$(advections[n]))" for n = eachindex(advections)
                #println("($m,$n)")
                SplinesDLRintegs_v = mySplines.compute_dynlowrank_integrals(BSplines_v;advection=advections[m])
                (CoefsXupdate,CoefsVupdate) = TwoParticle.compute_coefficients_XVupdate(f,FourierCoefsGradient_x,FourierCoefsPoisson_x,SplinesDLRintegs_v;advection_v=advections[n])
            
                Mbar = SplinesDLRintegs_v.Mbar
                error_Mbar = norm(Mbars_true[:,:,m,n].-Mbar)
                norm_Mbar_true = norm(Mbars_true[:,:,m,n])
                if norm_Mbar_true > 0.0
                    error_Mbar = error_Mbar/norm_Mbar_true
                end
                @test error_Mbar <= tolerance
                #println("error_Mbar = ",error_Mbar)
            
                E = CoefsXupdate.E
                error_E = norm(Es_true[:,:,n,m].-E)*sqrt(dx)
                norm_E_true = norm(Es_true[:,:,n,m])*sqrt(dx)
                if norm_E_true > 0.0
                    error_E = error_E/norm_E_true
                end
                @test error_E <= tolerance
                #println("error_E = ",error_E)
            
                e1 = CoefsXupdate.e1
                error_e1 = norm(e1s_true[:,:,m,n].-e1)
                norm_e1_true = norm(e1s_true[:,:,m,n])
                if norm_e1_true > 0.0
                    error_e1 = error_e1/norm_e1_true
                end
                @test error_e1 <= tolerance
                #println("error_e1 = ",error_e1)
            
                e4 = CoefsVupdate.e4
                error_e4 = norm(e4s_true[:,:,n,m].-e4)
                norm_e4_true = norm(e4s_true[:,:,n,m])
                if norm_e4_true > 0.0
                    error_e4 = error_e4/norm_e4_true
                end
                @test error_e4 <= tolerance
                #println("error_e4 = ",error_e4)
            end
        end
    end

    @testset verbose = false "S-step: advection coefficients in x and v" begin

        m = 1.0; kappa = -1; alpha = 0.01
        a = 0.5
        x_min = 0.0; x_max = 2*pi/a
        v_min = -6.0; v_max = 6.0
        v_min = v_min/sqrt(m); v_max = v_max/sqrt(m)

        Nx = 256
        Nv_knots = 256
        splineorder_v = 4
        r = 10

        xdomain = Initialize.init_domain_period(x_min,x_max,Nx)
        (FourierCoefsGradient_x,FourierCoefsHessian_x,FourierCoefsPoisson_x) = Fourier.init_fouriercoefs(xdomain)
        x = xdomain.x
        Nx = xdomain.N
        dx = xdomain.dx
        Lx = xdomain.L

        # Initial value f(x,v) = funcx(x)*funcv(v)
        funcx(x_in::Float64) = Initialize.compute_fx(x_in,alpha,a)
        funcv(v_in::Float64) = Initialize.compute_fv1(v_in,m)

        # Initialize v B-splines and domain
        boundconds = Nothing()
        BSplines_v = Initialize.init_bsplines(v_min,v_max,Nv_knots,splineorder_v,boundconds)
        vdomain = Initialize.init_domain_nonperiod(v_min,v_max,BSplines_v)
        v = vdomain.v
        Nv = vdomain.N

        GalerkinMatrices_v = mySplines.compute_galerkin_matrices(BSplines_v)
        (X,Vcoefs,S) = Initialize.compute_fInit_svd(x,v,r,funcx,funcv,BSplines_v,GalerkinMatrices_v)
        f = Structs.fSVD1D(S,X,Vcoefs,r,Nx,Nv,kappa,m)

        Ir = eye(r)
        Or = zeros((r,r))
        e1s_true = [[Ir;;;Or];;;;[Ir;;;Or]]
        e4s_true = [[Ir;;;Or];;;;[Ir;;;Or]]

        advections = ["ones","zeros"]
        len_advecs = length(advections)
        @assert size(e1s_true)[end-1:end] == (len_advecs,len_advecs)
        @assert size(e4s_true)[end-1:end] == (len_advecs,len_advecs)
        @testset verbose = true "" for m = eachindex(advections) 
            @testset verbose = true "(advection_x,advection_v) = ($(advections[m]),$(advections[n]))" for n = eachindex(advections)
                #println("($m,$n)")
                SplinesDLRintegs_v = mySplines.compute_dynlowrank_integrals(BSplines_v;advection=advections[m])
                CoefsSupdate = TwoParticle.compute_coefficients_Supdate(f,FourierCoefsGradient_x,FourierCoefsPoisson_x,SplinesDLRintegs_v;advection_v=advections[n])
            
                e1 = CoefsSupdate.e1
                error_e1 = norm(e1s_true[:,:,m,n].-e1)
                norm_e1_true = norm(e1s_true[:,:,m,n])
                if norm_e1_true > 0.0
                    error_e1 = error_e1/norm_e1_true
                end
                @test error_e1 <= tolerance
                #println("error_e1 = ",error_e1)
            
                e4 = CoefsSupdate.e4
                error_e4 = norm(e4s_true[:,:,n,m].-e4)
                norm_e4_true = norm(e4s_true[:,:,n,m])
                if norm_e4_true > 0.0
                    error_e4 = error_e4/norm_e4_true
                end
                @test error_e4 <= tolerance
                #println("error_e4 = ",error_e4)
            end
        end
    end

    @testset verbose = false "Timestep in updating X(x,t), V(v,t), and S(t) individually" begin

        m = 1.0; kappa = -1; a = 0.5; alpha = 0.01
        x_min = 0.0; x_max = 2*pi/a
        v_min = -6.0; v_max = 6.0
        v_min = v_min/sqrt(m); v_max = v_max/sqrt(m)
                
        Nx = 256
        Nv_knots = 256
        Nv_eval = 2*Nv_knots
        splineorder_v = 4
        r = 10

        # Initial value f(x,v) = funcx(x)*funcv(v)
        funcx(x_in::Float64) = Initialize.compute_fx(x_in,alpha,a)
        funcv(v_in::Float64) = Initialize.compute_fv1(v_in,m)
                
        xdomain = Initialize.init_domain_period(x_min,x_max,Nx)
        (FourierCoefsGradient_x,FourierCoefsHessian_x,FourierCoefsPoisson_x) = Fourier.init_fouriercoefs(xdomain)
        x = xdomain.x
        Nx = xdomain.N
        dx = xdomain.dx
        Lx = xdomain.L
                
        boundconds = Nothing()
        BSplines_v = Initialize.init_bsplines(v_min,v_max,Nv_knots,splineorder_v,boundconds)
        vdomain = Initialize.init_domain_nonperiod(v_min,v_max,BSplines_v)
        v = vdomain.v
        Nv = vdomain.N
        dv = vdomain.dv
        Lv = vdomain.L
        dveval = Lv/(Nv_eval-1)
        veval = collect(v_min:dveval:v_max)
                
        EvaluationMatrices_v = mySplines.compute_evaluation_matrices(veval,BSplines_v)
        GalerkinMatrices_v = mySplines.compute_galerkin_matrices(BSplines_v)
        Bv = EvaluationMatrices_v.B
                
        (X,Vcoefs,S) = Initialize.compute_fInit_svd(x,v,r,funcx,funcv,BSplines_v,GalerkinMatrices_v)
        f = Structs.fSVD1D(S,X,Vcoefs,r,Nx,Nv,kappa,m)
                
        Ir = eye(r)
        timeInteg = Integrators.rungekutta
                
        dts = [0.0,1.0]
        advections = ["off","ones"]
        @assert length(dts) == length(advections)
        @testset verbose = true "dt = $(dts[n]), advection = $(advections[n])" for n = eachindex(dts)
            SplinesDLRintegs_v = mySplines.compute_dynlowrank_integrals(BSplines_v;advection=advections[n])
            (CoefsXupdate,CoefsVupdate) = TwoParticle.compute_coefficients_XVupdate(f,FourierCoefsGradient_x,FourierCoefsPoisson_x,SplinesDLRintegs_v;advection_v=advections[n])
            CoefsSupdate = TwoParticle.compute_coefficients_Supdate(f,FourierCoefsGradient_x,FourierCoefsPoisson_x,SplinesDLRintegs_v;advection_v=advections[n])
        
            K = X*S
            Knew = timeInteg(K_in->TwoParticle.Kstep(K_in,FourierCoefsGradient_x,CoefsXupdate,kappa,m),K,dts[n])
            QR_Knew = LinearAlgebra.qr(Knew)
            Xnew = Matrix(QR_Knew.Q)
            XTXnew = Xnew'*Xnew
            error_K = norm(K.-Knew)/norm(K)
            error_XTXnew = norm(Ir.-XTXnew)/norm(Ir)
            if dts[n] == 0.0
                @test error_K <= tolerance
            else
                @test error_K > tolerance
            end
            @test error_XTXnew <= tolerance
            #println("error_K = ",error_K)
            #println("error_XTXnew = ",error_XTXnew)
        
            Lcoefs = Vcoefs*S'
            Lcoefsnew = timeInteg(Lcoefs_in->TwoParticle.Lstep(Lcoefs_in,GalerkinMatrices_v,SplinesDLRintegs_v,CoefsVupdate,kappa,m),Lcoefs,dts[n])
            (Vcoefsnew,_) = mySplines.qr(Lcoefsnew,GalerkinMatrices_v)
            VTVnew = InnerProducts.compute_e0(Vcoefsnew,Vcoefsnew,GalerkinMatrices_v)
            error_Lcoefs = norm(Lcoefs.-Lcoefsnew)/norm(Lcoefs)
            error_VTVnew = norm(Ir.-VTVnew)/norm(Ir)
            if dts[n] == 0.0
                @test error_Lcoefs <= tolerance
            else
                @test error_Lcoefs > tolerance
            end
            @test error_VTVnew <= tolerance
            #println("error_Lcoefs = ",error_Lcoefs)
            #println("error_VTVnew = ",error_VTVnew)
        
            Snew = timeInteg(S_in->TwoParticle.Sstep_BUG(S_in,CoefsSupdate,kappa,m),S,dts[n])
            error_S = norm(S.-Snew)/norm(S)
            if dts[n] == 0.0
                @test error_S <= tolerance
            else
                @test error_S > tolerance
            end
            # println("error_S = ",error_S)
        end
    end

    @testset verbose = false "Timestep in updating f(x,v,t)" begin

        m = 1.0; kappa = -1; a = 0.5; alpha = 0.01
        x_min = 0.0; x_max = 2*pi/a
        v_min = -6.0; v_max = 6.0
        v_min = v_min/sqrt(m); v_max = v_max/sqrt(m)

        Nx = 256
        Nv_knots = 256
        Nv_eval = 2*Nv_knots
        splineorder_v = 4
        r = 10

        # Initial value f(x,v) = funcx(x)*funcv(v)
        funcx(x_in::Float64) = Initialize.compute_fx(x_in,alpha,a)
        funcv(v_in::Float64) = Initialize.compute_fv1(v_in,m)

        xdomain = Initialize.init_domain_period(x_min,x_max,Nx)
        (FourierCoefsGradient_x,FourierCoefsHessian_x,FourierCoefsPoisson_x) = Fourier.init_fouriercoefs(xdomain)
        x = xdomain.x
        Nx = xdomain.N
        dx = xdomain.dx
        Lx = xdomain.L

        boundconds = Nothing()
        BSplines_v = Initialize.init_bsplines(v_min,v_max,Nv_knots,splineorder_v,boundconds)
        vdomain = Initialize.init_domain_nonperiod(v_min,v_max,BSplines_v)
        v = vdomain.v
        Nv = vdomain.N
        dv = vdomain.dv
        Lv = vdomain.L
        dveval = Lv/(Nv_eval-1)
        veval = collect(v_min:dveval:v_max)

        EvaluationMatrices_v = mySplines.compute_evaluation_matrices(veval,BSplines_v)
        GalerkinMatrices_v = mySplines.compute_galerkin_matrices(BSplines_v)
        Bv = EvaluationMatrices_v.B

        (X,Vcoefs,S) = Initialize.compute_fInit_svd(x,v,r,funcx,funcv,BSplines_v,GalerkinMatrices_v)
        f = Structs.fSVD1D(S,X,Vcoefs,r,Nx,Nv,kappa,m)
        f_full = X*S*(Bv*Vcoefs)'

        timeInteg = Integrators.rungekutta
        dts = [0.0,0.01]
        @testset verbose = true "dt = $(dts[n]), advection = off" for n = eachindex(dts)
            SplinesDLRintegs_v = mySplines.compute_dynlowrank_integrals(BSplines_v;advection="off")
            fnew = TwoParticle.updatef_BUG_fixedrank(f,FourierCoefsGradient_x,FourierCoefsPoisson_x,GalerkinMatrices_v,SplinesDLRintegs_v,timeInteg,dts[n];advection_v="off")
            Xnew = fnew.X
            Vcoefsnew = fnew.Vcoefs
            Snew = fnew.S
            fnew_full = Xnew*Snew*(Bv*Vcoefsnew)'
            error_f = sqrt(trapz(veval,sum((f_full.-fnew_full).^2*dx,dims=1))[1])/sqrt(trapz(veval,sum(f_full.^2*dx,dims=1))[1])
            if dts[n] == 0.0
                @test error_f <= tolerance
            else
                @test error_f > tolerance
            end
            #println("error_f = ",error_f)
        end
    end
end