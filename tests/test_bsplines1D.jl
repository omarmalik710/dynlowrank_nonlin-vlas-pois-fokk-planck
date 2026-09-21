using ..Test
using ..LinearAlgebra
using ..Polynomials
using ..SpecialPolynomials
using ..BSplineKit
using ..Trapz
using ..Structs
using ..Initialize
using ..mySplines
using ..InnerProducts

runtests_bsplines1D(;tolerance=1e-4::Float64) = @testset verbose = true "[1D] TESTS FOR B-SPLINES BASIS" begin

    @testset "B-splines matrices" begin

        v_min = -1.0; v_max = 1.0; Nv_knots = 32; Nv_eval = 8192
        splineorder = 6; boundconds = Nothing()
        BSplines = Initialize.init_bsplines(v_min,v_max,Nv_knots,splineorder,boundconds)
        domain = Initialize.init_domain_nonperiod(v_min,v_max,BSplines)
        v = domain.v; dv = domain.dv; Lv = domain.L; Nv = domain.N

        Lv = v_max - v_min
        dveval = Lv/(Nv_eval-1)
        veval = collect(v_min:dveval:v_max)
        EvaluationMatrices = mySplines.compute_evaluation_matrices(veval,BSplines)
        GalerkinMatrices = mySplines.compute_galerkin_matrices(BSplines)

        B = EvaluationMatrices.B
        M_true = GalerkinMatrices.M00
        # Compute mass matrix by numerically integrating B-splines at evaluation points
        M = zeros((Nv,Nv))
        for i = 1:Nv
            for j = 1:Nv
                M[i,j] = trapz(veval,B[:,i].*B[:,j])
            end
        end
        error_M = norm(M_true.-M)/norm(M_true)
        @test error_M <= tolerance
        #println("error_M = ",error_M)

        advections = ["ones","zeros"]
        # Append true matrices, each of which has two axes, for each advection case along the third axis
        b1s_true = [M_true;;;zeros((Nv,Nv))]
        @assert length(advections) == size(b1s_true)[end]
        @testset "advection = $(advections[n])" for n = eachindex(advections)
            SplinesDLRintegs = mySplines.compute_dynlowrank_integrals(BSplines;advection=advections[n])
            b1 = SplinesDLRintegs.b1
            error_b1 = norm(b1s_true[:,:,n].-b1)
            norm_b1_true = norm(b1s_true[:,:,n])
            if norm_b1_true > 0.0
                error_b1 = error_b1/norm_b1_true
            end
            @test error_b1 <= tolerance
            #println("error_b1 = ",error_b1)
        end
    end

    @testset "Integrals with Hermite polynomials" begin

        vh = variable(Polynomial{Rational{Int}})
        hermite(v::Float64,l::Int64) = SpecialPolynomials.basis(Hermite,l)(vh)(v)

        v_min = -1.0; v_max = 1.0; Nv_knots = 64; Nv_eval = 8192
        splineorder = 6; boundconds = Nothing()
        BSplines = Initialize.init_bsplines(v_min,v_max,Nv_knots,splineorder,boundconds)
        bsplines = BSplines.bsplines
        domain = Initialize.init_domain_nonperiod(v_min,v_max,BSplines)
        v = domain.v; dv = domain.dv; Lv = domain.L; Nv = domain.N

        Lv = v_max - v_min
        dveval = Lv/(Nv_eval-1)
        veval = collect(v_min:dveval:v_max)
        EvaluationMatrices = mySplines.compute_evaluation_matrices(veval,BSplines)
        B = EvaluationMatrices.B

        GalerkinMatrices = mySplines.compute_galerkin_matrices(BSplines)
        M = GalerkinMatrices.M00

        # Construct r Hermite polynomials of degree up to r-1, set
        # r = splineorder to ensure exact evaluation of projection
        # integrals using B-splines with degree splineorder-1
        # via gauss-legendre quadrature
        r = splineorder
        Heval_true = zeros((Nv_eval,r))
        for i = 1:r
            Heval_true[:,i] .= hermite.(veval,i-1)
        end

        # True values for integrals of
        #   H_{i-1}(v)*H_{j-1}(v),
        #   H_{i-1}(v)*v*H_{j-1}(v), and 
        #   H_{i-1}(v)*dH_{j-1}(v),
        # for i,j = 1,...,r from v = v_min to v = v_max
        # (Computing using the Polynomials and SpecialPolynomials libraries)
        c0HH_true = zeros((r,r))
        c1HH_true = zeros((r,r))
        c2HH_true = zeros((r,r))
        weight = SpecialPolynomials.basis(Hermite,1)/2 # v
        for i = 1:r
            polyi = SpecialPolynomials.basis(Hermite,i-1) # H_{i-1}(v)
            for j = 1:r
                polyj = SpecialPolynomials.basis(Hermite,j-1) # H_{j-1}(v)
                dpolyj = Polynomials.derivative(polyj)
                c0HH_true[i,j] = Polynomials.integrate(polyi*polyj,v_min,v_max)
                c1HH_true[i,j] = Polynomials.integrate(polyi*weight*polyj,v_min,v_max)
                c2HH_true[i,j] = Polynomials.integrate(polyi*dpolyj,v_min,v_max)
            end
        end

        rhs = zeros((Nv,r))
        for i = 1:r
            rhs[:,i] .= galerkin_projection(v_in->hermite(v_in,i-1),bsplines)
        end
        Hcoefs = M\rhs
        Heval = B*Hcoefs
        errors_Heval = zeros((r,))
        for i = 1:r
            errors_Heval[i] = sqrt(trapz(veval,(Heval_true[:,i].-Heval[:,i]).^2))
        end
        error_Heval = sum(errors_Heval)/norm(Heval_true)
        @test error_Heval <= tolerance
        #println("error_Heval = ",error_Heval)

        c0HH = InnerProducts.compute_c0(Hcoefs,Hcoefs,GalerkinMatrices)
        error_c0HH = norm(c0HH_true.-c0HH)/norm(c0HH_true)
        @test error_c0HH <= tolerance
        #println("error_c0HH = ",error_c0HH)

        advections = ["off","ones","zeros"]
        # Append true values of c1HH, which has two axes, for each advection case along the third axis
        c1HHs_true = [c1HH_true;;;c0HH_true;;;zeros((r,r))]
        @assert length(advections) == size(c1HHs_true)[end]
        @testset "advection = $(advections[n])" for n = eachindex(advections)
            SplinesDLRintegs = mySplines.compute_dynlowrank_integrals(BSplines;advection=advections[n])
            c1HH = InnerProducts.compute_c1(Hcoefs,Hcoefs,SplinesDLRintegs)
            error_c1HH = norm(c1HHs_true[:,:,n].-c1HH)
            norm_c1HH_true = norm(c1HHs_true[:,:,n])
            if norm_c1HH_true > 0.0
                error_c1HH = error_c1HH/norm_c1HH_true
            end
            @test error_c1HH <= tolerance
            #println("error_c1HH = ",error_c1HH)
        end

        SplinesDLRintegs = mySplines.compute_dynlowrank_integrals(BSplines;advection="off")
        c2HH = InnerProducts.compute_c2(Hcoefs,Hcoefs,SplinesDLRintegs)
        error_c2HH = norm(c2HH_true.-c2HH)/norm(c2HH_true)
        @test error_c2HH <= tolerance
        #println("error_c2HH = ",error_c2HH)
    end
    
    @testset "Integrals with gaussians" begin

        function funcv(v::Float64,gamm::Float64)
            return (sqrt(gamm/pi))*exp(-gamm*v.^2)
        end

        function dfuncv(v::Float64,gamm::Float64)
            return -2*gamm*v*funcv(v,gamm)
        end

        v_min = -6.0; v_max = 6.0; Nv_knots = 2048; Nv_eval = 8192
        splineorder = 4; boundconds = Nothing()
        BSplines = Initialize.init_bsplines(v_min,v_max,Nv_knots,splineorder,boundconds)
        bsplines = BSplines.bsplines
        domain = Initialize.init_domain_nonperiod(v_min,v_max,BSplines)
        v = domain.v; dv = domain.dv; Lv = domain.L; Nv = domain.N

        Lv = v_max - v_min
        dveval = Lv/(Nv_eval-1)
        veval = collect(v_min:dveval:v_max)
        EvaluationMatrices = mySplines.compute_evaluation_matrices(veval,BSplines)
        B = EvaluationMatrices.B

        GalerkinMatrices = mySplines.compute_galerkin_matrices(BSplines)
        M = GalerkinMatrices.M00

        # Construct r Gaussians of uniformly-sampled widths
        gamms = [0.2,0.3,0.4,0.5,0.6]
        r = length(gamms)
        geval_true = zeros((Nv_eval,r))
        dgeval_true = zeros((Nv_eval,r))
        for i = 1:r
            geval_true[:,i] .= funcv.(veval,gamms[i])
            dgeval_true[:,i] .= dfuncv.(veval,gamms[i])
        end

        # True values for integrals of
        #   g_{i}(v)*g_{j}(v),
        #   g_{i}(v)*v*dg_{j}(v), and 
        #   g_{i}(v)*d2g_{j}(v),
        # for i,j = 1,...,r from v = v_min to v = v_max
        # (Computing using Mathematica)
        c0gg_true = zeros((r,r))
        c1gdg_true = zeros((r,r))
        c2gdg_true = zeros((r,r))
        for i = 1:r
            gammi = gamms[i]
            for j = 1:r
                gammj = gamms[j]
                c0gg_true[i,j] = sqrt(gammi*gammj/((gammi+gammj)*pi))
                c1gdg_true[i,j] = -sqrt(gammi/pi)*(gammj/(gammi+gammj))^(1.5)
                c2gdg_true[i,j] = -(2/sqrt(pi))*((gammi*gammj)/(gammi+gammj))^(1.5)
            end
        end

        rhs_g = zeros((Nv,r))
        rhs_dg = zeros((Nv,r))
        for i = 1:r
            rhs_g[:,i] .= galerkin_projection(v_in->funcv(v_in,gamms[i]),bsplines)
            rhs_dg[:,i] .= galerkin_projection(v_in->dfuncv(v_in,gamms[i]),bsplines)
        end
        gcoefs = M\rhs_g
        dgcoefs = M\rhs_dg

        geval = B*gcoefs
        dgeval = B*dgcoefs
        errors_geval = zeros((r,))
        errors_dgeval = zeros((r,))
        for i = 1:r
            errors_geval[i] = sqrt(trapz(veval,(geval_true[:,i].-geval[:,i]).^2))/sqrt(trapz(veval,geval_true[:,i].^2))
            errors_dgeval[i] = sqrt(trapz(veval,(dgeval_true[:,i].-dgeval[:,i]).^2))/sqrt(trapz(veval,dgeval_true[:,i].^2))
        end
        error_geval = sum(errors_geval)/sqrt(r)
        error_dgeval = sum(errors_dgeval)/sqrt(r)
        @test error_geval <= tolerance
        @test error_dgeval <= tolerance
        #println("error_geval = ",error_geval)
        #println("error_dgeval = ",error_dgeval)

        c0gg = InnerProducts.compute_c0(gcoefs,gcoefs,GalerkinMatrices)
        error_c0gg = norm(c0gg_true.-c0gg)/norm(c0gg_true)
        @test error_c0gg <= tolerance
        #println("error_c0gg = ",error_c0gg)

        advections = ["off","ones","zeros"]
        c1ggs_true = [zeros(r,r);;;c0gg_true;;;zeros(r,r)]
        c1gdgs_true = [c1gdg_true;;;zeros(r,r);;;zeros(r,r)]
        @assert length(advections) == size(c1ggs_true)[end]
        @assert length(advections) == size(c1gdgs_true)[end]
        @testset "advection = $(advections[n])" for n = eachindex(advections)
            SplinesDLRintegs = mySplines.compute_dynlowrank_integrals(BSplines;advection=advections[n])
            c1gg = InnerProducts.compute_c1(gcoefs,gcoefs,SplinesDLRintegs)
            error_c1gg = norm(c1ggs_true[:,:,n].-c1gg)
            norm_c1gg_true = norm(c1ggs_true[:,:,n])
            if norm_c1gg_true > 0.0
                error_c1gg = error_c1gg/norm_c1gg_true
            end
            @test error_c1gg <= tolerance
            #println("error_c1gg = ",error_c1gg)

            c1gdg = InnerProducts.compute_c1(gcoefs,dgcoefs,SplinesDLRintegs)
            error_c1gdg = norm(c1gdgs_true[:,:,n].-c1gdg)
            norm_c1gdg_true = norm(c1gdgs_true[:,:,n])
            if norm_c1gdg_true > 0.0
                error_c1gdg = error_c1gdg/norm_c1gdg_true
            end
            @test error_c1gdg <= tolerance
            #println("error_c1gdg = ",error_c1gdg)
        end

        SplinesDLRintegs = mySplines.compute_dynlowrank_integrals(BSplines;advection="off")
        c2gg = InnerProducts.compute_c2(gcoefs,gcoefs,SplinesDLRintegs)
        c2gdg = InnerProducts.compute_c2(gcoefs,dgcoefs,SplinesDLRintegs)
        error_c2gg = norm(c2gg)/r
        error_c2gdg = norm(c2gdg_true.-c2gdg)/norm(c2gdg_true)
        @test error_c2gg <= tolerance
        @test error_c2gdg <= tolerance
        #println("error_c2gg = ",error_c2gg)
        #println("error_c2gdg = ",error_c2gdg)
    end
end