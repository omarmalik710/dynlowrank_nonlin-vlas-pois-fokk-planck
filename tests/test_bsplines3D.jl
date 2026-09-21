using ..Test
using ..LinearAlgebra
using ..Polynomials
using ..SpecialPolynomials
using ..BSplineKit
using ..FastGaussQuadrature
using ..Trapz
using ..Structs
using ..Initialize
using ..mySplines
using ..InnerProducts

runtests_bsplines3D(;tolerance=1e-4::Float64) = @testset verbose = true "[3D] TESTS FOR B-SPLINES BASIS" begin

    @testset "Integrals with Hermite polynomials" begin

        vh = variable(Polynomial{Rational{Int}})
        hermite(v::Float64,l::Int64) = SpecialPolynomials.basis(Hermite,l)(vh)(v)
        hermite_deriv(v::Float64,l::Int64) = Polynomials.derivative(SpecialPolynomials.basis(Hermite,l))(vh)(v)

        v_min = -1.0; v_max = 1.0
        vx_min = v_min; vx_max = v_max
        vy_min = v_min; vy_max = v_max
        vz_min = v_min; vz_max = v_max
        Nv_knots = 32
        Nvx_knots = Nv_knots
        Nvy_knots = Nv_knots
        Nvz_knots = Nv_knots
        Nv_eval = 64
        Nvx_eval = Nv_eval
        Nvy_eval = Nv_eval
        Nvz_eval = Nv_eval
        splineorder = 6
        splineorder_vx = splineorder
        splineorder_vy = splineorder
        splineorder_vz = splineorder

        boundcondsvx = Nothing()
        boundcondsvy = Nothing()
        boundcondsvz = Nothing()
        BSplines = Initialize.init_bsplines(vx_min,vx_max,Nvx_knots,splineorder_vx,
                                              vy_min,vy_max,Nvy_knots,splineorder_vy,
                                              vz_min,vz_max,Nvz_knots,splineorder_vz,
                                              boundcondsvx,boundcondsvy,boundcondsvz)
        bsplinesvx = BSplines.bsplines_comp1
        bsplinesvy = BSplines.bsplines_comp2
        bsplinesvz = BSplines.bsplines_comp3
        vdomain = Initialize.init_domain_nonperiod(v_min,v_max,v_min,v_max,v_min,v_max,BSplines)
        vx = vdomain.comp1
        vy = vdomain.comp2
        vz = vdomain.comp3
        dvx = vdomain.dcomp1
        dvy = vdomain.dcomp2
        dvz = vdomain.dcomp3
        Lvx = vdomain.Lcomp1
        Lvy = vdomain.Lcomp2
        Lvz = vdomain.Lcomp3
        Nvx = vdomain.Ncomp1
        Nvy = vdomain.Ncomp2
        Nvz = vdomain.Ncomp3

        dvx_eval = Lvx/(Nvx_eval-1)
        dvy_eval = Lvy/(Nvy_eval-1)
        dvz_eval = Lvz/(Nvz_eval-1)
        vx_eval = collect(vx_min:dvx_eval:vx_max)
        vy_eval = collect(vy_min:dvy_eval:vy_max)
        vz_eval = collect(vz_min:dvz_eval:vz_max)

        EvaluationMatrices = mySplines.compute_evaluation_matrices(vx_eval,vy_eval,vz_eval,BSplines)
        Bvx = EvaluationMatrices.Bcomp1
        Bvy = EvaluationMatrices.Bcomp2
        Bvz = EvaluationMatrices.Bcomp3

        GalerkinMatrices = mySplines.compute_galerkin_matrices(BSplines)
        Mvx = GalerkinMatrices.Mcomp1_00
        Mvy = GalerkinMatrices.Mcomp2_00
        Mvz = GalerkinMatrices.Mcomp3_00

        # Construct r Hermite polynomials of degree up to r-1, set
        # r = splineorder to ensure exact evaluation of projection
        # integrals using B-splines with degree splineorder-1
        # via gauss-legendre quadrature
        r = splineorder
        vx_eval = reshape(vx_eval,(Nvx_eval,1,1))
        vy_eval = reshape(vy_eval,(1,Nvy_eval,1))
        vz_eval = reshape(vz_eval,(1,1,Nvz_eval))
        Heval_true = zeros((Nvx_eval,Nvy_eval,Nvz_eval,r))
        dHeval_true = zeros((Nvx_eval,Nvy_eval,Nvz_eval,r))
        for i = 1:r
            Heval_true[:,:,:,i] = hermite.(vx_eval,i-1).*hermite.(vy_eval,i-1).*hermite.(vz_eval,i-1)
            dHeval_true[:,:,:,i] = hermite_deriv.(vx_eval,i-1).*hermite.(vy_eval,i-1).*hermite.(vz_eval,i-1) .+
                                   hermite.(vx_eval,i-1).*hermite_deriv.(vy_eval,i-1).*hermite.(vz_eval,i-1) .+
                                   hermite.(vx_eval,i-1).*hermite.(vy_eval,i-1).*hermite_deriv.(vz_eval,i-1)
        end

        # True values for integrals of
        #   H_{i-1}(v)*H_{j-1}(v),
        #   H_{i-1}(v)*v*H'_{j-1}(v), and 
        #   H_{i-1}(v)*H''_{j-1}(v),
        # for i,j = 1,...,r from v = v_min to v = v_max
        # (Computing using the Polynomials and SpecialPolynomials libraries)
        c0HH_true = zeros((r,r))
        c1HdH_true = zeros((3,r,r))
        c2HdH_true = zeros((3,r,r))
        weight = SpecialPolynomials.basis(Hermite,1)/2 # v
        for i = 1:r
            polyi = SpecialPolynomials.basis(Hermite,i-1) # H_{i-1}(v)
            for j = 1:r
                polyj = SpecialPolynomials.basis(Hermite,j-1) # H_{j-1}(v)
                dpolyj = Polynomials.derivative(polyj)
                d2polyj = Polynomials.derivative(dpolyj)
            
                # 1D integrals
                c0HH_1D = Polynomials.integrate(polyi*polyj,v_min,v_max)
                c1HdH_1D = Polynomials.integrate(polyi*weight*dpolyj,v_min,v_max)
                c2HdH_1D = Polynomials.integrate(polyi*d2polyj,v_min,v_max)
            
                # 3D integrals as products of 1D integrals
                c0HH_true[i,j] = c0HH_1D*c0HH_1D*c0HH_1D
                c1HdH_true[1,i,j] = c1HdH_1D*c0HH_1D*c0HH_1D
                c1HdH_true[2,i,j] = c0HH_1D*c1HdH_1D*c0HH_1D
                c1HdH_true[3,i,j] = c0HH_1D*c0HH_1D*c1HdH_1D
                c2HdH_true[1,i,j] = c2HdH_1D*c0HH_1D*c0HH_1D
                c2HdH_true[2,i,j] = c0HH_1D*c2HdH_1D*c0HH_1D
                c2HdH_true[3,i,j] = c0HH_1D*c0HH_1D*c2HdH_1D
            end
        end

        rhs_vx = zeros((Nvx,r))
        rhs_vy = zeros((Nvy,r))
        rhs_vz = zeros((Nvz,r))
        rhs_deriv_vx = zeros((Nvx,r))
        rhs_deriv_vy = zeros((Nvy,r))
        rhs_deriv_vz = zeros((Nvz,r))
        for i = 1:r
            rhs_vx[:,i] = galerkin_projection(v_in->hermite(v_in,i-1),bsplinesvx)
            rhs_vy[:,i] = galerkin_projection(v_in->hermite(v_in,i-1),bsplinesvy)
            rhs_vz[:,i] = galerkin_projection(v_in->hermite(v_in,i-1),bsplinesvz)
            rhs_deriv_vx[:,i] = galerkin_projection(v_in->hermite_deriv(v_in,i-1),bsplinesvx)
            rhs_deriv_vy[:,i] = galerkin_projection(v_in->hermite_deriv(v_in,i-1),bsplinesvy)
            rhs_deriv_vz[:,i] = galerkin_projection(v_in->hermite_deriv(v_in,i-1),bsplinesvz)
        end
        rhs_vx = reshape(rhs_vx,(Nvx,1,1,r))
        rhs_vy = reshape(rhs_vx,(1,Nvy,1,r))
        rhs_vz = reshape(rhs_vx,(1,1,Nvz,r))
        rhs = rhs_vx.*rhs_vy.*rhs_vz
        Hcoefs = mySplines.sptdm(rhs,Mvx,Mvy,Mvz)
        Heval = mySplines.spttm(Hcoefs,Bvx,Bvy,Bvz)

        # To test the functions compute_c1() and compute_c2(), the sum of
        # the first partial derivatives is used as their second argument.
        # These functions return integrals of weighted products and gradients,
        # respectively. Using a sum of first partial derivatives ensures
        # that at least one of the 1D integrands in the sum is not odd:
        # this guarantees that at least one 3D integral (a Kronecker product
        # of 1D integrals over a symmetric domain) is non-zero
        rhs_deriv_vx = reshape(rhs_deriv_vx,(Nvx,1,1,r))
        rhs_deriv_vy = reshape(rhs_deriv_vx,(1,Nvy,1,r))
        rhs_deriv_vz = reshape(rhs_deriv_vx,(1,1,Nvz,r))
        rhs_deriv = rhs_deriv_vx.*rhs_vy.*rhs_vz .+
                    rhs_vx.*rhs_deriv_vy.*rhs_vz .+
                    rhs_vx.*rhs_vy.*rhs_deriv_vz
        dHcoefs = mySplines.sptdm(rhs_deriv,Mvx,Mvy,Mvz)
        dHeval = mySplines.spttm(dHcoefs,Bvx,Bvy,Bvz)

        errors_Heval = zeros((r,))
        errors_dHeval = zeros((r,))
        for i = 1:r
            errors_Heval[i] = sqrt(trapz((vx_eval,vy_eval,vz_eval),(Heval_true[:,:,:,i].-Heval[:,:,:,i]).^2))
            norm_Heval_true = sqrt(trapz((vx_eval,vy_eval,vz_eval),Heval_true[:,:,:,i].^2))
            if norm_Heval_true > 0.0
                errors_Heval[i] = errors_Heval[i]/norm_Heval_true
            else
                errors_Heval[i] = errors_Heval[i]/sqrt(Nvx_eval*Nvy_eval*Nvz_eval)
            end
        
            errors_dHeval[i] = sqrt(trapz((vx_eval,vy_eval,vz_eval),(dHeval_true[:,:,:,i].-dHeval[:,:,:,i]).^2))
            norm_dHeval_true = sqrt(trapz((vx_eval,vy_eval,vz_eval),dHeval_true[:,:,:,i].^2))
            if norm_dHeval_true > 0.0
                errors_dHeval[i] = errors_dHeval[i]/norm_dHeval_true
            else
                errors_dHeval[i] = errors_dHeval[i]/sqrt(Nvx_eval*Nvy_eval*Nvz_eval)
            end
        end
        error_Heval = sum(errors_Heval)/sqrt(r)
        error_dHeval = sum(errors_dHeval)/sqrt(r)
        @test error_Heval <= tolerance
        @test error_dHeval <= tolerance
        #println("error_Heval = ",error_Heval)
        #println("error_dHeval = ",error_dHeval)

        c0HH = InnerProducts.compute_c0_tenop(Hcoefs,Hcoefs,GalerkinMatrices)
        error_c0HH = norm(c0HH_true.-c0HH)/norm(c0HH_true)
        @test error_c0HH <= tolerance
        #println("error_c0HH = ",error_c0HH)

        SplinesDLRintegs = mySplines.compute_dynlowrank_integrals(BSplines;advection=("off","off","off"))

        c1HH = InnerProducts.compute_c1_tenop(Hcoefs,Hcoefs,GalerkinMatrices,SplinesDLRintegs)
        error_c1HH = norm(c1HH)/sqrt(3*r*r)
        @test error_c1HH <= tolerance
        #println("error_c1HH = ",error_c1HH)

        c1HdH = InnerProducts.compute_c1_tenop(Hcoefs,dHcoefs,GalerkinMatrices,SplinesDLRintegs)
        error_c1HdH = norm(c1HdH_true.-c1HdH)/norm(c1HdH_true)
        @test error_c1HdH <= tolerance
        #println("error_c1HdH = ",error_c1HdH)

        c2HH = InnerProducts.compute_c2_tenop(Hcoefs,Hcoefs,GalerkinMatrices,SplinesDLRintegs)
        error_c2HH = norm(c2HH)/sqrt(3*r*r)
        @test error_c2HH <= tolerance
        #println("error_c2HH = ",error_c2HH)

        c2HdH = InnerProducts.compute_c2_tenop(Hcoefs,dHcoefs,GalerkinMatrices,SplinesDLRintegs)
        error_c2HdH = norm(c2HdH_true.-c2HdH)/norm(c2HdH_true)
        @test error_c2HdH <= tolerance
        #println("error_c2HdH = ",error_c2HdH)

        advections = [("off","off","off"),("ones","ones","ones"),("zeros","zeros","zeros"),
                      ("ones","zeros","zeros"),("zeros","ones","zeros"),("zeros","zeros","ones"),
                      ("ones","ones","zeros"),("ones","zeros","ones"),("zeros","ones","ones")]
        # Append true values of c1HH, which has two axes, for each advection case along the third axis
        c1HHs_true = zeros((3,r,r,length(advections)))
        c1HHs_true[1,:,:,:] = [zeros((r,r));;;c0HH_true;;;zeros((r,r));;;
                               c0HH_true;;;zeros((r,r));;;zeros((r,r));;;
                               c0HH_true;;;c0HH_true;;;zeros((r,r))]
        c1HHs_true[2,:,:,:] = [zeros((r,r));;;c0HH_true;;;zeros((r,r));;;
                               zeros((r,r));;;c0HH_true;;;zeros((r,r));;;
                               c0HH_true;;;zeros((r,r));;;c0HH_true]
        c1HHs_true[3,:,:,:] = [zeros((r,r));;;c0HH_true;;;zeros((r,r));;;
                               zeros((r,r));;;zeros((r,r));;;c0HH_true;;;
                               zeros((r,r));;;c0HH_true;;;c0HH_true]
        @assert length(advections) == size(c1HHs_true)[end]
        @testset "advection = $(advections[n])" for n = eachindex(advections)
            SplinesDLRintegs = mySplines.compute_dynlowrank_integrals(BSplines;advection=advections[n])
        
            c1HH = InnerProducts.compute_c1_tenop(Hcoefs,Hcoefs,GalerkinMatrices,SplinesDLRintegs)
            error_c1HH = norm(c1HHs_true[:,:,:,n].-c1HH)/sqrt(3*r*r)
            norm_c1HH_true = norm(c1HHs_true[:,:,:,n])/sqrt(3*r*r)
            if norm_c1HH_true > 0.0
                error_c1HH = error_c1HH/norm_c1HH_true
            end
            @test error_c1HH <= tolerance
            #println("error_c1HH = ",error_c1HH)
        end
    end
    
    @testset "Integrals with gaussians" begin

        funcv(v::Float64,gamm::Float64) = sqrt(gamm/pi)*exp(-gamm*v^2)
        funcv_deriv(v::Float64,gamm::Float64) = -2*gamm*v*funcv(v,gamm)

        v_min = -8.0; v_max = 8.0
        vx_min = v_min; vx_max = v_max
        vy_min = v_min; vy_max = v_max
        vz_min = v_min; vz_max = v_max
        Nv_knots = 128
        Nvx_knots = Nv_knots
        Nvy_knots = Nv_knots
        Nvz_knots = Nv_knots
        Nv_eval = 128
        Nvx_eval = Nv_eval
        Nvy_eval = Nv_eval
        Nvz_eval = Nv_eval
        splineorder = 4
        splineorder_vx = splineorder
        splineorder_vy = splineorder
        splineorder_vz = splineorder

        boundcondsvx = Nothing()
        boundcondsvy = Nothing()
        boundcondsvz = Nothing()
        BSplines = Initialize.init_bsplines(vx_min,vx_max,Nvx_knots,splineorder_vx,
                                              vy_min,vy_max,Nvy_knots,splineorder_vy,
                                              vz_min,vz_max,Nvz_knots,splineorder_vz,
                                              boundcondsvx,boundcondsvy,boundcondsvz)
        bsplinesvx = BSplines.bsplines_comp1
        bsplinesvy = BSplines.bsplines_comp2
        bsplinesvz = BSplines.bsplines_comp3
        vdomain = Initialize.init_domain_nonperiod(v_min,v_max,v_min,v_max,v_min,v_max,BSplines)
        vx = vdomain.comp1
        vy = vdomain.comp2
        vz = vdomain.comp3
        dvx = vdomain.dcomp1
        dvy = vdomain.dcomp2
        dvz = vdomain.dcomp3
        Lvx = vdomain.Lcomp1
        Lvy = vdomain.Lcomp2
        Lvz = vdomain.Lcomp3
        Nvx = vdomain.Ncomp1
        Nvy = vdomain.Ncomp2
        Nvz = vdomain.Ncomp3

        dvx_eval = Lvx/(Nvx_eval-1)
        dvy_eval = Lvy/(Nvy_eval-1)
        dvz_eval = Lvz/(Nvz_eval-1)
        vx_eval = collect(vx_min:dvx_eval:vx_max)
        vy_eval = collect(vy_min:dvy_eval:vy_max)
        vz_eval = collect(vz_min:dvz_eval:vz_max)

        EvaluationMatrices = mySplines.compute_evaluation_matrices(vx_eval,vy_eval,vz_eval,BSplines)
        Bvx = EvaluationMatrices.Bcomp1
        Bvy = EvaluationMatrices.Bcomp2
        Bvz = EvaluationMatrices.Bcomp3

        GalerkinMatrices = mySplines.compute_galerkin_matrices(BSplines)
        Mvx = GalerkinMatrices.Mcomp1_00
        Mvy = GalerkinMatrices.Mcomp2_00
        Mvz = GalerkinMatrices.Mcomp3_00

        # Construct r funcv polynomials of degree up to r-1, set
        # r = splineorder to ensure exact evaluation of projection
        # integrals using B-splines with degree splineorder-1
        # via gauss-legendre quadrature
        gamms = [0.2,0.3,0.4,0.5,0.6]
        r = length(gamms)
        vx_eval = reshape(vx_eval,(Nvx_eval,1,1))
        vy_eval = reshape(vy_eval,(1,Nvy_eval,1))
        vz_eval = reshape(vz_eval,(1,1,Nvz_eval))
        geval_true = zeros((Nvx_eval,Nvy_eval,Nvz_eval,r))
        dgeval_true = zeros((Nvx_eval,Nvy_eval,Nvz_eval,r))
        for i = 1:r
            gammi = gamms[i]
            geval_true[:,:,:,i] = funcv.(vx_eval,gammi).*funcv.(vy_eval,gammi).*funcv.(vz_eval,gammi)
            dgeval_true[:,:,:,i] = funcv_deriv.(vx_eval,gammi).*funcv.(vy_eval,gammi).*funcv.(vz_eval,gammi) .+
                                   funcv.(vx_eval,gammi).*funcv_deriv.(vy_eval,gammi).*funcv.(vz_eval,gammi) .+
                                   funcv.(vx_eval,gammi).*funcv.(vy_eval,gammi).*funcv_deriv.(vz_eval,gammi)
        end

        # True values for integrals of
        #   g_{i}(v)*g_{j}(v),
        #   g_{i}(v)*v*g'_{j}(v), and 
        #   g_{i}(v)*g''_{j}(v),
        # for i,j = 1,...,r from v = v_min to v = v_max
        # (Computing using Mathematica)
        c0gg_true = zeros((r,r))
        c1gdg_true = zeros((3,r,r))
        c2gdg_true = zeros((3,r,r))
        for i = 1:r
            gammi = gamms[i]
            for j = 1:r
                gammj = gamms[j]
            
                # 1D integrals
                c0gg_1D = sqrt(gammi*gammj/((gammi+gammj)*pi))
                c1gdg_1D = -sqrt(gammi/pi)*(gammj/(gammi+gammj))^(1.5)
                c2gdg_1D = -(2/sqrt(pi))*((gammi*gammj)/(gammi+gammj))^(1.5)
            
                # 3D integrals as products of 1D integrals
                c0gg_true[i,j] = c0gg_1D*c0gg_1D*c0gg_1D
                c1gdg_true[1,i,j] = c1gdg_1D*c0gg_1D*c0gg_1D
                c1gdg_true[2,i,j] = c0gg_1D*c1gdg_1D*c0gg_1D
                c1gdg_true[3,i,j] = c0gg_1D*c0gg_1D*c1gdg_1D
                c2gdg_true[1,i,j] = c2gdg_1D*c0gg_1D*c0gg_1D
                c2gdg_true[2,i,j] = c0gg_1D*c2gdg_1D*c0gg_1D
                c2gdg_true[3,i,j] = c0gg_1D*c0gg_1D*c2gdg_1D
            end
        end

        rhs_vx = zeros((Nvx,r))
        rhs_vy = zeros((Nvy,r))
        rhs_vz = zeros((Nvz,r))
        rhs_deriv_vx = zeros((Nvx,r))
        rhs_deriv_vy = zeros((Nvy,r))
        rhs_deriv_vz = zeros((Nvz,r))
        for i = 1:r
            gammi = gamms[i]
            rhs_vx[:,i] = galerkin_projection(v_in->funcv(v_in,gammi),bsplinesvx)
            rhs_vy[:,i] = galerkin_projection(v_in->funcv(v_in,gammi),bsplinesvy)
            rhs_vz[:,i] = galerkin_projection(v_in->funcv(v_in,gammi),bsplinesvz)
            rhs_deriv_vx[:,i] = galerkin_projection(v_in->funcv_deriv(v_in,gammi),bsplinesvx)
            rhs_deriv_vy[:,i] = galerkin_projection(v_in->funcv_deriv(v_in,gammi),bsplinesvy)
            rhs_deriv_vz[:,i] = galerkin_projection(v_in->funcv_deriv(v_in,gammi),bsplinesvz)
        end
        rhs_vx = reshape(rhs_vx,(Nvx,1,1,r))
        rhs_vy = reshape(rhs_vx,(1,Nvy,1,r))
        rhs_vz = reshape(rhs_vx,(1,1,Nvz,r))
        rhs = rhs_vx.*rhs_vy.*rhs_vz
        gcoefs = mySplines.sptdm(rhs,Mvx,Mvy,Mvz)
        geval = mySplines.spttm(gcoefs,Bvx,Bvy,Bvz)

        # To test the functions compute_c1() and compute_c2(), the sum of
        # the first partial derivatives is used as their second argument.
        # These functions return integrals of weighted products and gradients,
        # respectively. Using a sum of first partial derivatives ensures
        # that at least one of the 1D integrands in the sum is not odd:
        # this guarantees that at least one 3D integral (a Kronecker product
        # of 1D integrals over a symmetric domain) is non-zero
        rhs_deriv_vx = reshape(rhs_deriv_vx,(Nvx,1,1,r))
        rhs_deriv_vy = reshape(rhs_deriv_vx,(1,Nvy,1,r))
        rhs_deriv_vz = reshape(rhs_deriv_vx,(1,1,Nvz,r))
        rhs_deriv = rhs_deriv_vx.*rhs_vy.*rhs_vz .+
                    rhs_vx.*rhs_deriv_vy.*rhs_vz .+
                    rhs_vx.*rhs_vy.*rhs_deriv_vz
        dgcoefs = mySplines.sptdm(rhs_deriv,Mvx,Mvy,Mvz)
        dgeval = mySplines.spttm(dgcoefs,Bvx,Bvy,Bvz)

        errors_geval = zeros((r,))
        errors_dgeval = zeros((r,))
        for i = 1:r
            errors_geval[i] = sqrt(trapz((vx_eval,vy_eval,vz_eval),(geval_true[:,:,:,i].-geval[:,:,:,i]).^2))
            norm_geval_true = sqrt(trapz((vx_eval,vy_eval,vz_eval),geval_true[:,:,:,i].^2))
            if norm_geval_true > 0.0
                errors_geval[i] = errors_geval[i]/norm_geval_true
            else
                errors_geval[i] = errors_geval[i]/sqrt(Nvx_eval*Nvy_eval*Nvz_eval)
            end
        
            errors_dgeval[i] = sqrt(trapz((vx_eval,vy_eval,vz_eval),(dgeval_true[:,:,:,i].-dgeval[:,:,:,i]).^2))
            norm_dgeval_true = sqrt(trapz((vx_eval,vy_eval,vz_eval),dgeval_true[:,:,:,i].^2))
            if norm_dgeval_true > 0.0
                errors_dgeval[i] = errors_dgeval[i]/norm_dgeval_true
            else
                errors_dgeval[i] = errors_dgeval[i]/sqrt(Nvx_eval*Nvy_eval*Nvz_eval)
            end
        end
        error_geval = sum(errors_geval)/sqrt(r)
        error_dgeval = sum(errors_dgeval)/sqrt(r)
        @test error_geval <= tolerance
        @test error_dgeval <= tolerance
        #println("error_geval = ",error_geval)
        #println("error_dgeval = ",error_dgeval)

        c0gg = InnerProducts.compute_c0_tenop(gcoefs,gcoefs,GalerkinMatrices)
        error_c0gg = norm(c0gg_true.-c0gg)/norm(c0gg_true)
        @test error_c0gg <= tolerance
        #println("error_c0gg = ",error_c0gg)

        SplinesDLRintegs = mySplines.compute_dynlowrank_integrals(BSplines;advection=("off","off","off"))

        c1gg = InnerProducts.compute_c1_tenop(gcoefs,gcoefs,GalerkinMatrices,SplinesDLRintegs)
        error_c1gg = norm(c1gg)/sqrt(3*r*r)
        @test error_c1gg <= tolerance
        #println("error_c1gg = ",error_c1gg)

        c1gdg = InnerProducts.compute_c1_tenop(gcoefs,dgcoefs,GalerkinMatrices,SplinesDLRintegs)
        error_c1gdg = norm(c1gdg_true.-c1gdg)/norm(c1gdg_true)
        @test error_c1gdg <= tolerance
        #println("error_c1gdg = ",error_c1gdg)

        c2gg = InnerProducts.compute_c2_tenop(gcoefs,gcoefs,GalerkinMatrices,SplinesDLRintegs)
        error_c2gg = norm(c2gg)/sqrt(3*r*r)
        @test error_c2gg <= tolerance
        #println("error_c2gg = ",error_c2gg)

        c2gdg = InnerProducts.compute_c2_tenop(gcoefs,dgcoefs,GalerkinMatrices,SplinesDLRintegs)
        error_c2gdg = norm(c2gdg_true.-c2gdg)/norm(c2gdg_true)
        @test error_c2gdg <= tolerance
        #println("error_c2gdg = ",error_c2gdg)

        advections = [("off","off","off"),("ones","ones","ones"),("zeros","zeros","zeros"),
                      ("ones","zeros","zeros"),("zeros","ones","zeros"),("zeros","zeros","ones"),
                      ("ones","ones","zeros"),("ones","zeros","ones"),("zeros","ones","ones")]
        # Append true values of c1gg, which has two axes, for each advection case along the third axis
        c1ggs_true = zeros((3,r,r,length(advections)))
        c1ggs_true[1,:,:,:] = [zeros((r,r));;;c0gg_true;;;zeros((r,r));;;
                               c0gg_true;;;zeros((r,r));;;zeros((r,r));;;
                               c0gg_true;;;c0gg_true;;;zeros((r,r))]
        c1ggs_true[2,:,:,:] = [zeros((r,r));;;c0gg_true;;;zeros((r,r));;;
                               zeros((r,r));;;c0gg_true;;;zeros((r,r));;;
                               c0gg_true;;;zeros((r,r));;;c0gg_true]
        c1ggs_true[3,:,:,:] = [zeros((r,r));;;c0gg_true;;;zeros((r,r));;;
                               zeros((r,r));;;zeros((r,r));;;c0gg_true;;;
                               zeros((r,r));;;c0gg_true;;;c0gg_true]
        @assert length(advections) == size(c1ggs_true)[end]
        @testset "advection = $(advections[n])" for n = eachindex(advections)
            SplinesDLRintegs = mySplines.compute_dynlowrank_integrals(BSplines;advection=advections[n])
        
            c1gg = InnerProducts.compute_c1_tenop(gcoefs,gcoefs,GalerkinMatrices,SplinesDLRintegs)
            error_c1gg = norm(c1ggs_true[:,:,:,n].-c1gg)/sqrt(3*r*r)
            norm_c1gg_true = norm(c1ggs_true[:,:,:,n])/sqrt(3*r*r)
            if norm_c1gg_true > 0.0
                error_c1gg = error_c1gg/norm_c1gg_true
            end
            @test error_c1gg <= tolerance
            #println("error_c1gg = ",error_c1gg)
        end
    end

    @testset "Landau collision term" begin

        function funcv(vx::Vector{Float64},vy::Vector{Float64},vz::Vector{Float64},gamm::Float64)
            vx = reshape(vx,(length(vx),1,1)); vy = reshape(vy,(1,length(vy),1)); vz = reshape(vz,(1,1,length(vz)))
            fv = 0.5*gamm*(vx.^2 .+ vy.^2 .+ vz.^2)
            return fv
        end
        
        v_min = -1.0; v_max = 1.0
        vx_min = v_min; vx_max = v_max
        vy_min = v_min; vy_max = v_max
        vz_min = v_min; vz_max = v_max
        Nv_knots = 32
        Nvx_knots = Nv_knots
        Nvy_knots = Nv_knots
        Nvz_knots = Nv_knots
        splineorder = 4
        splineorder_vx = splineorder
        splineorder_vy = splineorder
        splineorder_vz = splineorder
        
        boundcondsvx = Nothing()
        boundcondsvy = Nothing()
        boundcondsvz = Nothing()
        BSplines = Initialize.init_bsplines(vx_min,vx_max,Nvx_knots,splineorder_vx,
                                                vy_min,vy_max,Nvy_knots,splineorder_vy,
                                                vz_min,vz_max,Nvz_knots,splineorder_vz,
                                                boundcondsvx,boundcondsvy,boundcondsvz)
        bsplinesvx = BSplines.bsplines_comp1
        bsplinesvy = BSplines.bsplines_comp2
        bsplinesvz = BSplines.bsplines_comp3
        vdomain = Initialize.init_domain_nonperiod(v_min,v_max,v_min,v_max,v_min,v_max,BSplines)
        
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
        
        vx = vdomain.comp1
        vy = vdomain.comp2
        vz = vdomain.comp3
        dvx = vdomain.dcomp1
        dvy = vdomain.dcomp2
        dvz = vdomain.dcomp3
        Lvx = vdomain.Lcomp1
        Lvy = vdomain.Lcomp2
        Lvz = vdomain.Lcomp3
        Nvx = vdomain.Ncomp1
        Nvy = vdomain.Ncomp2
        Nvz = vdomain.Ncomp3
        
        Nv_eval = Nvx
        Nvx_eval = Nv_eval
        Nvy_eval = Nv_eval
        Nvz_eval = Nv_eval
        dvx_eval = Lvx/(Nvx_eval-1)
        dvy_eval = Lvy/(Nvy_eval-1)
        dvz_eval = Lvz/(Nvz_eval-1)
        vx_eval = collect(vx_min:dvx_eval:vx_max)
        vy_eval = collect(vy_min:dvy_eval:vy_max)
        vz_eval = collect(vz_min:dvz_eval:vz_max)
        
        EvaluationMatrices = mySplines.compute_evaluation_matrices(vx_eval,vy_eval,vz_eval,BSplines)
        GalerkinMatrices = mySplines.compute_galerkin_matrices(BSplines)
        GalerkinTensors = mySplines.compute_galerkin_tensors(BSplines)
        
        Bvx = EvaluationMatrices.Bcomp1
        Bvy = EvaluationMatrices.Bcomp2
        Bvz = EvaluationMatrices.Bcomp3
        Mvx = GalerkinMatrices.Mcomp1_00
        Mvy = GalerkinMatrices.Mcomp2_00
        Mvz = GalerkinMatrices.Mcomp3_00
        
        # True values of integrals of C[V_{i},V_{j}](v),
        # for i,j = 1,...,r from v = v_min to v = v_max
        # (Computing using Mathematica)
        mMu = 1.0; mNu = 2.0; mratio = mMu/mNu
        gamms = [0.2,0.3,0.4,0.5]
        r = length(gamms)
        absvSq = reshape(vx_eval,(Nvx_eval,1,1)).^2 .+ reshape(vy_eval,(1,Nvy_eval,1)).^2 .+ reshape(vz_eval,(1,1,Nvz_eval)).^2
        Veval_true = zeros((Nvx_eval,Nvy_eval,Nvz_eval,r))
        collVVVVeval_true = zeros((Nvx_eval,Nvy_eval,Nvz_eval,r,r))
        for j = 1:r
            gammj = gamms[j]
            Veval_true[:,:,:,j] = funcv(vx_eval,vy_eval,vz_eval,gammj)
            for i = 1:r
                gammi = gamms[i]
                collVVVVeval_true[:,:,:,i,j] = gammi*gammj*(0.25*mratio*absvSq.^2 .+ (mratio-1)*absvSq .- 3)
            end
        end
        
        # True values of integrals of V_{i'}(v)*C[V_{i},V_{j}](v),
        # for i',i,j = 1,...,r from v = v_min to v = v_max
        # (Computing using Mathematica)
        integralval = mratio*(4358/315)-(512/15)
        collVVVVproj_true = zeros((r,r,r))
        for k = 1:r
            gammk = gamms[k]
            for j = 1:r
                gammj = gamms[j]
                for i = 1:r
                    gammi = gamms[i]
                    collVVVVproj_true[i,j,k] = 0.5*gammi*gammj*gammk*integralval
                end
            end
        end
        
        Vrhs = zeros((Nvx,Nvy,Nvz,r))
        for i = 1:r
            gammi = gamms[i]
            Vrhs[:,:,:,i] = mySplines.integrate_bsplines_gaussquad((vx,vy,vz)->funcv(vx,vy,vz,gammi),bsplines3,quadpoints3,quadweights3)
        end
        Vcoefs = mySplines.sptdm(Vrhs,Mvx,Mvy,Mvz)
        Veval = mySplines.spttm(Vcoefs,Bvx,Bvy,Bvz)
        collVVVVrhs = InnerProducts.compute_colltermMuChi3_v_tenop(Vcoefs,Vcoefs,Vcoefs,Vcoefs,GalerkinTensors,mMu,mNu)
        collVVVVproj = InnerProducts.compute_colltermMuChi_vproj_tenop(Vcoefs,collVVVVrhs)
        collVVVVcoefs = mySplines.sptdm(reshape(collVVVVrhs,(Nvx,Nvy,Nvz,r*r)),Mvx,Mvy,Mvz)
        collVVVVeval = mySplines.spttm(collVVVVcoefs,Bvx,Bvy,Bvz)
        collVVVVeval = reshape(collVVVVeval,(Nvx_eval,Nvy_eval,Nvz_eval,r,r))
        collVVVVcoefs = reshape(collVVVVcoefs,(Nvx,Nvy,Nvz,r,r))
        
        errors_Veval = zeros((r,))
        errors_collVVVVeval = zeros((r,r))
        for i = 1:r
                errors_Veval[i] = sqrt(trapz((vx_eval,vy_eval,vz_eval),(Veval_true[:,:,:,i].-Veval[:,:,:,i]).^2))
                norm_Veval_true = sqrt(trapz((vx_eval,vy_eval,vz_eval),Veval_true[:,:,:,i].^2))
                if norm_Veval_true > 0.0
                    errors_Veval[i] = errors_Veval[i]/norm_Veval_true
                else
                    errors_Veval[i] = errors_Veval[i]/sqrt(Nvx_eval*Nvy_eval*Nvz_eval)
                end
            for j = 1:r
                errors_collVVVVeval[i,j] = sqrt(trapz((vx_eval,vy_eval,vz_eval),(collVVVVeval_true[:,:,:,i,j].-collVVVVeval[:,:,:,i,j]).^2))
                norm_collVVVVeval_true = sqrt(trapz((vx_eval,vy_eval,vz_eval),collVVVVeval_true[:,:,:,i,j].^2))
                if norm_Veval_true > 0.0
                    errors_collVVVVeval[i,j] = errors_collVVVVeval[i,j]/norm_collVVVVeval_true
                else
                    errors_collVVVVeval[i,j] = errors_collVVVVeval[i,j]/sqrt(Nvx_eval*Nvy_eval*Nvz_eval)
                end
            end
        end
        error_Veval = sum(errors_Veval)/sqrt(r)
        @test error_Veval <= tolerance
        #println("error_Veval = ",error_Veval)
        
        error_collVVVVeval = sum(errors_collVVVVeval)/sqrt(r*r)
        @test error_collVVVVeval <= tolerance
        #println("error_collVVVVeval = ",error_collVVVVeval)
        
        error_collVVVVproj = norm(collVVVVproj_true.-collVVVVproj)/norm(collVVVVproj_true)
        @test error_collVVVVproj <= tolerance
        #println("error_collVVVVproj = ",error_collVVVVproj)

    end
end