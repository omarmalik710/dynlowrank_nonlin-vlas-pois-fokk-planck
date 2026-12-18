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

# 3D counterpart of runtests_bsplines1D: inner products e0 = <u,w>, e1 = <u,v w> and e2 = <u,grad(w)> for Hermite polynomials and
# gaussians, and the collision term CVV = C[V,V] and its projection e5 = <V,C[V,V]> (eq:colltermL) for quadratic functions V
runtests_bsplines3D(;tolerance=1e-4::Float64) = @testset verbose = true "[3D] TESTS FOR B-SPLINES BASIS" begin

    @testset "Integrals with Hermite polynomials" begin

        vh = variable(Polynomial{Rational{Int}})
        # Hermite polynomial H_l(v) and its derivative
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
        Mvx = GalerkinMatrices.Mcomp1
        Mvy = GalerkinMatrices.Mcomp2
        Mvz = GalerkinMatrices.Mcomp3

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
        e0HH_true = zeros((r,r))
        e1HdH_true = zeros((3,r,r))
        e2HdH_true = zeros((3,r,r))
        weight = SpecialPolynomials.basis(Hermite,1)/2 # v
        for i = 1:r
            polyi = SpecialPolynomials.basis(Hermite,i-1) # H_{i-1}(v)
            for j = 1:r
                polyj = SpecialPolynomials.basis(Hermite,j-1) # H_{j-1}(v)
                dpolyj = Polynomials.derivative(polyj)
                d2polyj = Polynomials.derivative(dpolyj)
            
                # 1D integrals
                e0HH_1D = Polynomials.integrate(polyi*polyj,v_min,v_max)
                e1HdH_1D = Polynomials.integrate(polyi*weight*dpolyj,v_min,v_max)
                e2HdH_1D = Polynomials.integrate(polyi*d2polyj,v_min,v_max)
            
                # 3D integrals as products of 1D integrals
                e0HH_true[i,j] = e0HH_1D*e0HH_1D*e0HH_1D
                e1HdH_true[1,i,j] = e1HdH_1D*e0HH_1D*e0HH_1D
                e1HdH_true[2,i,j] = e0HH_1D*e1HdH_1D*e0HH_1D
                e1HdH_true[3,i,j] = e0HH_1D*e0HH_1D*e1HdH_1D
                e2HdH_true[1,i,j] = e2HdH_1D*e0HH_1D*e0HH_1D
                e2HdH_true[2,i,j] = e0HH_1D*e2HdH_1D*e0HH_1D
                e2HdH_true[3,i,j] = e0HH_1D*e0HH_1D*e2HdH_1D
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

        # To test the functions compute_e1() and compute_e2(), the sum of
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

        e0HH = InnerProducts.compute_e0_tenop(Hcoefs,Hcoefs,GalerkinMatrices)
        error_e0HH = norm(e0HH_true.-e0HH)/norm(e0HH_true)
        @test error_e0HH <= tolerance
        #println("error_e0HH = ",error_e0HH)

        SplinesDLRintegs = mySplines.compute_dynlowrank_integrals(BSplines;advection=("off","off","off"))

        e1HH = InnerProducts.compute_e1_tenop(Hcoefs,Hcoefs,GalerkinMatrices,SplinesDLRintegs)
        error_e1HH = norm(e1HH)/sqrt(3*r*r)
        @test error_e1HH <= tolerance
        #println("error_e1HH = ",error_e1HH)

        e1HdH = InnerProducts.compute_e1_tenop(Hcoefs,dHcoefs,GalerkinMatrices,SplinesDLRintegs)
        error_e1HdH = norm(e1HdH_true.-e1HdH)/norm(e1HdH_true)
        @test error_e1HdH <= tolerance
        #println("error_e1HdH = ",error_e1HdH)

        e2HH = InnerProducts.compute_e2_tenop(Hcoefs,Hcoefs,GalerkinMatrices,SplinesDLRintegs)
        error_e2HH = norm(e2HH)/sqrt(3*r*r)
        @test error_e2HH <= tolerance
        #println("error_e2HH = ",error_e2HH)

        e2HdH = InnerProducts.compute_e2_tenop(Hcoefs,dHcoefs,GalerkinMatrices,SplinesDLRintegs)
        error_e2HdH = norm(e2HdH_true.-e2HdH)/norm(e2HdH_true)
        @test error_e2HdH <= tolerance
        #println("error_e2HdH = ",error_e2HdH)

        advections = [("off","off","off"),("ones","ones","ones"),("zeros","zeros","zeros"),
                      ("ones","zeros","zeros"),("zeros","ones","zeros"),("zeros","zeros","ones"),
                      ("ones","ones","zeros"),("ones","zeros","ones"),("zeros","ones","ones")]
        # Append true values of e1HH, which has two axes, for each advection case along the third axis
        e1HHs_true = zeros((3,r,r,length(advections)))
        e1HHs_true[1,:,:,:] = [zeros((r,r));;;e0HH_true;;;zeros((r,r));;;
                               e0HH_true;;;zeros((r,r));;;zeros((r,r));;;
                               e0HH_true;;;e0HH_true;;;zeros((r,r))]
        e1HHs_true[2,:,:,:] = [zeros((r,r));;;e0HH_true;;;zeros((r,r));;;
                               zeros((r,r));;;e0HH_true;;;zeros((r,r));;;
                               e0HH_true;;;zeros((r,r));;;e0HH_true]
        e1HHs_true[3,:,:,:] = [zeros((r,r));;;e0HH_true;;;zeros((r,r));;;
                               zeros((r,r));;;zeros((r,r));;;e0HH_true;;;
                               zeros((r,r));;;e0HH_true;;;e0HH_true]
        @assert length(advections) == size(e1HHs_true)[end]
        @testset "advection = $(advections[n])" for n = eachindex(advections)
            SplinesDLRintegs = mySplines.compute_dynlowrank_integrals(BSplines;advection=advections[n])
        
            e1HH = InnerProducts.compute_e1_tenop(Hcoefs,Hcoefs,GalerkinMatrices,SplinesDLRintegs)
            error_e1HH = norm(e1HHs_true[:,:,:,n].-e1HH)/sqrt(3*r*r)
            norm_e1HH_true = norm(e1HHs_true[:,:,:,n])/sqrt(3*r*r)
            if norm_e1HH_true > 0.0
                error_e1HH = error_e1HH/norm_e1HH_true
            end
            @test error_e1HH <= tolerance
            #println("error_e1HH = ",error_e1HH)
        end
    end
    
    @testset "Integrals with gaussians" begin

        # Gaussian sqrt(gamm/pi)*exp(-gamm*v^2) and its derivative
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
        Mvx = GalerkinMatrices.Mcomp1
        Mvy = GalerkinMatrices.Mcomp2
        Mvz = GalerkinMatrices.Mcomp3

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
        e0gg_true = zeros((r,r))
        e1gdg_true = zeros((3,r,r))
        e2gdg_true = zeros((3,r,r))
        for i = 1:r
            gammi = gamms[i]
            for j = 1:r
                gammj = gamms[j]
            
                # 1D integrals
                e0gg_1D = sqrt(gammi*gammj/((gammi+gammj)*pi))
                e1gdg_1D = -sqrt(gammi/pi)*(gammj/(gammi+gammj))^(1.5)
                e2gdg_1D = -(2/sqrt(pi))*((gammi*gammj)/(gammi+gammj))^(1.5)
            
                # 3D integrals as products of 1D integrals
                e0gg_true[i,j] = e0gg_1D*e0gg_1D*e0gg_1D
                e1gdg_true[1,i,j] = e1gdg_1D*e0gg_1D*e0gg_1D
                e1gdg_true[2,i,j] = e0gg_1D*e1gdg_1D*e0gg_1D
                e1gdg_true[3,i,j] = e0gg_1D*e0gg_1D*e1gdg_1D
                e2gdg_true[1,i,j] = e2gdg_1D*e0gg_1D*e0gg_1D
                e2gdg_true[2,i,j] = e0gg_1D*e2gdg_1D*e0gg_1D
                e2gdg_true[3,i,j] = e0gg_1D*e0gg_1D*e2gdg_1D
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

        # To test the functions compute_e1() and compute_e2(), the sum of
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

        e0gg = InnerProducts.compute_e0_tenop(gcoefs,gcoefs,GalerkinMatrices)
        error_e0gg = norm(e0gg_true.-e0gg)/norm(e0gg_true)
        @test error_e0gg <= tolerance
        #println("error_e0gg = ",error_e0gg)

        SplinesDLRintegs = mySplines.compute_dynlowrank_integrals(BSplines;advection=("off","off","off"))

        e1gg = InnerProducts.compute_e1_tenop(gcoefs,gcoefs,GalerkinMatrices,SplinesDLRintegs)
        error_e1gg = norm(e1gg)/sqrt(3*r*r)
        @test error_e1gg <= tolerance
        #println("error_e1gg = ",error_e1gg)

        e1gdg = InnerProducts.compute_e1_tenop(gcoefs,dgcoefs,GalerkinMatrices,SplinesDLRintegs)
        error_e1gdg = norm(e1gdg_true.-e1gdg)/norm(e1gdg_true)
        @test error_e1gdg <= tolerance
        #println("error_e1gdg = ",error_e1gdg)

        e2gg = InnerProducts.compute_e2_tenop(gcoefs,gcoefs,GalerkinMatrices,SplinesDLRintegs)
        error_e2gg = norm(e2gg)/sqrt(3*r*r)
        @test error_e2gg <= tolerance
        #println("error_e2gg = ",error_e2gg)

        e2gdg = InnerProducts.compute_e2_tenop(gcoefs,dgcoefs,GalerkinMatrices,SplinesDLRintegs)
        error_e2gdg = norm(e2gdg_true.-e2gdg)/norm(e2gdg_true)
        @test error_e2gdg <= tolerance
        #println("error_e2gdg = ",error_e2gdg)

        advections = [("off","off","off"),("ones","ones","ones"),("zeros","zeros","zeros"),
                      ("ones","zeros","zeros"),("zeros","ones","zeros"),("zeros","zeros","ones"),
                      ("ones","ones","zeros"),("ones","zeros","ones"),("zeros","ones","ones")]
        # Append true values of e1gg, which has two axes, for each advection case along the third axis
        e1ggs_true = zeros((3,r,r,length(advections)))
        e1ggs_true[1,:,:,:] = [zeros((r,r));;;e0gg_true;;;zeros((r,r));;;
                               e0gg_true;;;zeros((r,r));;;zeros((r,r));;;
                               e0gg_true;;;e0gg_true;;;zeros((r,r))]
        e1ggs_true[2,:,:,:] = [zeros((r,r));;;e0gg_true;;;zeros((r,r));;;
                               zeros((r,r));;;e0gg_true;;;zeros((r,r));;;
                               e0gg_true;;;zeros((r,r));;;e0gg_true]
        e1ggs_true[3,:,:,:] = [zeros((r,r));;;e0gg_true;;;zeros((r,r));;;
                               zeros((r,r));;;zeros((r,r));;;e0gg_true;;;
                               zeros((r,r));;;e0gg_true;;;e0gg_true]
        @assert length(advections) == size(e1ggs_true)[end]
        @testset "advection = $(advections[n])" for n = eachindex(advections)
            SplinesDLRintegs = mySplines.compute_dynlowrank_integrals(BSplines;advection=advections[n])
        
            e1gg = InnerProducts.compute_e1_tenop(gcoefs,gcoefs,GalerkinMatrices,SplinesDLRintegs)
            error_e1gg = norm(e1ggs_true[:,:,:,n].-e1gg)/sqrt(3*r*r)
            norm_e1gg_true = norm(e1ggs_true[:,:,:,n])/sqrt(3*r*r)
            if norm_e1gg_true > 0.0
                error_e1gg = error_e1gg/norm_e1gg_true
            end
            @test error_e1gg <= tolerance
            #println("error_e1gg = ",error_e1gg)
        end
    end

    @testset "Landau collision term" begin

        # gamm*|v|^2/2 on the tensor grid (vx,vy,vz)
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
        Mvx = GalerkinMatrices.Mcomp1
        Mvy = GalerkinMatrices.Mcomp2
        Mvz = GalerkinMatrices.Mcomp3
        
        # The collision term is tested with f = V_{i}, phi = psi = V_{j}, where V_{i}(v) = gamm_{i}*|v|^2/2.
        # Its weak form for a test function w(v) is
        #   int( -V_{i}*grad(w).grad(V_{j}) + grad(w).(Hess(V_{j})*grad(V_{i})) ) dv = int( grad(w).F_{i,j} ) dv
        # with the flux F_{i,j}(v) = gamm_{i}*gamm_{j}*(1 - |v|^2/2)*v.
        gamms = [0.2,0.3,0.4,0.5]
        r = length(gamms)
        Veval_true = zeros((Nvx_eval,Nvy_eval,Nvz_eval,r))
        for j = 1:r
            Veval_true[:,:,:,j] = funcv(vx_eval,vy_eval,vz_eval,gamms[j])
        end

        # True values for w = B-spline that vanishes on the boundary (integration by parts):
        # int( -w*div(F_{i,j}) ) dv, with div(F_{i,j}) = gamm_{i}*gamm_{j}*(3 - 5*|v|^2/2)
        minusdivF(vx::Vector{Float64},vy::Vector{Float64},vz::Vector{Float64}) = funcv(vx,vy,vz,5.0) .- 3.0
        minusdivFrhs = mySplines.integrate_bsplines_gaussquad(minusdivF,bsplines3,quadpoints3,quadweights3)

        # True values for w = V_{k}, with int(|v|^2) = 8 and int(|v|^4) = 152/15 on [-1,1]^3:
        # gamm_{i}*gamm_{j}*gamm_{k}*( int(|v|^2) - int(|v|^4)/2 )
        e5_true = zeros((r,r,r))
        for j = 1:r, i = 1:r, k = 1:r
            e5_true[k,i,j] = gamms[i]*gamms[j]*gamms[k]*44/15
        end

        Vrhs = zeros((Nvx,Nvy,Nvz,r))
        for i = 1:r
            gammi = gamms[i]
            Vrhs[:,:,:,i] = mySplines.integrate_bsplines_gaussquad((vx,vy,vz)->funcv(vx,vy,vz,gammi),bsplines3,quadpoints3,quadweights3)
        end
        Vcoefs = mySplines.sptdm(Vrhs,Mvx,Mvy,Mvz)
        Veval = mySplines.spttm(Vcoefs,Bvx,Bvy,Bvz)
        CVV = InnerProducts.compute_CVV_tenop(Vcoefs,Vcoefs,Vcoefs,GalerkinTensors)
        e5 = InnerProducts.compute_e5_tenop(Vcoefs,CVV)
        e5_direct = InnerProducts.compute_e5_tenop(Vcoefs,Vcoefs,Vcoefs,GalerkinTensors)

        errors_Veval = zeros((r,))
        errors_CVV = zeros((r,r))
        for i = 1:r
                errors_Veval[i] = sqrt(trapz((vx_eval,vy_eval,vz_eval),(Veval_true[:,:,:,i].-Veval[:,:,:,i]).^2))
                norm_Veval_true = sqrt(trapz((vx_eval,vy_eval,vz_eval),Veval_true[:,:,:,i].^2))
                if norm_Veval_true > 0.0
                    errors_Veval[i] = errors_Veval[i]/norm_Veval_true
                else
                    errors_Veval[i] = errors_Veval[i]/sqrt(Nvx_eval*Nvy_eval*Nvz_eval)
                end
            for j = 1:r
                interior_true = gamms[i]*gamms[j]*minusdivFrhs[2:end-1,2:end-1,2:end-1]
                errors_CVV[i,j] = norm(CVV[2:end-1,2:end-1,2:end-1,i,j].-interior_true)/norm(interior_true)
            end
        end
        error_Veval = sum(errors_Veval)/sqrt(r)
        @test error_Veval <= tolerance
        #println("error_Veval = ",error_Veval)
        
        error_CVV = sum(errors_CVV)/sqrt(r*r)
        @test error_CVV <= tolerance
        #println("error_CVV = ",error_CVV)
        
        error_e5 = norm(e5_true.-e5)/norm(e5_true)
        @test error_e5 <= tolerance
        #println("error_e5 = ",error_e5)

        error_e5_direct = norm(e5_true.-e5_direct)/norm(e5_true)
        @test error_e5_direct <= tolerance
        #println("error_e5_direct = ",error_e5_direct)

    end
end