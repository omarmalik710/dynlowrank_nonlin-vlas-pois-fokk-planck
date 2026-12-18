module TwoParticle
    using ..LinearAlgebra
    using ..TensorToolbox
    using ..TensorOperations
    using ..FFTW
    using ..Structs
    using ..Fourier
    using ..mySplines
    using ..InnerProducts
    using ..HelperFuncs
    using ..Coefficients
    using ..InhomoDirichlet
    using ..Initialize

    ### f update, 1D and 3D ###
        # One time step dt of the fixed-rank BUG integrator in 1D1V without collision term (bases not augmented). Returns f at the new time.
        # Splitting into K-, L- and S-steps: the K- and L-steps start from f and are independent of each other; the S-step uses the new bases
        # with the initial value S(t0) = M S⁰ Nᵀ, where M = <X̂,X⁰>, N = <V̂,V⁰> (eq:Sstep)
        function updatef_BUG_fixedrank(f::Structs.fSVD1D,FourierCoefsGradient_x::Fourier.FourierCoefsGrad1D,FourierCoefsPoisson_x::Fourier.FourierCoefsPoiss1D,
                                       GalerkinMatrices_v::mySplines.GalerkinMatrices1D,SplinesDLRintegs_v::mySplines.DynamicalLowRankIntegrals1D,
                                       integrator::Function,dt::Float64;advection_v="off"::String)

            (CoefsXupdate,CoefsVupdate) = compute_coefficients_XVupdate(f,FourierCoefsGradient_x,FourierCoefsPoisson_x,SplinesDLRintegs_v;advection_v=advection_v)
            XupdateOutputs = updateX_fixedrank(f,FourierCoefsGradient_x,CoefsXupdate,integrator,dt)
            (Xnew,M) = (XupdateOutputs.U,XupdateOutputs.M)
            VupdateOutputs = updateV_fixedrank(f,GalerkinMatrices_v,SplinesDLRintegs_v,CoefsVupdate,integrator,dt)
            (Vcoefsnew,N) = (VupdateOutputs.U,VupdateOutputs.M)

            fnew = deepcopy(f)
            fnew.X = Xnew
            fnew.Vcoefs = Vcoefsnew
            fnew.S = M*f.S*N'
            CoefsSupdate = compute_coefficients_Supdate(fnew,FourierCoefsGradient_x,FourierCoefsPoisson_x,SplinesDLRintegs_v;advection_v=advection_v)
            Snew = updateS(fnew,CoefsSupdate,integrator,dt)
            fnew.S = Snew

            return fnew
        end

        # One time step dt of the fixed-rank BUG integrator in 3D3V, written into fnew. As updatef_BUG_adaptrank!, but the bases are not augmented
        # with the old ones (eq:thinQR with r instead of 2r columns) and the rank is not truncated
        function updatef_BUG_fixedrank!(fnew::Structs.fSVD3D,f::Structs.fSVD3D,FourierCoefsGradient_x::Fourier.FourierCoefsGrad3D,FourierCoefsPoisson_x::Fourier.FourierCoefsPoiss3D,
                                        GalerkinMatrices_v::mySplines.GalerkinMatrices3D,BoundaryTensorsPhi::InhomoDirichlet.BoundaryTensors3D,BoundaryTensorsPsi::InhomoDirichlet.BoundaryTensors3D,
                                        GalerkinTensors_v::mySplines.GalerkinTensors3D,SplinesDLRintegs_v::mySplines.DynamicalLowRankIntegrals3D, ConjGradParams_XVupdate::mySplines.ConjugateGradientParameters,
                                        ConjGradParams_Supdate::mySplines.ConjugateGradientParameters,integrator::Function,dt::Float64,knudsInv::Float64;
                                        advection_v=("off","off","off")::NTuple{3,String})

            (CoefsXupdate,CoefsVupdate) = compute_coefficients_XVupdate(f,FourierCoefsGradient_x,FourierCoefsPoisson_x,GalerkinMatrices_v,BoundaryTensorsPhi,BoundaryTensorsPsi,GalerkinTensors_v,SplinesDLRintegs_v,ConjGradParams_XVupdate;advection_v=advection_v)
            XupdateOutputs = updateX_fixedrank(f,FourierCoefsGradient_x,CoefsXupdate,integrator,dt,knudsInv)
            (Xnew,M) = (XupdateOutputs.U,XupdateOutputs.M)
            VupdateOutputs = updateV_fixedrank(f,GalerkinMatrices_v,SplinesDLRintegs_v,CoefsVupdate,integrator,dt,knudsInv)
            (Vcoefsnew,N) = (VupdateOutputs.U,VupdateOutputs.M)

            # Basis and initial value S(t0) = M S⁰ Nᵀ of the S-step
            fnew.X = Xnew
            fnew.Vcoefs = Vcoefsnew
            fnew.S = M*f.S*N'
            CoefsSupdate = compute_coefficients_Supdate(fnew,FourierCoefsGradient_x,FourierCoefsPoisson_x,GalerkinMatrices_v,BoundaryTensorsPhi,BoundaryTensorsPsi,GalerkinTensors_v,SplinesDLRintegs_v,ConjGradParams_Supdate;advection_v=advection_v)
            Snew = updateS(fnew,CoefsSupdate,integrator,dt,knudsInv)
            fnew.S = Snew
        end

        # One time step dt of the rank-adaptive BUG integrator for the VPFP equation (sec:BUG_general, sec:BUG_VPFP), written into fnew.
        # Splitting into K-, L- and S-steps: the K- and L-steps start from f and are independent of each other; the S-step uses the new bases
        # with the initial value S(t0) = M S⁰ Nᵀ, where M = <X̂,X⁰>, N = <V̂,V⁰> (eq:Sstep).
        # Finally, the rank 2r of the augmented bases is truncated with the tolerance tol_rank. knudsInv is 4π/Kn (see README).
        # All coefficients of a step (E, e1,...,e6, g1, g2, g3) are evaluated once with the initial value of the step and kept fixed during
        # the time integration, whereas E, e4, g1, g2, g3 in the paper depend on the current K, L or S
        function updatef_BUG_adaptrank!(fnew::Structs.fSVD3D,f::Structs.fSVD3D,FourierCoefsGradient_x::Fourier.FourierCoefsGrad3D,FourierCoefsPoisson_x::Fourier.FourierCoefsPoiss3D,
                                        GalerkinMatrices_v::mySplines.GalerkinMatrices3D,BoundaryTensorsPhi::InhomoDirichlet.BoundaryTensors3D,BoundaryTensorsPsi::InhomoDirichlet.BoundaryTensors3D,
                                        GalerkinTensors_v::mySplines.GalerkinTensors3D,SplinesDLRintegs_v::mySplines.DynamicalLowRankIntegrals3D, ConjGradParams_XVupdate::mySplines.ConjugateGradientParameters,
                                        ConjGradParams_Supdate::mySplines.ConjugateGradientParameters,integrator::Function,dt::Float64,knudsInv::Float64,tol_rank::Float64)

            (CoefsXupdate,CoefsVupdate) = compute_coefficients_XVupdate(f,FourierCoefsGradient_x,FourierCoefsPoisson_x,GalerkinMatrices_v,BoundaryTensorsPhi,BoundaryTensorsPsi,GalerkinTensors_v,SplinesDLRintegs_v,ConjGradParams_XVupdate)
            XupdateOutputs = updateX_adaptrank(f,FourierCoefsGradient_x,CoefsXupdate,integrator,dt,knudsInv)
            (Xnew,M) = (XupdateOutputs.U,XupdateOutputs.M)
            VupdateOutputs = updateV_adaptrank(f,GalerkinMatrices_v,SplinesDLRintegs_v,CoefsVupdate,integrator,dt,knudsInv)
            (Vcoefsnew,N) = (VupdateOutputs.U,VupdateOutputs.M)

            # Basis and initial value S(t0) = M S⁰ Nᵀ of the S-step
            fnew.X = Xnew
            fnew.Vcoefs = Vcoefsnew
            fnew.S = M*f.S*N'

            # Re-initialize values of Rosenbluth potentials and initial
            # values for the velocity-space Poisson equations with new rank
            Initialize.reinit_rosbluth!(fnew)
            (Nvx,Nvy,Nvz,rnew) = size(Vcoefsnew)
            ConjGradParams_Supdate.phicoefs_init = zeros((Nvx-2,Nvy-2,Nvz-2,rnew))
            ConjGradParams_Supdate.psicoefs_init = zeros((Nvx-2,Nvy-2,Nvz-2,rnew))

            CoefsSupdate = compute_coefficients_Supdate(fnew,FourierCoefsGradient_x,FourierCoefsPoisson_x,GalerkinMatrices_v,BoundaryTensorsPhi,BoundaryTensorsPsi,GalerkinTensors_v,SplinesDLRintegs_v,ConjGradParams_Supdate)
            Snew = updateS(fnew,CoefsSupdate,integrator,dt,knudsInv)
            fnew.S = Snew

            truncate_singular_values!(fnew,tol_rank)
            rtrunc = fnew.r
            ConjGradParams_XVupdate.phicoefs_init = zeros((Nvx-2,Nvy-2,Nvz-2,rtrunc))
            ConjGradParams_XVupdate.psicoefs_init = zeros((Nvx-2,Nvy-2,Nvz-2,rtrunc))
        end

    ### Compute coefficients, 1D and 3D ###
        # Coefficients of the K- and L-steps in 1D1V: e1, e2, E and e3, e4 (eq:K-equations, eq:L-equations)
        function compute_coefficients_XVupdate(f::Structs.fSVD1D,FourierCoefsGradient_x::Fourier.FourierCoefsGrad1D,
                                               FourierCoefsPoisson_x::Fourier.FourierCoefsPoiss1D,SplinesDLRintegs_v::mySplines.DynamicalLowRankIntegrals1D;
                                               advection_v="off"::String)

            X = f.X; Vcoefs = f.Vcoefs

            e1 = InnerProducts.compute_e1(Vcoefs,Vcoefs,SplinesDLRintegs_v)
            e2 = InnerProducts.compute_e2(Vcoefs,Vcoefs,SplinesDLRintegs_v)
            e3 = InnerProducts.compute_e3(X,X,FourierCoefsGradient_x)

            E = Coefficients.compute_E(f,SplinesDLRintegs_v,FourierCoefsPoisson_x;advection=advection_v)
            e4 = InnerProducts.compute_e4(X,X,E)
            E = dropdims(E,dims=2) # size (Nx,)
            e4 = dropdims(e4,dims=3) # size (r,r)

            CoefsXupdate = Structs.CoefficientsXupdate1D(e1,e2,E)
            CoefsVupdate = Structs.CoefficientsVupdate1D(e3,e4)
            return (CoefsXupdate,CoefsVupdate)
        end

        # Coefficients of the K- and L-steps in 3D3V, where the Rosenbluth potentials are written into f.phicoefs and f.psicoefs
        function compute_coefficients_XVupdate(f::Structs.fSVD3D,FourierCoefsGradient_x::Fourier.FourierCoefsGrad3D,FourierCoefsPoisson_x::Fourier.FourierCoefsPoiss3D,
                                               GalerkinMatrices_v::mySplines.GalerkinMatrices3D,BoundaryTensorsPhi::InhomoDirichlet.BoundaryTensors3D_Rosbluth,BoundaryTensorsPsi::InhomoDirichlet.BoundaryTensors3D_Rosbluth,
                                               GalerkinTensors_v::mySplines.GalerkinTensors3D,SplinesDLRintegs_v::mySplines.DynamicalLowRankIntegrals3D,ConjGradParams_v::mySplines.ConjugateGradientParameters;
                                               advection_v=("off","off","off")::NTuple{3,String})

            phicoefs = f.phicoefs; psicoefs = f.psicoefs
            (CoefsXupdate,CoefsVupdate) = compute_coefficients_XVupdate(f,phicoefs,psicoefs,FourierCoefsGradient_x,FourierCoefsPoisson_x,GalerkinMatrices_v,BoundaryTensorsPhi,BoundaryTensorsPsi,GalerkinTensors_v,SplinesDLRintegs_v,ConjGradParams_v;advection_v=advection_v)

            return (CoefsXupdate,CoefsVupdate)
        end

        # Coefficients of the K-step (e1, e2, E, g1; eq:K-equations) and of the L-step (e3, e4, g2; eq:L-equations) in 3D3V. The Rosenbluth potentials of
        # all V_{i2} are computed first and overwrite phicoefs and psicoefs; they give CVV = C[V,V], which both steps share. The terms are
        #   e5 = <V,C[V,V]>, e6 = <X,XX>, g1 = Σ K K e5, g2 = Σ e6 C[L,L]
        function compute_coefficients_XVupdate(f::Structs.fSVD3D,phicoefs::Structs.RosbluthCoefs,psicoefs::Structs.RosbluthCoefs,
                                               FourierCoefsGradient_x::Fourier.FourierCoefsGrad3D,FourierCoefsPoisson_x::Fourier.FourierCoefsPoiss3D,
                                               GalerkinMatrices_v::mySplines.GalerkinMatrices3D,BoundaryTensorsPhi::InhomoDirichlet.BoundaryTensors3D,BoundaryTensorsPsi::InhomoDirichlet.BoundaryTensors3D,
                                               GalerkinTensors_v::mySplines.GalerkinTensors3D,SplinesDLRintegs_v::mySplines.DynamicalLowRankIntegrals3D,ConjGradParams_v::mySplines.ConjugateGradientParameters;
                                               advection_v=("off","off","off")::NTuple{3,String})

            X = f.X; Vcoefs = f.Vcoefs; S = f.S
            (Nx,Ny,Nz,r) = size(X)
            (Nvx,Nvy,Nvz,_) = size(Vcoefs)

            e1 = InnerProducts.compute_e1_tenop(Vcoefs,Vcoefs,GalerkinMatrices_v,SplinesDLRintegs_v)
            e2 = InnerProducts.compute_e2_tenop(Vcoefs,Vcoefs,GalerkinMatrices_v,SplinesDLRintegs_v)
            e3 = InnerProducts.compute_e3_tenop(X,X,FourierCoefsGradient_x)

            E = Coefficients.compute_E_tenop(f,SplinesDLRintegs_v,FourierCoefsPoisson_x;advection=advection_v)
            e4 = InnerProducts.compute_e4_tenop(X,X,E)
            E = dropdims(E,dims=5) # size (3,Nx,Ny,Nz)
            e4 = dropdims(e4,dims=4) # size (3,r,r)

            Vcoefs_in = Vcoefs
            e6 = InnerProducts.compute_e6_tenop(X,X,X)
            compute_rosenbluth_potentials_poiss_zeroinit!(phicoefs,psicoefs,Vcoefs,BoundaryTensorsPhi,BoundaryTensorsPsi,GalerkinMatrices_v,ConjGradParams_v)
            CVV = InnerProducts.compute_CVV_tenop(Vcoefs_in,phicoefs,psicoefs,GalerkinTensors_v)
            e5 = InnerProducts.compute_e5_tenop(Vcoefs_in,CVV)
            g1 = Coefficients.compute_g1_tenop(X,X,e5,S,S)
            g2 = Coefficients.compute_g2_tenop(CVV,e6,S,S)

            CoefsXupdate = Structs.CoefficientsXupdate3D(e1,e2,E,g1)
            CoefsVupdate = Structs.CoefficientsVupdate3D(e3,e4,g2)
            return (CoefsXupdate,CoefsVupdate)
        end

        # Coefficients e1, e2, e3, e4 of the S-step in 1D1V (eq:S-equations)
        function compute_coefficients_Supdate(f::Structs.fSVD1D,FourierCoefsGradient_x::Fourier.FourierCoefsGrad1D,
                                              FourierCoefsPoisson_x::Fourier.FourierCoefsPoiss1D,SplinesDLRintegs_v::mySplines.DynamicalLowRankIntegrals1D;
                                              advection_v="off"::String)
            X = f.X; Vcoefs = f.Vcoefs

            e1 = InnerProducts.compute_e1(Vcoefs,Vcoefs,SplinesDLRintegs_v)
            e2 = InnerProducts.compute_e2(Vcoefs,Vcoefs,SplinesDLRintegs_v)
            e3 = InnerProducts.compute_e3(X,X,FourierCoefsGradient_x)

            E = Coefficients.compute_E(f,SplinesDLRintegs_v,FourierCoefsPoisson_x;advection=advection_v)
            e4 = dropdims(InnerProducts.compute_e4(X,X,E),dims=3) # size (r,r)

            CoefsSupdate = Structs.CoefficientsSupdate1D(e1,e2,e3,e4)
            return CoefsSupdate
        end

        # Coefficients of the S-step in 3D3V, where the Rosenbluth potentials are written into f.phicoefs and f.psicoefs
        function compute_coefficients_Supdate(f::Structs.fSVD3D,FourierCoefsGradient_x::Fourier.FourierCoefsGrad3D,FourierCoefsPoisson_x::Fourier.FourierCoefsPoiss3D,
                                              GalerkinMatrices_v::mySplines.GalerkinMatrices3D,BoundaryTensorsPhi::InhomoDirichlet.BoundaryTensors3D_Rosbluth,BoundaryTensorsPsi::InhomoDirichlet.BoundaryTensors3D_Rosbluth,
                                              GalerkinTensors_v::mySplines.GalerkinTensors3D,SplinesDLRintegs_v::mySplines.DynamicalLowRankIntegrals3D,
                                              ConjGradParams_v::mySplines.ConjugateGradientParameters;advection_v=("off","off","off")::NTuple{3,String})

            phicoefs = f.phicoefs; psicoefs = f.psicoefs
            CoefsSupdate = compute_coefficients_Supdate(f,phicoefs,psicoefs,FourierCoefsGradient_x,FourierCoefsPoisson_x,GalerkinMatrices_v,BoundaryTensorsPhi,BoundaryTensorsPsi,GalerkinTensors_v,SplinesDLRintegs_v,ConjGradParams_v;advection_v=advection_v)

            return CoefsSupdate
        end

        # Coefficients e1, e2, e3, e4, g3 of the S-step in 3D3V (eq:S-equations) for f with the bases X̂, V̂ and the initial value of the S-step. The
        # Rosenbluth potentials overwrite phicoefs and psicoefs. Here, e5 = <V,C[V,V]> is computed directly, since CVV itself is not needed
        function compute_coefficients_Supdate(f::Structs.fSVD3D,phicoefs::Structs.RosbluthCoefs,psicoefs::Structs.RosbluthCoefs,
                                              FourierCoefsGradient_x::Fourier.FourierCoefsGrad3D,FourierCoefsPoisson_x::Fourier.FourierCoefsPoiss3D,
                                              GalerkinMatrices_v::mySplines.GalerkinMatrices3D,BoundaryTensorsPhi::InhomoDirichlet.BoundaryTensors3D,BoundaryTensorsPsi::InhomoDirichlet.BoundaryTensors3D,
                                              GalerkinTensors_v::mySplines.GalerkinTensors3D,SplinesDLRintegs_v::mySplines.DynamicalLowRankIntegrals3D,
                                              ConjGradParams_v::mySplines.ConjugateGradientParameters,;advection_v=("off","off","off")::NTuple{3,String})
            X = f.X; Vcoefs = f.Vcoefs; S = f.S

            e1 = InnerProducts.compute_e1_tenop(Vcoefs,Vcoefs,GalerkinMatrices_v,SplinesDLRintegs_v)
            e2 = InnerProducts.compute_e2_tenop(Vcoefs,Vcoefs,GalerkinMatrices_v,SplinesDLRintegs_v)
            e3 = InnerProducts.compute_e3_tenop(X,X,FourierCoefsGradient_x)

            E = Coefficients.compute_E_tenop(f,SplinesDLRintegs_v,FourierCoefsPoisson_x;advection=advection_v)
            e4 = InnerProducts.compute_e4_tenop(X,X,E)
            e4 = dropdims(e4,dims=4) # size (3,r,r)

            Vcoefs_in = Vcoefs
            e6 = InnerProducts.compute_e6_tenop(X,X,X)
            compute_rosenbluth_potentials_poiss_zeroinit!(phicoefs,psicoefs,Vcoefs,BoundaryTensorsPhi,BoundaryTensorsPsi,GalerkinMatrices_v,ConjGradParams_v)
            e5 = InnerProducts.compute_e5_tenop(Vcoefs_in,phicoefs,psicoefs,GalerkinTensors_v)
            g3 = Coefficients.compute_g3_tenop(S,S,e6,e5)
            CoefsSupdate = Structs.CoefficientsSupdate3D(e1,e2,e3,e4,g3)

            return CoefsSupdate
        end

    ### Basis updates, 1D and 3D ###
        # K-step in 1D: new basis X̂ and M = <X̂,X⁰>, see updateX_fixedrank in 3D
        function updateX_fixedrank(f::Structs.fSVD1D,FourierCoefsGradient_x::Fourier.FourierCoefsGrad1D,
                                   CoefsXupdate::Structs.CoefficientsXupdate1D,integrator::Function,dt::Float64)

            S = f.S; X = f.X;
            kappa = f.kap; m = f.m

            K = X*S
            Knew = integrator(K_in->Kstep(K_in,FourierCoefsGradient_x,CoefsXupdate,kappa,m),K,dt)
            QR_Knew = LinearAlgebra.qr(Knew)
            Xnew = Matrix(QR_Knew.Q)
            M = Xnew'*X

            output = Structs.BasisUpdateOutput(Xnew,M)
            return output
        end

        # K-step in 3D: solves eq:K-equations from K(t0) = X⁰ S⁰ over the time dt and computes an orthonormal basis X̂ of K(t1) by a QR
        # decomposition. Returns X̂ and M = <X̂,X⁰>
        function updateX_fixedrank(f::Structs.fSVD3D,FourierCoefsGradient_x::Fourier.FourierCoefsGrad3D,
                                   CoefsXupdate::Structs.CoefficientsXupdate3D,integrator::Function,dt::Float64,knudsInv::Float64)

            S = f.S; X = f.X;
            Nx = f.Nx; Ny = f.Ny; Nz = f.Nz; NxDom = f.NxDom; r = f.r
            kappa = f.kap; m = f.m

            TensorOperations.@tensor K[m1,m2,m3,i2] := X[m1,m2,m3,i1] * S[i1,i2]
            Knew = integrator(K_in->Kstep(K_in,FourierCoefsGradient_x,CoefsXupdate,kappa,m,knudsInv),K,dt)
            Knew = reshape(Knew,(NxDom,r))
            QR_Knew = LinearAlgebra.qr(Knew)
            Xnew = Matrix(QR_Knew.Q)
            M = Xnew'*reshape(X,(NxDom,r))
            Xnew = reshape(Xnew,(Nx,Ny,Nz,r))

            output = Structs.BasisUpdateOutput(Xnew,M)
            return output
        end

        # K-step with basis augmentation: as updateX_fixedrank, but X̂ is an orthonormal basis of [K(t1), X⁰] with 2r functions (eq:thinQR)
        function updateX_adaptrank(f::Structs.fSVD3D,FourierCoefsGradient_x::Fourier.FourierCoefsGrad3D,
                                   CoefsXupdate::Structs.CoefficientsXupdate3D,integrator::Function,dt::Float64,knudsInv::Float64)

            S = f.S; X = f.X;
            Nx = f.Nx; Ny = f.Ny; Nz = f.Nz; NxDom = f.NxDom; r = f.r
            kappa = f.kap; m = f.m

            X_reshp = reshape(X,(NxDom,r))
            TensorOperations.@tensor K[m1,m2,m3,i2] := X[m1,m2,m3,i1] * S[i1,i2]
            Knew = integrator(K_in->Kstep(K_in,FourierCoefsGradient_x,CoefsXupdate,kappa,m,knudsInv),K,dt)
            Knew = reshape(Knew,(NxDom,r))
            Knew = [Knew X_reshp]
            QR_Knew = LinearAlgebra.qr(Knew)
            Xnew = Matrix(QR_Knew.Q)
            M = Xnew'*reshape(X,(NxDom,r))
            Xnew = reshape(Xnew,(Nx,Ny,Nz,2*r))

            output = Structs.BasisUpdateOutput(Xnew,M)
            return output
        end

        # L-step in 1D: B-spline coefficients of the new basis V̂ and N = <V̂,V⁰>, see updateV_fixedrank in 3D
        function updateV_fixedrank(f::Structs.fSVD1D,GalerkinMatrices_v::mySplines.GalerkinMatrices1D,SplinesDLRintegs_v::mySplines.DynamicalLowRankIntegrals1D,
                                   CoefsVupdate::Structs.CoefficientsVupdate1D,integrator::Function,dt::Float64)

            S = f.S; Vcoefs = f.Vcoefs;
            kappa = f.kap; m = f.m

            Lcoefs = Vcoefs*S'
            Lcoefsnew = integrator(Lcoefs_in->Lstep(Lcoefs_in,GalerkinMatrices_v,SplinesDLRintegs_v,CoefsVupdate,kappa,m),Lcoefs,dt)
            (Vcoefsnew,_) = mySplines.qr(Lcoefsnew,GalerkinMatrices_v)
            N = InnerProducts.compute_e0(Vcoefsnew,Vcoefs,GalerkinMatrices_v)

            output = Structs.BasisUpdateOutput(Vcoefsnew,N)
            return output
        end

        # L-step in 3D: solves eq:L-equations from L(t0) = V⁰ S⁰ᵀ over the time dt and computes an orthonormal basis V̂ of L(t1) by a QR
        # decomposition with respect to the mass matrix (alg:U-orthonormal_basis). Returns the B-spline coefficients of V̂ and N = <V̂,V⁰>
        function updateV_fixedrank(f::Structs.fSVD3D,GalerkinMatrices_v::mySplines.GalerkinMatrices3D,
                                   SplinesDLRintegs_v::mySplines.DynamicalLowRankIntegrals3D,CoefsVupdate::Structs.CoefficientsVupdate3D,
                                   integrator::Function,dt::Float64,knudsInv::Float64)

            S = f.S; Vcoefs = f.Vcoefs;
            kappa = f.kap; m = f.m

            TensorOperations.@tensor Lcoefs[l1,l2,l3,i1] := Vcoefs[l1,l2,l3,i2] * S[i1,i2]
            Lcoefsnew = deepcopy(Lcoefs)

            Lcoefs_in = Lcoefs
            Lcoefsnew = integrator(Lcoefs_input->Lstep(Lcoefs_input,GalerkinMatrices_v,SplinesDLRintegs_v,CoefsVupdate,kappa,m,knudsInv),Lcoefs_in,dt)
            (Vcoefsnew,_) = mySplines.qr(Lcoefsnew,GalerkinMatrices_v)
            N = InnerProducts.compute_e0_tenop(Vcoefsnew,Vcoefs,GalerkinMatrices_v)

            output = Structs.BasisUpdateOutput(Vcoefsnew,N)
            return output
        end

        # L-step with basis augmentation: as updateV_fixedrank, but V̂ is an orthonormal basis of [L(t1), V⁰] with 2r functions (eq:thinQR)
        function updateV_adaptrank(f::Structs.fSVD3D,GalerkinMatrices_v::mySplines.GalerkinMatrices3D,
                                   SplinesDLRintegs_v::mySplines.DynamicalLowRankIntegrals3D,CoefsVupdate::Structs.CoefficientsVupdate3D,
                                   integrator::Function,dt::Float64,knudsInv::Float64)

            S = f.S; Vcoefs = f.Vcoefs;
            kappa = f.kap; m = f.m
                
            TensorOperations.@tensor Lcoefs[l1,l2,l3,i1] := Vcoefs[l1,l2,l3,i2] * S[i1,i2]
            Lcoefsnew = deepcopy(Lcoefs)
                
            Lcoefs_in = Lcoefs
            Lcoefsnew = integrator(Lcoefs_input->Lstep(Lcoefs_input,GalerkinMatrices_v,SplinesDLRintegs_v,CoefsVupdate,kappa,m,knudsInv),Lcoefs_in,dt)
            Lcoefsnew = [Lcoefsnew;;;;Vcoefs]
            (Vcoefsnew,_) = mySplines.qr(Lcoefsnew,GalerkinMatrices_v)
            N = InnerProducts.compute_e0_tenop(Vcoefsnew,Vcoefs,GalerkinMatrices_v)
                
            output = Structs.BasisUpdateOutput(Vcoefsnew,N)
            return output
        end

        # S-step in 1D (no collision term): solves eq:S-equations from the initial value f.S over the time dt
        function updateS(f::Structs.fSVD1D,CoefsSupdate::Structs.CoefficientsSupdate1D,integrator::Function,dt::Float64)

            Snew = integrator(S_in->Sstep_BUG(S_in,CoefsSupdate,f.kap,f.m),f.S,dt)

            return Snew
        end

        # S-step in 3D: solves eq:S-equations from the initial value f.S = M S⁰ Nᵀ over the time dt
        function updateS(f::Structs.fSVD3D,CoefsSupdate::Structs.CoefficientsSupdate3D,integrator::Function,dt::Float64,knudsInv::Float64)

            S = f.S
            kappa = f.kap; m = f.m

            Snew = integrator(S_in->Sstep_BUG(S_in,CoefsSupdate,kappa,m,knudsInv),S,dt)

            return Snew
        end

    ### K-, L- and S-steps, 1D and 3D ###
        # Right-hand side of the K-step in 1D, -∂_x K e1ᵀ - κ/m E K e2ᵀ (eq:K-equations without collision term)
        function Kstep(K::AbstractMatrix{Float64},FourierCoefsGradient_x::Fourier.FourierCoefsGrad1D,
                       CoefsXupdate::Structs.CoefficientsXupdate1D,kappa::Int64,m::Float64)

            e1 = CoefsXupdate.e1
            e2 = CoefsXupdate.e2
            E = CoefsXupdate.E

            gradK = Fourier.compute_grad(K,FourierCoefsGradient_x) # shape (N,r)
            term1 = gradK*e1'
            term2 = (K.*E)*e2'

            rhs = -term1 .- kappa/m*term2
            return rhs
        end

        # Right-hand side of eq:K-equations, size (Nx,Ny,Nz,r):
        #   ∂_t K_{i2'} = -Σ_{i2} e1_{i2',i2}·∇_x K_{i2} - κ/m Σ_{i2} E·e2_{i2',i2} K_{i2} + κ²/m knudsInv g1_{i2'}
        # The paper has κ = -1 and m = 1. E and g1 are given by CoefsXupdate and not recomputed from K
        function Kstep(K::AbstractArray{Float64,4},FourierCoefsGradient_x::Fourier.FourierCoefsGrad3D,
                       CoefsXupdate::Structs.CoefficientsXupdate3D,kappa::Int64,m::Float64,knudsInv::Float64)

            (Nx,Ny,Nz,r) = size(K)
            KE = zeros((Nx,Ny,Nz,3,r))

            e1 = CoefsXupdate.e1
            e2 = CoefsXupdate.e2
            E = PermutedDimsArray(CoefsXupdate.E,[2,3,4,1]) # shape (Nx,Ny,Nz,3)

            gradK = Fourier.compute_grad(K,FourierCoefsGradient_x) # shape (3,Nx,Ny,Nz,r)
            term1 = contract(gradK,[1,5],e1,[1,3]) # shape (Nx,Ny,Nz,r)
            for j2 = 1:r
                KE[:,:,:,:,j2] = K[:,:,:,j2].*E
            end
            term2 = (kappa/m)*contract(KE,[4,5],e2,[1,3]) # shape (Nx,Ny,Nz,r)
            g1 = CoefsXupdate.g1
            term3 = (kappa*kappa/m)*g1 # shape (Nx,Ny,Nz,r)

            rhs = -term1 .- term2 .+ knudsInv*term3
            return rhs
        end

        # Right-hand side of the L-step in 1D for the B-spline coefficients of L, M⁻¹(-M̄ L e3ᵀ - κ/m M̃ L e4ᵀ) (eq:L-equations2 without collision term)
        function Lstep(Lcoefs::AbstractMatrix{Float64},GalerkinMatrices_v::mySplines.GalerkinMatrices1D,
                       SplinesDLRintegs_v::mySplines.DynamicalLowRankIntegrals1D,CoefsVupdate::Structs.CoefficientsVupdate1D,
                       kappa::Int64,m::Float64)

            M = GalerkinMatrices_v.M
            Mbar = SplinesDLRintegs_v.Mbar
            Mtilde = SplinesDLRintegs_v.Mtilde
            e3 = CoefsVupdate.e3
            e4 = CoefsVupdate.e4

            term1 = (Mbar*Lcoefs)*e3'
            term2 = (Mtilde*Lcoefs)*e4'

            rhs = -term1 .- kappa/m*term2
            Minvrhs = M\rhs
            return Minvrhs
        end

        # Right-hand side of the L-step for the B-spline coefficients of L (eq:L-equations2), size (Nvx,Nvy,Nvz,r): solves
        #   (M⊗M⊗M) ∂_t L_{i1'} = -Σ_{i1} e3_{i1',i1}·(M̄ L_{i1}) - κ/m Σ_{i1} e4_{i1',i1}·(M̃ L_{i1}) + κ²/m knudsInv g2_{i1'}
        # where M̄ L and M̃ L have one component per direction, e.g. (M̄ L)_x = L ×1 M̄ ×2 M ×3 M. The paper has κ = -1 and m = 1. e4 and g2 are
        # given by CoefsVupdate and not recomputed from L
        function Lstep(Lcoefs::AbstractArray{Float64,4},GalerkinMatrices_v::mySplines.GalerkinMatrices3D,
                       SplinesDLRintegs_v::mySplines.DynamicalLowRankIntegrals3D,CoefsVupdate::Structs.CoefficientsVupdate3D,
                       kappa::Int64,m::Float64,knudsInv::Float64)

            (Nvx,Nvy,Nvz,r) = size(Lcoefs)
            MbarL = zeros((3,Nvx,Nvy,Nvz,r))
            MtildeL = zeros((3,Nvx,Nvy,Nvz,r))

            Mvx = GalerkinMatrices_v.Mcomp1
            Mvy = GalerkinMatrices_v.Mcomp2
            Mvz = GalerkinMatrices_v.Mcomp3
            Mbarvx = SplinesDLRintegs_v.Mbarcomp1
            Mbarvy = SplinesDLRintegs_v.Mbarcomp2
            Mbarvz = SplinesDLRintegs_v.Mbarcomp3
            Mtildevx = SplinesDLRintegs_v.Mtildecomp1
            Mtildevy = SplinesDLRintegs_v.Mtildecomp2
            Mtildevz = SplinesDLRintegs_v.Mtildecomp3

            e3 = CoefsVupdate.e3
            e4 = CoefsVupdate.e4

            MbarL[1,:,:,:,:] = mySplines.spttm(Lcoefs,Mbarvx,Mvy,Mvz)
            MbarL[2,:,:,:,:] = mySplines.spttm(Lcoefs,Mvx,Mbarvy,Mvz)
            MbarL[3,:,:,:,:] = mySplines.spttm(Lcoefs,Mvx,Mvy,Mbarvz)
            term1 = contract(MbarL,[1,5],e3,[1,3]) # shape (Nvx,Nvy,Nvz,r)
            MtildeL[1,:,:,:,:] = mySplines.spttm(Lcoefs,Mtildevx,Mvy,Mvz)
            MtildeL[2,:,:,:,:] = mySplines.spttm(Lcoefs,Mvx,Mtildevy,Mvz)
            MtildeL[3,:,:,:,:] = mySplines.spttm(Lcoefs,Mvx,Mvy,Mtildevz)
            term2 = (kappa/m)*contract(MtildeL,[1,5],e4,[1,3]) # shape (Nvx,Nvy,Nvz,r)
            g2 = CoefsVupdate.g2
            term3 = (kappa*kappa/m)*g2 # shape (Nvx,Nvy,Nvz,r)

            rhs = -term1 .- term2 .+ knudsInv*term3
            Minvrhs = mySplines.sptdm(rhs,Mvx,Mvy,Mvz)
            return Minvrhs
        end

        # Right-hand side of the S-step in 1D, -e3 S e1ᵀ - κ/m e4 S e2ᵀ (eq:S-equations without collision term)
        function Sstep_BUG(S::AbstractMatrix{Float64},CoefsSupdate::Structs.CoefficientsSupdate1D,
                           kappa::Int64,m::Float64)

            e1 = CoefsSupdate.e1
            e2 = CoefsSupdate.e2
            e3 = CoefsSupdate.e3
            e4 = CoefsSupdate.e4

            term1 = e3*S*e1'
            term2 = e4*S*e2'

            rhs = -term1 .- kappa/m*term2
            return rhs
        end

        # Right-hand side of eq:S-equations, size (r,r):
        #   d/dt S_{i1',i2'} = -Σ_{i1,i2} e3_{i1',i1}·e1_{i2',i2} S_{i1,i2} - κ/m Σ_{i1,i2} e4_{i1',i1}·e2_{i2',i2} S_{i1,i2} + κ²/m knudsInv g3_{i1',i2'}
        # The paper has κ = -1 and m = 1. e4 and g3 are given by CoefsSupdate and not recomputed from S
        function Sstep_BUG(S::Matrix{Float64},CoefsSupdate::Structs.CoefficientsSupdate3D,
                           kappa::Int64,m::Float64,knudsInv::Float64)

            e1 = CoefsSupdate.e1
            e2 = CoefsSupdate.e2
            e3 = CoefsSupdate.e3
            e4 = CoefsSupdate.e4

            Se3 = ttm(e3,transpose(S),3) # shape (3,r,r)
            term1 = contract(Se3,[1,3],e1,[1,3]) # shape (r,r)
            Se4 = ttm(e4,transpose(S),3) # shape (3,r,r)
            term2 = (kappa/m)*contract(Se4,[1,3],e2,[1,3]) # shape (r,r)
            g3 = CoefsSupdate.g3
            term3 = (kappa*kappa/m)*g3 # shape (r,r)

            rhs = -term1 .- term2 .+ knudsInv*term3
            return rhs
        end

    ### OTHER FUNCTIONS ###
    # Truncates the rank of f with the tolerance tol_rank and replaces its factors by the truncated ones (last step in sec:BUG_general)
    function truncate_singular_values!(f::Structs.fSVD3D,tol_rank::Float64)

        S = f.S; X = f.X; Vcoefs = f.Vcoefs
        phicoefs = f.phicoefs; psicoefs = f.psicoefs

        (Strunc,Xtrunc,Vcoefstrunc,phicoefstrunc,psicoefstrunc) = truncate_singular_values(S,X,Vcoefs,phicoefs,psicoefs,tol_rank)
        rtrunc = size(Strunc)[1]
        f.r = rtrunc
        f.X = Xtrunc
        f.Vcoefs = Vcoefstrunc
        f.S = Strunc
        f.phicoefs = phicoefstrunc
        f.psicoefs = psicoefstrunc

    end

    # Truncated factors S¹ = Σ, X¹ = X̂ P, V¹ = V̂ Q of X̂ S V̂ᵀ, where S = P Σ Qᵀ is the truncated singular value decomposition. The B-spline
    # coefficients phi and psi of the Rosenbluth potentials are transformed like those of V
    function truncate_singular_values(S::Matrix{Float64},X::Array{Float64,4},V::Array{Float64,4},phi::Array{Float64,4},psi::Array{Float64,4},tol_rank::Float64)

        (Strunc,Ptrunc,Qtrunc) = truncate_singular_values(S;tolerance=tol_rank)
        TensorOperations.@tensor begin
            Xtrunc[m1,m2,m3,j1] := X[m1,m2,m3,i1] * Ptrunc[i1,j1] 
            Vtrunc[l1,l2,l3,j2] := V[l1,l2,l3,i2] * Qtrunc[i2,j2] 
            phitrunc[l1,l2,l3,j2] := phi[l1,l2,l3,i2] * Qtrunc[i2,j2]
            psitrunc[l1,l2,l3,j2] := psi[l1,l2,l3,i2] * Qtrunc[i2,j2]
        end

        return (Strunc,Xtrunc,Vtrunc,phitrunc,psitrunc)
    end

    # Singular value decomposition S = P Σ Qᵀ truncated to the smallest rank r* ≥ 1 with sqrt(Σ_{i>r*} σ_i²) <= tolerance (tol_rank in the paper)
    function truncate_singular_values(S::Matrix{Float64};tolerance=1e-6)

        svd_S = svd(S)
        Sigma = svd_S.S
        P = svd_S.U
        Q = svd_S.V

        (rfull,_) = size(S)
        rtrunc = rfull
        for r = 1:rfull
            norm_rest = norm(Sigma[r+1:end])
            if norm_rest <= tolerance
                rtrunc = r
                break
            end
        end

        Strunc = Diagonal(Sigma[1:rtrunc])
        Ptrunc = P[:,1:rtrunc]
        Qtrunc = Q[:,1:rtrunc]

        return (Strunc,Ptrunc,Qtrunc)
    end

    # Kernel A(|v-v'|) = 1/|v-v'| of the boundary values of φ, for v = (x1,y1,z1) on the face with constant v_z and v' = (x2,y2,z2) inside the
    # domain, evaluated on the tensor grid of the given points, size (Nx1,Ny1,Nx2,Ny2,Nz2) (eq:mass_surface2). epsl > 0 smooths the kernel at v = v'
    function phi_kernel(x1::Vector{Float64},y1::Vector{Float64},z1::Float64,x2::Vector{Float64},y2::Vector{Float64},z2::Vector{Float64},epsl::Float64)
        Nx1 = length(x1)
        Ny1 = length(y1)
        Nx2 = length(x2)
        Ny2 = length(y2)
        Nz2 = length(z2)

        x1 = reshape(x1,(Nx1,1,1,1,1))
        y1 = reshape(y1,(1,Ny1,1,1,1))
        x2 = reshape(x2,(1,1,Nx2,1,1))
        y2 = reshape(y2,(1,1,1,Ny2,1))
        z2 = reshape(z2,(1,1,1,1,Nz2))
        absx_inv = 1 ./ sqrt.(epsl^2 .+ (x1.-x2).^2 .+ (y1.-y2).^2 .+ (z1.-z2).^2)

        kernel = absx_inv
        return kernel
    end
    # Faces with constant v_y and with constant v_x, size (Nx1,Nz1,Nx2,Ny2,Nz2) and (Ny1,Nz1,Nx2,Ny2,Nz2)
    phi_kernel(x1::Vector{Float64},y1::Float64,z1::Vector{Float64},x2::Vector{Float64},y2::Vector{Float64},z2::Vector{Float64},epsl::Float64) = permutedims(phi_kernel(x1,z1,y1,x2,z2,y2,epsl),[1,2,3,5,4])
    phi_kernel(x1::Float64,y1::Vector{Float64},z1::Vector{Float64},x2::Vector{Float64},y2::Vector{Float64},z2::Vector{Float64},epsl::Float64) = permutedims(phi_kernel(y1,z1,x1,y2,z2,x2,epsl),[1,2,5,3,4])

    # Kernel A(|v-v'|) = |v-v'| of the boundary values of ψ, for v = (x1,y1,z1) on the face with constant v_z and v' = (x2,y2,z2) inside the
    # domain, evaluated on the tensor grid of the given points, size (Nx1,Ny1,Nx2,Ny2,Nz2) (eq:mass_surface2). epsl > 0 smooths the kernel at v = v'
    function psi_kernel(x1::Vector{Float64},y1::Vector{Float64},z1::Float64,x2::Vector{Float64},y2::Vector{Float64},z2::Vector{Float64},epsl::Float64)
        Nx1 = length(x1)
        Ny1 = length(y1)
        Nx2 = length(x2)
        Ny2 = length(y2)
        Nz2 = length(z2)

        x1 = reshape(x1,(Nx1,1,1,1,1))
        y1 = reshape(y1,(1,Ny1,1,1,1))
        x2 = reshape(x2,(1,1,Nx2,1,1))
        y2 = reshape(y2,(1,1,1,Ny2,1))
        z2 = reshape(z2,(1,1,1,1,Nz2))
        absx = sqrt.(epsl^2 .+ (x1.-x2).^2 .+ (y1.-y2).^2 .+ (z1.-z2).^2)

        kernel = absx
        return kernel
    end
    # Faces with constant v_y and with constant v_x, as for phi_kernel
    psi_kernel(x1::Vector{Float64},y1::Float64,z1::Vector{Float64},x2::Vector{Float64},y2::Vector{Float64},z2::Vector{Float64},epsl::Float64) = permutedims(psi_kernel(x1,z1,y1,x2,z2,y2,epsl),[1,2,3,5,4])
    psi_kernel(x1::Float64,y1::Vector{Float64},z1::Vector{Float64},x2::Vector{Float64},y2::Vector{Float64},z2::Vector{Float64},epsl::Float64) = permutedims(psi_kernel(y1,z1,x1,y2,z2,x2,epsl),[1,2,5,3,4])

    # Rosenbluth potentials, see compute_rosenbluth_potentials_poiss!, with the parameters of the conjugate gradient method in ConjGradParams
    function compute_rosenbluth_potentials_poiss_zeroinit!(phicoefs::Structs.RosbluthCoefs,psicoefs::Structs.RosbluthCoefs,Vcoefs::Array{Float64,4},BoundTensorsPhi::InhomoDirichlet.BoundaryTensors3D,
                                                           BoundTensorsPsi::InhomoDirichlet.BoundaryTensors3D,GalerkinMatrices::mySplines.GalerkinMatrices3D,ConjGradParams::mySplines.ConjugateGradientParameters)

        phicoefs_init = ConjGradParams.phicoefs_init
        psicoefs_init = ConjGradParams.psicoefs_init
        apply_op_phi = ConjGradParams.apply_operator_phi
        apply_op_psi = ConjGradParams.apply_operator_psi
        @assert apply_op_phi == apply_op_psi # only Poisson equations for both phi and psi are supported (no biharmonic equation for psi)
        tolerance = ConjGradParams.tolerance
        max_iterations = ConjGradParams.max_iterations

        compute_rosenbluth_potentials_poiss!(phicoefs,psicoefs,Vcoefs,BoundTensorsPhi,BoundTensorsPsi,GalerkinMatrices,phicoefs_init,psicoefs_init,apply_op_phi,apply_op_psi,tolerance,max_iterations)
    end

    # B-spline coefficients of the Rosenbluth potentials φ_{i2}, ψ_{i2} of all V_{i2}, written into phicoefs and psicoefs (eq:Rosenbluth_lowrank2 up to
    # the factor 4π, see below): for each potential, the boundary coefficients follow from V (compute_boundcoefs!), then the Poisson
    # equation is solved for the inner coefficients (eq:inhomopoisson_tensorsys), with right-hand side V for φ and φ for ψ
    function compute_rosenbluth_potentials_poiss!(phicoefs::Array{Float64,4},psicoefs::Array{Float64,4},Vcoefs::Array{Float64,4},BoundTensorsPhi::InhomoDirichlet.BoundaryTensors3D,BoundTensorsPsi::InhomoDirichlet.BoundaryTensors3D,
                                                  GalerkinMatrices::mySplines.GalerkinMatrices3D,phicoefs_init::Array{Float64,4},psicoefs_init::Array{Float64,4},apply_op_phi::Function,apply_op_psi::Function,tol_CG::Float64,cg_maxiters::Int64)

        (N1,N2,N3,_) = size(Vcoefs)

        Mvx = GalerkinMatrices.Mcomp1
        Mvy = GalerkinMatrices.Mcomp2
        Mvz = GalerkinMatrices.Mcomp3
        Mvx_in = view(Mvx, 2:N1-1, :)
        Mvy_in = view(Mvy, 2:N2-1, :)
        Mvz_in = view(Mvz, 2:N3-1, :)

        # Compute boundary coefficients, store in the boundary entries of phicoefs and psicoefs,
        # then solve the inhomogoneous poisson equations for the inner coefficients.
        # Note that phicoefs and psicoefs are overwritten.
        # The potentials are normalized such that Δφ = f and Δψ = φ, i.e. φ = -1/(4π)∫f(w)/|v-w|dw and ψ = -1/(8π)∫|v-w|f(w)dw.
        # The potentials of the paper (Δφ = 4πf, Δψ = φ) are 4π times larger; this factor is included in the prefactor
        # 'knudsInv' = 4π/Kn of the collision term, see MatrixBUG3D_gFP_script.jl.
        # Accordingly, c in eq:poisson_vspace is -1/(4π) for φ and -1/(8π) for ψ instead of -1 and -1/2
        c = -1/(4*pi)
        InhomoDirichlet.compute_boundcoefs!(phicoefs,Vcoefs,BoundTensorsPhi,GalerkinMatrices,c)
        rhs_ininin = -mySplines.spttm(Vcoefs,Mvx_in,Mvy_in,Mvz_in)
        InhomoDirichlet.solve_inhomogenous_poisson!(phicoefs,rhs_ininin,GalerkinMatrices,phicoefs_init,apply_op_phi,tol_CG,cg_maxiters)

        c = -1/(8*pi)
        InhomoDirichlet.compute_boundcoefs!(psicoefs,Vcoefs,BoundTensorsPsi,GalerkinMatrices,c)
        rhs_ininin = -mySplines.spttm(phicoefs,Mvx_in,Mvy_in,Mvz_in)
        InhomoDirichlet.solve_inhomogenous_poisson!(psicoefs,rhs_ininin,GalerkinMatrices,psicoefs_init,apply_op_psi,tol_CG,cg_maxiters)
    end
end
