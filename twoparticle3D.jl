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
        # Update f, one-species 1D
        function updatef_BUG_fixedrank(fMu::Structs.fSVD1D,FourierCoefsGradient_x::Fourier.FourierCoefsGrad1D,FourierCoefsPoisson_x::Fourier.FourierCoefsPoiss1D,
                                       GalerkinMatrices_vMu::mySplines.GalerkinMatrices1D,SplinesDLRintegs_vMu::mySplines.DynamicalLowRankIntegrals1D,
                                       integrator::Function,dt::Float64;advection_v="off"::String)

            (CoefsXupdate,CoefsVupdate) = compute_coefficients_XVupdate(fMu,FourierCoefsGradient_x,FourierCoefsPoisson_x,SplinesDLRintegs_vMu;advection_v=advection_v)
            XupdateOutputs = updateX_fixedrank(fMu,FourierCoefsGradient_x,CoefsXupdate,integrator,dt)
            (XMunew,M1Mu) = (XupdateOutputs.U,XupdateOutputs.M)
            VupdateOutputs = updateV_fixedrank(fMu,GalerkinMatrices_vMu,SplinesDLRintegs_vMu,CoefsVupdate,integrator,dt)
            (VMucoefsnew,M2Mu) = (VupdateOutputs.U,VupdateOutputs.M)

            fMunew = deepcopy(fMu)
            fMunew.X = XMunew
            fMunew.Vcoefs = VMucoefsnew
            fMunew.S = M1Mu*fMu.S*M2Mu'
            CoefsSupdate = compute_coefficients_Supdate(fMunew,FourierCoefsGradient_x,FourierCoefsPoisson_x,SplinesDLRintegs_vMu;advection_v=advection_v)
            SMunew = updateS(fMunew,CoefsSupdate,integrator,dt,)
            fMunew.S = SMunew

            return fMunew
        end

        # Update f, one-species 3D
        function updatef_BUG_fixedrank!(fMunew::Structs.fSVD3D,fMu::Structs.fSVD3D,FourierCoefsGradient_x::Fourier.FourierCoefsGrad3D,FourierCoefsPoisson_x::Fourier.FourierCoefsPoiss3D,
                                        GalerkinMatrices_v::mySplines.GalerkinMatrices3D,BoundaryTensorsPhi::InhomoDirichlet.BoundaryTensors3D,BoundaryTensorsPsi::InhomoDirichlet.BoundaryTensors3D,
                                        GalerkinTensors_v::mySplines.GalerkinTensors3D,SplinesDLRintegs_v::mySplines.DynamicalLowRankIntegrals3D, ConjGradParams_XVupdate_vMu::mySplines.ConjugateGradientParameters,
                                        ConjGradParams_Supdate_vMu::mySplines.ConjugateGradientParameters,integrator::Function,dt::Float64,knudsInv::Float64)

            (CoefsXupdate,CoefsVupdate) = compute_coefficients_XVupdate(fMu,FourierCoefsGradient_x,FourierCoefsPoisson_x,GalerkinMatrices_v,BoundaryTensorsPhi,BoundaryTensorsPsi,GalerkinTensors_v,SplinesDLRintegs_v,ConjGradParams_XVupdate_vMu)
            XupdateOutputs = updateX_fixedrank(fMu,FourierCoefsGradient_x,CoefsXupdate,integrator,dt,knudsInv)
            (XMunew,M1Mu) = (XupdateOutputs.U,XupdateOutputs.M)
            VupdateOutputs = updateV_fixedrank(fMu,GalerkinMatrices_v,SplinesDLRintegs_v,CoefsVupdate,integrator,dt,knudsInv)
            (VMucoefsnew,M2Mu) = (VupdateOutputs.U,VupdateOutputs.M)

            # Update values of XMu, VMucoefs, and S before S-step
            fMunew.X = XMunew
            fMunew.Vcoefs = VMucoefsnew
            fMunew.S = M1Mu*fMu.S*M2Mu'
            CoefsSupdate = compute_coefficients_Supdate(fMunew,FourierCoefsGradient_x,FourierCoefsPoisson_x,GalerkinMatrices_v,BoundaryTensorsPhi,BoundaryTensorsPsi,GalerkinTensors_v,SplinesDLRintegs_v,ConjGradParams_Supdate_vMu)
            SMunew = updateS(fMunew,CoefsSupdate,integrator,dt,knudsInv)
            fMunew.S = SMunew
        end

        function updatef_BUG_adaptrank!(fMunew::Structs.fSVD3D,fMu::Structs.fSVD3D,FourierCoefsGradient_x::Fourier.FourierCoefsGrad3D,FourierCoefsPoisson_x::Fourier.FourierCoefsPoiss3D,
                                        GalerkinMatrices_v::mySplines.GalerkinMatrices3D,BoundaryTensorsPhi::InhomoDirichlet.BoundaryTensors3D,BoundaryTensorsPsi::InhomoDirichlet.BoundaryTensors3D,
                                        GalerkinTensors_v::mySplines.GalerkinTensors3D,SplinesDLRintegs_v::mySplines.DynamicalLowRankIntegrals3D, ConjGradParams_XVupdate_vMu::mySplines.ConjugateGradientParameters,
                                        ConjGradParams_Supdate_vMu::mySplines.ConjugateGradientParameters,integrator::Function,dt::Float64,knudsInv::Float64,truncsvd_tol::Float64)

            (CoefsXupdate,CoefsVupdate) = compute_coefficients_XVupdate(fMu,FourierCoefsGradient_x,FourierCoefsPoisson_x,GalerkinMatrices_v,BoundaryTensorsPhi,BoundaryTensorsPsi,GalerkinTensors_v,SplinesDLRintegs_v,ConjGradParams_XVupdate_vMu)
            XupdateOutputs = updateX_adaptrank(fMu,FourierCoefsGradient_x,CoefsXupdate,integrator,dt,knudsInv)
            (XMunew,M1Mu) = (XupdateOutputs.U,XupdateOutputs.M)
            VupdateOutputs = updateV_adaptrank(fMu,GalerkinMatrices_v,SplinesDLRintegs_v,CoefsVupdate,integrator,dt,knudsInv)
            (VMucoefsnew,M2Mu) = (VupdateOutputs.U,VupdateOutputs.M)

            # Update values of XMu, VMucoefs, and S before S-step
            fMunew.X = XMunew
            fMunew.Vcoefs = VMucoefsnew
            fMunew.S = M1Mu*fMu.S*M2Mu'

            # Re-initialize values of Rosenbluth potentials and initial
            # values for the velocity-space Poisson equations with new rank
            Initialize.reinit_rosbluth!(fMunew)
            (Nvx,Nvy,Nvz,rnew) = size(VMucoefsnew)
            ConjGradParams_Supdate_vMu.phicoefs_init = zeros((Nvx-2,Nvy-2,Nvz-2,rnew))
            ConjGradParams_Supdate_vMu.psicoefs_init = zeros((Nvx-2,Nvy-2,Nvz-2,rnew))

            CoefsSupdate = compute_coefficients_Supdate(fMunew,FourierCoefsGradient_x,FourierCoefsPoisson_x,GalerkinMatrices_v,BoundaryTensorsPhi,BoundaryTensorsPsi,GalerkinTensors_v,SplinesDLRintegs_v,ConjGradParams_Supdate_vMu)
            SMunew = updateS(fMunew,CoefsSupdate,integrator,dt,knudsInv)
            fMunew.S = SMunew

            truncate_singular_values!(fMunew,truncsvd_tol)
            rtrunc = fMunew.r
            ConjGradParams_XVupdate_vMu.phicoefs_init = zeros((Nvx-2,Nvy-2,Nvz-2,rtrunc))
            ConjGradParams_XVupdate_vMu.psicoefs_init = zeros((Nvx-2,Nvy-2,Nvz-2,rtrunc))
        end

    ### Compute coefficients, 1D and 3D ###
        # Compute coefficients for X- and V-steps, one-species 1D
        function compute_coefficients_XVupdate(fMu::Structs.fSVD1D,FourierCoefsGradient_x::Fourier.FourierCoefsGrad1D,
                                               FourierCoefsPoisson_x::Fourier.FourierCoefsPoiss1D,SplinesDLRintegs_vMu::mySplines.DynamicalLowRankIntegrals1D;
                                               advection_v="off"::String)

            XMu = fMu.X; VMucoefs = fMu.Vcoefs

            e1Mu = InnerProducts.compute_c1(VMucoefs,VMucoefs,SplinesDLRintegs_vMu)
            e2Mu = InnerProducts.compute_c2(VMucoefs,VMucoefs,SplinesDLRintegs_vMu)
            e6Mu = InnerProducts.compute_c2(XMu,XMu,FourierCoefsGradient_x)

            f0 = Coefficients.compute_f0(fMu,SplinesDLRintegs_vMu,FourierCoefsPoisson_x;advection=advection_v)
            f1Mu = InnerProducts.compute_d3(XMu,XMu,f0)
            f0 = dropdims(f0,dims=2) # size (Nx,)
            f1Mu = dropdims(f1Mu,dims=3) # size (rx,rx)

            CoefsXupdate = Structs.CoefficientsXupdate1D(e1Mu,e2Mu,f0)
            CoefsVupdate = Structs.CoefficientsVupdate1D(e6Mu,f1Mu)
            return (CoefsXupdate,CoefsVupdate)
        end

        # Compute coefficients for X- and V-steps, one-species 3D
        function compute_coefficients_XVupdate(fMu::Structs.fSVD3D_Rosbluth,FourierCoefsGradient_x::Fourier.FourierCoefsGrad3D,FourierCoefsPoisson_x::Fourier.FourierCoefsPoiss3D,
                                               GalerkinMatrices_v::mySplines.GalerkinMatrices3D,BoundaryTensorsPhi::InhomoDirichlet.BoundaryTensors3D_Rosbluth,BoundaryTensorsPsi::InhomoDirichlet.BoundaryTensors3D_Rosbluth,
                                               GalerkinTensors_v::mySplines.GalerkinTensors3D,SplinesDLRintegs_v::mySplines.DynamicalLowRankIntegrals3D,ConjGradParams_v::mySplines.ConjugateGradientParameters;
                                               advection_v=("off","off","off")::NTuple{3,String})

            phiMucoefs = fMu.phicoefs; psiMucoefs = fMu.psicoefs
            (CoefsXupdate,CoefsVupdate) = compute_coefficients_XVupdate(fMu,phiMucoefs,psiMucoefs,FourierCoefsGradient_x,FourierCoefsPoisson_x,GalerkinMatrices_v,BoundaryTensorsPhi,BoundaryTensorsPsi,GalerkinTensors_v,SplinesDLRintegs_v,ConjGradParams_v;advection_v=advection_v)

            return (CoefsXupdate,CoefsVupdate)
        end

        function compute_coefficients_XVupdate(fMu::Structs.fSVD3D_RosbluthDerivs,FourierCoefsGradient_x::Fourier.FourierCoefsGrad3D,FourierCoefsPoisson_x::Fourier.FourierCoefsPoiss3D,
                                               GalerkinMatrices_v::mySplines.GalerkinMatrices3D,BoundaryTensorsGradPhi::InhomoDirichlet.BoundaryTensors3D_GradPhi,BoundaryTensorsHessPsi::InhomoDirichlet.BoundaryTensors3D_HessPsi,
                                               GalerkinTensors_v::mySplines.GalerkinTensors3D,SplinesDLRintegs_v::mySplines.DynamicalLowRankIntegrals3D,ConjGradParams_v::mySplines.ConjugateGradientParameters;
                                               advection_v=("off","off","off")::NTuple{3,String})

            GradPhiMuCoefs = fMu.GradPhiCoefs; HessPsiMuCoefs = fMu.HessPsiCoefs
            (CoefsXupdate,CoefsVupdate) = compute_coefficients_XVupdate(fMu,GradPhiMuCoefs,HessPsiMuCoefs,FourierCoefsGradient_x,FourierCoefsPoisson_x,GalerkinMatrices_v,BoundaryTensorsGradPhi,BoundaryTensorsHessPsi,GalerkinTensors_v,SplinesDLRintegs_v,ConjGradParams_v;advection_v=advection_v)

            return (CoefsXupdate,CoefsVupdate)
        end

        function compute_coefficients_XVupdate(fMu::Structs.fSVD3D,PhiMuCoefs::Structs.RosbluthCoefs,PsiMuCoefs::Structs.RosbluthCoefs,
                                               FourierCoefsGradient_x::Fourier.FourierCoefsGrad3D,FourierCoefsPoisson_x::Fourier.FourierCoefsPoiss3D,
                                               GalerkinMatrices_v::mySplines.GalerkinMatrices3D,BoundaryTensorsPhi::InhomoDirichlet.BoundaryTensors3D,BoundaryTensorsPsi::InhomoDirichlet.BoundaryTensors3D,
                                               GalerkinTensors_v::mySplines.GalerkinTensors3D,SplinesDLRintegs_v::mySplines.DynamicalLowRankIntegrals3D,ConjGradParams_v::mySplines.ConjugateGradientParameters;
                                               advection_v=("off","off","off")::NTuple{3,String})

            XMu = fMu.X; VMucoefs = fMu.Vcoefs; SMu = fMu.S
            (Nx,Ny,Nz,r) = size(XMu)
            (Nvx,Nvy,Nvz,_) = size(VMucoefs)

            e1Mu = InnerProducts.compute_c1_tenop(VMucoefs,VMucoefs,GalerkinMatrices_v,SplinesDLRintegs_v)
            e2Mu = InnerProducts.compute_c2_tenop(VMucoefs,VMucoefs,GalerkinMatrices_v,SplinesDLRintegs_v)
            e6Mu = InnerProducts.compute_c2_tenop(XMu,XMu,FourierCoefsGradient_x)
            #e1Mu = zeros((3,r,r))
            #e2Mu = zeros((3,r,r))
            #e6Mu = zeros((3,r,r))

            f0 = Coefficients.compute_f0_tenop(fMu,SplinesDLRintegs_v,FourierCoefsPoisson_x;advection=advection_v)
            f1Mu = InnerProducts.compute_d3_tenop(XMu,XMu,f0)
            f0 = dropdims(f0,dims=5) # size (3,Nx,Ny,Nz)
            f1Mu = dropdims(f1Mu,dims=4) # size (3,rx,rx)
            #f0 = zeros((3,Nx,Ny,Nz))
            #f1Mu = zeros((3,r,r))

            VMucoefs_in = VMucoefs
            e9Mu_Mu = InnerProducts.compute_d4_tenop(XMu,XMu,XMu)
            compute_rosenbluth_potentials_poiss_zeroinit!(PhiMuCoefs,PsiMuCoefs,VMucoefs,BoundaryTensorsPhi,BoundaryTensorsPsi,GalerkinMatrices_v,ConjGradParams_v)
            e10Mu_Mu = InnerProducts.compute_colltermMuChi_v_tenop(VMucoefs_in,PhiMuCoefs,PsiMuCoefs,GalerkinTensors_v)
            e11Mu_Mu = InnerProducts.compute_colltermMuChi_vproj_tenop(VMucoefs_in,e10Mu_Mu)
            g4Mu_Mu = Coefficients.compute_g4_tenop(XMu,XMu,e11Mu_Mu,SMu,SMu)
            g5Mu_Mu = Coefficients.compute_g5_tenop(e10Mu_Mu,e9Mu_Mu,SMu,SMu)
            #g4Mu_Mu = zeros((Nx,Ny,Nz,r))
            #g5Mu_Mu = zeros((Nvx-2,Nvy-2,Nvz-2,r))

            CoefsXupdate = Structs.CoefficientsXupdate3D(e1Mu,e2Mu,f0,g4Mu_Mu)
            CoefsVupdate = Structs.CoefficientsVupdate3D(e6Mu,f1Mu,g5Mu_Mu)
            return (CoefsXupdate,CoefsVupdate)
        end

        # Compute coefficients for S-step, one-species 1D
        function compute_coefficients_Supdate(fMu::Structs.fSVD1D,FourierCoefsGradient_x::Fourier.FourierCoefsGrad1D,
                                              FourierCoefsPoisson_x::Fourier.FourierCoefsPoiss1D,SplinesDLRintegs_vMu::mySplines.DynamicalLowRankIntegrals1D;
                                              advection_v="off"::String)
            XMu = fMu.X; VMucoefs = fMu.Vcoefs

            e1Mu = InnerProducts.compute_c1(VMucoefs,VMucoefs,SplinesDLRintegs_vMu)
            e2Mu = InnerProducts.compute_c2(VMucoefs,VMucoefs,SplinesDLRintegs_vMu)
            e6Mu = InnerProducts.compute_c2(XMu,XMu,FourierCoefsGradient_x)

            f0 = Coefficients.compute_f0(fMu,SplinesDLRintegs_vMu,FourierCoefsPoisson_x;advection=advection_v)
            f1Mu = dropdims(InnerProducts.compute_d3(XMu,XMu,f0),dims=3) # size (rx,rx)

            CoefsSupdate = Structs.CoefficientsSupdate1D(e1Mu,e2Mu,e6Mu,f1Mu)
            return CoefsSupdate
        end

        # Compute coefficients for S-step, one-species 3D
        function compute_coefficients_Supdate(fMu::Structs.fSVD3D_Rosbluth,FourierCoefsGradient_x::Fourier.FourierCoefsGrad3D,FourierCoefsPoisson_x::Fourier.FourierCoefsPoiss3D,
                                              GalerkinMatrices_v::mySplines.GalerkinMatrices3D,BoundaryTensorsPhi::InhomoDirichlet.BoundaryTensors3D_Rosbluth,BoundaryTensorsPsi::InhomoDirichlet.BoundaryTensors3D_Rosbluth,
                                              GalerkinTensors_v::mySplines.GalerkinTensors3D,SplinesDLRintegs_v::mySplines.DynamicalLowRankIntegrals3D,
                                              ConjGradParams_vMu::mySplines.ConjugateGradientParameters;advection_v=("off","off","off")::NTuple{3,String})

            phiMucoefs = fMu.phicoefs; psiMucoefs = fMu.psicoefs
            CoefsSupdate = compute_coefficients_Supdate(fMu,phiMucoefs,psiMucoefs,FourierCoefsGradient_x,FourierCoefsPoisson_x,GalerkinMatrices_v,BoundaryTensorsPhi,BoundaryTensorsPsi,GalerkinTensors_v,SplinesDLRintegs_v,ConjGradParams_vMu;advection_v=advection_v)

            return CoefsSupdate
        end

        function compute_coefficients_Supdate(fMu::Structs.fSVD3D,PhiMuCoefs::Structs.RosbluthCoefs,PsiMuCoefs::Structs.RosbluthCoefs,
                                              FourierCoefsGradient_x::Fourier.FourierCoefsGrad3D,FourierCoefsPoisson_x::Fourier.FourierCoefsPoiss3D,
                                              GalerkinMatrices_v::mySplines.GalerkinMatrices3D,BoundaryTensorsPhi::InhomoDirichlet.BoundaryTensors3D,BoundaryTensorsPsi::InhomoDirichlet.BoundaryTensors3D,
                                              GalerkinTensors_v::mySplines.GalerkinTensors3D,SplinesDLRintegs_v::mySplines.DynamicalLowRankIntegrals3D,
                                              ConjGradParams_vMu::mySplines.ConjugateGradientParameters,;advection_v=("off","off","off")::NTuple{3,String})
            XMu = fMu.X; VMucoefs = fMu.Vcoefs; SMu = fMu.S

            e1Mu = InnerProducts.compute_c1_tenop(VMucoefs,VMucoefs,GalerkinMatrices_v,SplinesDLRintegs_v)
            e2Mu = InnerProducts.compute_c2_tenop(VMucoefs,VMucoefs,GalerkinMatrices_v,SplinesDLRintegs_v)
            e6Mu = InnerProducts.compute_c2_tenop(XMu,XMu,FourierCoefsGradient_x)
            #r = size(SMu)[1]
            #e1Mu = zeros((3,r,r))
            #e2Mu = zeros((3,r,r))
            #e6Mu = zeros((3,r,r))

            f0 = Coefficients.compute_f0_tenop(fMu,SplinesDLRintegs_v,FourierCoefsPoisson_x;advection=advection_v)
            f1Mu = InnerProducts.compute_d3_tenop(XMu,XMu,f0)
            f1Mu = dropdims(f1Mu,dims=4) # size (3,rx,rx)
            #f1Mu = zeros((3,r,r))

            VMucoefs_in = VMucoefs
            e9Mu_Mu = InnerProducts.compute_d4_tenop(XMu,XMu,XMu)
            compute_rosenbluth_potentials_poiss_zeroinit!(PhiMuCoefs,PsiMuCoefs,VMucoefs,BoundaryTensorsPhi,BoundaryTensorsPsi,GalerkinMatrices_v,ConjGradParams_vMu)
            e11Mu_Mu = InnerProducts.compute_colltermMuChi_vproj_tenop(VMucoefs_in,PhiMuCoefs,PsiMuCoefs,GalerkinTensors_v)
            g6Mu_Mu = Coefficients.compute_g6_tenop(SMu,SMu,e9Mu_Mu,e11Mu_Mu)
            #g6Mu_Mu = zeros((r,r))
            CoefsSupdate = Structs.CoefficientsSupdate3D(e1Mu,e2Mu,e6Mu,f1Mu,g6Mu_Mu)

            return CoefsSupdate
        end

    ### Basis updates, 1D and 3D ###
        # Update X, 1D
        function updateX_fixedrank(fMu::Structs.fSVD1D,FourierCoefsGradient_x::Fourier.FourierCoefsGrad1D,
                                   CoefsXupdate::Structs.CoefficientsXupdate1D,integrator::Function,dt::Float64)

            SMu = fMu.S; XMu = fMu.X;
            kapMu = fMu.kap; mMu = fMu.m

            KMu = XMu*SMu
            KMunew = integrator(K_in->Kstep(K_in,FourierCoefsGradient_x,CoefsXupdate,kapMu,mMu),KMu,dt)
            QR_KMunew = LinearAlgebra.qr(KMunew)
            XMunew = Matrix(QR_KMunew.Q)
            M1Mu = XMunew'*XMu

            output = Structs.BasisUpdateOutput(XMunew,M1Mu)
            return output
        end

        # Update X, 3D
        function updateX_fixedrank(fMu::Structs.fSVD3D,FourierCoefsGradient_x::Fourier.FourierCoefsGrad3D,
                                   CoefsXupdate::Structs.CoefficientsXupdate3D,integrator::Function,dt::Float64,knudsInv::Float64)

            SMu = fMu.S; XMu = fMu.X;
            Nx = fMu.Nx; Ny = fMu.Ny; Nz = fMu.Nz; NxDom = fMu.NxDom; r = fMu.r
            kapMu = fMu.kap; mMu = fMu.m

            TensorOperations.@tensor KMu[m1,m2,m3,i2] := XMu[m1,m2,m3,i1] * SMu[i1,i2]
            KMunew = integrator(K_in->Kstep(K_in,FourierCoefsGradient_x,CoefsXupdate,kapMu,mMu,knudsInv),KMu,dt)
            KMunew = reshape(KMunew,(NxDom,r))
            QR_KMunew = LinearAlgebra.qr(KMunew)
            XMunew = Matrix(QR_KMunew.Q)
            M1Mu = XMunew'*reshape(XMu,(NxDom,r))
            XMunew = reshape(XMunew,(Nx,Ny,Nz,r))

            output = Structs.BasisUpdateOutput(XMunew,M1Mu)
            return output
        end

        function updateX_adaptrank(fMu::Structs.fSVD3D,FourierCoefsGradient_x::Fourier.FourierCoefsGrad3D,
                                   CoefsXupdate::Structs.CoefficientsXupdate3D,integrator::Function,dt::Float64,knudsInv::Float64)

            SMu = fMu.S; XMu = fMu.X;
            Nx = fMu.Nx; Ny = fMu.Ny; Nz = fMu.Nz; NxDom = fMu.NxDom; r = fMu.r
            kapMu = fMu.kap; mMu = fMu.m

            XMu_reshp = reshape(XMu,(NxDom,r))
            TensorOperations.@tensor KMu[m1,m2,m3,i2] := XMu[m1,m2,m3,i1] * SMu[i1,i2]
            KMunew = integrator(K_in->Kstep(K_in,FourierCoefsGradient_x,CoefsXupdate,kapMu,mMu,knudsInv),KMu,dt)
            KMunew = reshape(KMunew,(NxDom,r))
            KMunew = [KMunew XMu_reshp]
            QR_KMunew = LinearAlgebra.qr(KMunew)
            XMunew = Matrix(QR_KMunew.Q)
            M1Mu = XMunew'*reshape(XMu,(NxDom,r))
            XMunew = reshape(XMunew,(Nx,Ny,Nz,2*r))

            output = Structs.BasisUpdateOutput(XMunew,M1Mu)
            return output
        end

        # Update V, 1D
        function updateV_fixedrank(fMu::Structs.fSVD1D,GalerkinMatrices_v::mySplines.GalerkinMatrices1D,SplinesDLRintegs_vMu::mySplines.DynamicalLowRankIntegrals1D,
                                   CoefsVupdate::Structs.CoefficientsVupdate1D,integrator::Function,dt::Float64)

            SMu = fMu.S; VMucoefs = fMu.Vcoefs;
            kapMu = fMu.kap; mMu = fMu.m

            LMucoefs = VMucoefs*SMu'
            LMucoefsnew = integrator(Lcoefs_in->Lstep(Lcoefs_in,GalerkinMatrices_v,SplinesDLRintegs_vMu,CoefsVupdate,kapMu,mMu),LMucoefs,dt)
            (VMucoefsnew,_) = mySplines.qr(LMucoefsnew,GalerkinMatrices_v)
            M2Mu = InnerProducts.compute_c0(VMucoefsnew,VMucoefs,GalerkinMatrices_v)

            output = Structs.BasisUpdateOutput(VMucoefsnew,M2Mu)
            return output
        end

        # Update V, 3D
        function updateV_fixedrank(fMu::Structs.fSVD3D,GalerkinMatrices_v::mySplines.GalerkinMatrices3D,
                                   SplinesDLRintegs_v::mySplines.DynamicalLowRankIntegrals3D,CoefsVupdate::Structs.CoefficientsVupdate3D,
                                   integrator::Function,dt::Float64,knudsInv::Float64)

            SMu = fMu.S; VMucoefs = fMu.Vcoefs;
            kapMu = fMu.kap; mMu = fMu.m

            TensorOperations.@tensor LMucoefs[n1,n2,n3,i1] := VMucoefs[n1,n2,n3,i2] * SMu[i1,i2]
            LMucoefsnew = deepcopy(LMucoefs)

            LMucoefs_in = LMucoefs
            LMucoefsnew = integrator(Lcoefs_input->Lstep(Lcoefs_input,GalerkinMatrices_v,SplinesDLRintegs_v,CoefsVupdate,kapMu,mMu,knudsInv),LMucoefs_in,dt)
            (VMucoefsnew,_) = mySplines.qr(LMucoefsnew,GalerkinMatrices_v)
            M2Mu = InnerProducts.compute_c0_tenop(VMucoefsnew,VMucoefs,GalerkinMatrices_v)

            output = Structs.BasisUpdateOutput(VMucoefsnew,M2Mu)
            return output
        end

        function updateV_adaptrank(fMu::Structs.fSVD3D,GalerkinMatrices_v::mySplines.GalerkinMatrices3D,
                                   SplinesDLRintegs_v::mySplines.DynamicalLowRankIntegrals3D,CoefsVupdate::Structs.CoefficientsVupdate3D,
                                   integrator::Function,dt::Float64,knudsInv::Float64)

            SMu = fMu.S; VMucoefs = fMu.Vcoefs;
            kapMu = fMu.kap; mMu = fMu.m
                
            TensorOperations.@tensor LMucoefs[n1,n2,n3,i1] := VMucoefs[n1,n2,n3,i2] * SMu[i1,i2]
            LMucoefsnew = deepcopy(LMucoefs)
                
            LMucoefs_in = LMucoefs
            LMucoefsnew = integrator(Lcoefs_input->Lstep(Lcoefs_input,GalerkinMatrices_v,SplinesDLRintegs_v,CoefsVupdate,kapMu,mMu,knudsInv),LMucoefs_in,dt)
            LMucoefsnew = [LMucoefsnew;;;;VMucoefs]
            (VMucoefsnew,_) = mySplines.qr(LMucoefsnew,GalerkinMatrices_v)
            M2Mu = InnerProducts.compute_c0_tenop(VMucoefsnew,VMucoefs,GalerkinMatrices_v)
                
            output = Structs.BasisUpdateOutput(VMucoefsnew,M2Mu)
            return output
        end

        # Update S, 1D and 3D
        function updateS(fMu::Structs.fSVD,CoefsSupdate::Structs.CoefficientsSupdate,integrator::Function,dt::Float64,knudsInv::Float64)

            SMu = fMu.S
            kapMu = fMu.kap; mMu = fMu.m

            SMunew = integrator(S_in->Sstep_BUG(S_in,CoefsSupdate,kapMu,mMu,knudsInv),SMu,dt)

            return SMunew
        end

    ### K-, L- and S-steps, 1D and 3D ###
        # K-step, 1D
        function Kstep(KMu::AbstractMatrix{Float64},FourierCoefsGradient_x::Fourier.FourierCoefsGrad1D,
                       CoefsXupdate::Structs.CoefficientsXupdate1D,kapMu::Int64,mMu::Float64)

            e1Mu = CoefsXupdate.e1Mu
            e2Mu = CoefsXupdate.e2Mu
            f0 = CoefsXupdate.f0

            gradKMu = Derivatives.compute_grad(KMu,FourierCoefsGradient_x) # shape (N,rv)
            term1 = gradKMu*e1Mu'
            term2 = (KMu.*f0)*e2Mu'

            rhs = -term1 .- kapMu/mMu*term2
            return rhs
        end

        # K-step, 3D
        function Kstep(KMu::AbstractArray{Float64,4},FourierCoefsGradient_x::Fourier.FourierCoefsGrad3D,
                       CoefsXupdate::Structs.CoefficientsXupdate3D,kapMu::Int64,mMu::Float64,knudsInv::Float64)

            (Nx,Ny,Nz,r) = size(KMu)
            KMu_f0 = zeros((Nx,Ny,Nz,3,r))

            e1Mu = CoefsXupdate.e1Mu
            e2Mu = CoefsXupdate.e2Mu
            f0 = PermutedDimsArray(CoefsXupdate.f0,[2,3,4,1]) # shape (Nx,Ny,Nz,3)

            gradKMu = Derivatives.compute_grad(KMu,FourierCoefsGradient_x) # shape (3,Nx,Ny,Nz,rv)
            term1 = contract(gradKMu,[1,5],e1Mu,[1,3]) # shape (Nx,Ny,Nz,rv)
            for j2 = 1:r
                KMu_f0[:,:,:,:,j2] = KMu[:,:,:,j2].*f0
            end
            term2 = (kapMu/mMu)*contract(KMu_f0,[4,5],e2Mu,[1,3]) # shape (Nx,Ny,Nz,rv)
            g0Mu_Mu = CoefsXupdate.g0Mu_Mu
            term3 = (kapMu*kapMu/mMu)*g0Mu_Mu # shape (Nx,Ny,Nz,rv)

            rhs = -term1 .- term2 .+ knudsInv*term3
            return rhs
        end

        # L-step, 1D
        function Lstep(LMucoefs::AbstractMatrix{Float64},GalerkinMatrices_v::mySplines.GalerkinMatrices1D,
                       SplinesDLRintegs_v::mySplines.DynamicalLowRankIntegrals1D,CoefsVupdate::Structs.CoefficientsVupdate1D,
                       kapMu::Int64,mMu::Float64)

            M = GalerkinMatrices_v.M00
            b1 = SplinesDLRintegs_v.b1
            b2 = SplinesDLRintegs_v.b2
            e6Mu = CoefsVupdate.e6Mu
            f1Mu = CoefsVupdate.f1Mu

            term1 = (b1*LMucoefs)*e6Mu'
            term2 = (b2*LMucoefs)*f1Mu'

            rhs = -term1 .- kapMu/mMu*term2
            Minvrhs = M\rhs
            return Minvrhs
        end

        # L-step, 3D
        function Lstep(LMucoefs::AbstractArray{Float64,4},GalerkinMatrices_v::mySplines.GalerkinMatrices3D,
                       SplinesDLRintegs_v::mySplines.DynamicalLowRankIntegrals3D,CoefsVupdate::Structs.CoefficientsVupdate3D,
                       kapMu::Int64,mMu::Float64,knudsInv::Float64)

            (Nvx,Nvy,Nvz,r) = size(LMucoefs)
            b1LMucoefs = zeros((3,Nvx,Nvy,Nvz,r))
            b2LMucoefs = zeros((3,Nvx,Nvy,Nvz,r))

            Mvx = GalerkinMatrices_v.Mcomp1_00
            Mvy = GalerkinMatrices_v.Mcomp2_00
            Mvz = GalerkinMatrices_v.Mcomp3_00
            b1vx = SplinesDLRintegs_v.b1comp1
            b1vy = SplinesDLRintegs_v.b1comp2
            b1vz = SplinesDLRintegs_v.b1comp3
            b2vx = SplinesDLRintegs_v.b2comp1
            b2vy = SplinesDLRintegs_v.b2comp2
            b2vz = SplinesDLRintegs_v.b2comp3

            e6Mu = CoefsVupdate.e6Mu
            f1Mu = CoefsVupdate.f1Mu

            b1LMucoefs[1,:,:,:,:] = mySplines.spttm(LMucoefs,b1vx,Mvy,Mvz)
            b1LMucoefs[2,:,:,:,:] = mySplines.spttm(LMucoefs,Mvx,b1vy,Mvz)
            b1LMucoefs[3,:,:,:,:] = mySplines.spttm(LMucoefs,Mvx,Mvy,b1vz)
            term1 = contract(b1LMucoefs,[1,5],e6Mu,[1,3]) # shape (Nvx,Nvy,Nvz,rx)
            b2LMucoefs[1,:,:,:,:] = mySplines.spttm(LMucoefs,b2vx,Mvy,Mvz)
            b2LMucoefs[2,:,:,:,:] = mySplines.spttm(LMucoefs,Mvx,b2vy,Mvz)
            b2LMucoefs[3,:,:,:,:] = mySplines.spttm(LMucoefs,Mvx,Mvy,b2vz)
            term2 = (kapMu/mMu)*contract(b2LMucoefs,[1,5],f1Mu,[1,3]) # shape (Nvx,Nvy,Nvz,rx)
            g1Mu_Mu = CoefsVupdate.g1Mu_Mu
            term3 = (kapMu*kapMu/mMu)*g1Mu_Mu # shape (Nvx,Nvy,Nvz,rx)

            rhs = -term1 .- term2 .+ knudsInv*term3
            Minvrhs = mySplines.sptdm(rhs,Mvx,Mvy,Mvz)
            return Minvrhs
        end

        # S-step, 1D
        function Sstep_BUG(SMu::AbstractMatrix{Float64},CoefsSupdate::Structs.CoefficientsSupdate1D,
                           kapMu::Int64,mMu::Float64)

            e1Mu = CoefsSupdate.e1Mu
            e2Mu = CoefsSupdate.e2Mu
            e6Mu = CoefsSupdate.e6Mu
            f1Mu = CoefsSupdate.f1Mu

            term1 = e6Mu*SMu*e1Mu'
            term2 = f1Mu*SMu*e2Mu'

            rhs = -term1 .- kapMu/mMu*term2
            return rhs
        end

        # S-step, 3D
        function Sstep_BUG(SMu::Matrix{Float64},CoefsSupdate::Structs.CoefficientsSupdate3D,
                           kapMu::Int64,mMu::Float64,knudsInv::Float64)

            e1Mu = CoefsSupdate.e1Mu
            e2Mu = CoefsSupdate.e2Mu
            e6Mu = CoefsSupdate.e6Mu
            f1Mu = CoefsSupdate.f1Mu

            Se6Mu = ttm(e6Mu,transpose(SMu),3) # shape (3,rx,rv)
            term1 = contract(Se6Mu,[1,3],e1Mu,[1,3]) # shape (rx,rv)
            Sf1Mu = ttm(f1Mu,transpose(SMu),3) # shape (3,rx,rv)
            term2 = (kapMu/mMu)*contract(Sf1Mu,[1,3],e2Mu,[1,3]) # shape (rx,rv)
            g2Mu_Mu = CoefsSupdate.g2Mu_Mu
            term3 = (kapMu*kapMu/mMu)*g2Mu_Mu # shape (rx,rv)

            rhs = -term1 .- term2 .+ knudsInv*term3
            return rhs
        end

    ### OTHER FUNCTIONS ###
    function truncate_singular_values!(f::Structs.fSVD3D_Rosbluth,truncsvd_tol::Float64)

        S = f.S; X = f.X; Vcoefs = f.Vcoefs
        phicoefs = f.phicoefs; psicoefs = f.psicoefs

        (Strunc,Xtrunc,Vcoefstrunc,phicoefstrunc,psicoefstrunc) = truncate_singular_values(S,X,Vcoefs,phicoefs,psicoefs,truncsvd_tol)
        rtrunc = size(Strunc)[1]
        f.r = rtrunc
        f.X = Xtrunc
        f.Vcoefs = Vcoefstrunc
        f.S = Strunc
        f.phicoefs = phicoefstrunc
        f.psicoefs = psicoefstrunc

    end

    function truncate_singular_values(S::Matrix{Float64},X::Array{Float64,4},V::Array{Float64,4},truncsvd_tol::Float64)

        (Strunc,Ptrunc,Qtrunc) = truncate_singular_values(S;tolerance=truncsvd_tol)
        TensorOperations.@tensor begin
            Xtrunc[m1,m2,m3,r] := X[m1,m2,m3,s] * Ptrunc[s,r]
            Vtrunc[n1,n2,n3,r] := V[n1,n2,n3,s] * Qtrunc[s,r]
        end

        return (Strunc,Xtrunc,Vtrunc)
    end

    function truncate_singular_values(S::Matrix{Float64},X::Array{Float64,4},V::Array{Float64,4},phi::Array{Float64,4},psi::Array{Float64,4},truncsvd_tol::Float64)

        (Strunc,Ptrunc,Qtrunc) = truncate_singular_values(S;tolerance=truncsvd_tol)
        TensorOperations.@tensor begin
            Xtrunc[m1,m2,m3,r] := X[m1,m2,m3,s] * Ptrunc[s,r] 
            Vtrunc[n1,n2,n3,r] := V[n1,n2,n3,s] * Qtrunc[s,r] 
            phitrunc[n1,n2,n3,r] := phi[n1,n2,n3,s] * Qtrunc[s,r]
            psitrunc[n1,n2,n3,r] := psi[n1,n2,n3,s] * Qtrunc[s,r]
        end

        return (Strunc,Xtrunc,Vtrunc,phitrunc,psitrunc)
    end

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
    phi_kernel(x1::Vector{Float64},y1::Float64,z1::Vector{Float64},x2::Vector{Float64},y2::Vector{Float64},z2::Vector{Float64},epsl::Float64) = permutedims(phi_kernel(x1,z1,y1,x2,z2,y2,epsl),[1,2,3,5,4])
    phi_kernel(x1::Float64,y1::Vector{Float64},z1::Vector{Float64},x2::Vector{Float64},y2::Vector{Float64},z2::Vector{Float64},epsl::Float64) = permutedims(phi_kernel(y1,z1,x1,y2,z2,x2,epsl),[1,2,5,3,4])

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
    psi_kernel(x1::Vector{Float64},y1::Float64,z1::Vector{Float64},x2::Vector{Float64},y2::Vector{Float64},z2::Vector{Float64},epsl::Float64) = permutedims(psi_kernel(x1,z1,y1,x2,z2,y2,epsl),[1,2,3,5,4])
    psi_kernel(x1::Float64,y1::Vector{Float64},z1::Vector{Float64},x2::Vector{Float64},y2::Vector{Float64},z2::Vector{Float64},epsl::Float64) = permutedims(psi_kernel(y1,z1,x1,y2,z2,x2,epsl),[1,2,5,3,4])

    function compute_rosenbluth_potentials_poiss(Vcoefs::Matrix{Float64},GalerkinMatrices_v::mySplines.GalerkinMatrices1D)

        M = GalerkinMatrices_v.M00
        S = GalerkinMatrices_v.M11

        rhs = M*Vcoefs
        phicoefs = -S\rhs
        rhs = M*phicoefs
        psicoefs = -S\rhs

        return (phicoefs,psicoefs)
    end

    function compute_rosenbluth_potentials_poiss_zeroinit!(PhiCoefs::Structs.RosbluthCoefs,PsiCoefs::Structs.RosbluthCoefs,Vcoefs::Array{Float64,4},BoundTensorsPhi::InhomoDirichlet.BoundaryTensors3D,
                                                           BoundTensorsPsi::InhomoDirichlet.BoundaryTensors3D,GalerkinMatrices::mySplines.GalerkinMatrices3D,ConjGradParams::mySplines.ConjugateGradientParameters)

        phicoefs_init = ConjGradParams.phicoefs_init
        psicoefs_init = ConjGradParams.psicoefs_init
        apply_op_phi = ConjGradParams.apply_operator_phi
        apply_op_psi = ConjGradParams.apply_operator_psi
        @assert apply_op_phi == apply_op_psi # only Poisson equations for both phi and psi are supported (no biharmonic equation for psi)
        tolerance = ConjGradParams.tolerance
        max_iterations = ConjGradParams.max_iterations

        compute_rosenbluth_potentials_poiss!(PhiCoefs,PsiCoefs,Vcoefs,BoundTensorsPhi,BoundTensorsPsi,GalerkinMatrices,phicoefs_init,psicoefs_init,apply_op_phi,apply_op_psi,tolerance,max_iterations)
    end

    function compute_rosenbluth_potentials_poiss_updateinit!(phicoefs::Array{Float64,4},psicoefs::Array{Float64,4},Vcoefs::Array{Float64,4},BoundTensorsPhi::InhomoDirichlet.BoundaryTensors3D,
                                                             BoundTensorsPsi::InhomoDirichlet.BoundaryTensors3D,GalerkinMatrices::mySplines.GalerkinMatrices3D,ConjGradParams::mySplines.ConjugateGradientParameters)

        phicoefs_init = ConjGradParams.phicoefs_init
        psicoefs_init = ConjGradParams.psicoefs_init
        apply_op_phi = ConjGradParams.apply_operator_phi
        apply_op_psi = ConjGradParams.apply_operator_psi
        @assert apply_op_phi == apply_op_psi
        tolerance = ConjGradParams.tolerance
        max_iterations = ConjGradParams.max_iterations

        compute_rosenbluth_potentials_poiss!(phicoefs,psicoefs,Vcoefs,BoundTensorsPhi,BoundTensorsPsi,GalerkinMatrices,phicoefs_init,psicoefs_init,apply_op_phi,apply_op_psi,tolerance,max_iterations)
        phicoefs_init = phicoefs
        psicoefs_init = psicoefs
        return 
    end

    function compute_rosenbluth_potentials_poiss!(phicoefs::Array{Float64,4},psicoefs::Array{Float64,4},Vcoefs::Array{Float64,4},BoundTensorsPhi::InhomoDirichlet.BoundaryTensors3D,BoundTensorsPsi::InhomoDirichlet.BoundaryTensors3D,
                                                  GalerkinMatrices::mySplines.GalerkinMatrices3D,phicoefs_init::Array{Float64,4},psicoefs_init::Array{Float64,4},apply_op_phi::Function,apply_op_psi::Function,cg_tol::Float64,cg_maxiters::Int64)

        (N1,N2,N3,_) = size(Vcoefs)

        M1 = GalerkinMatrices.Mcomp1_00
        M2 = GalerkinMatrices.Mcomp2_00
        M3 = GalerkinMatrices.Mcomp3_00
        M1_in = view(M1, 2:N1-1, :)
        M2_in = view(M2, 2:N2-1, :)
        M3_in = view(M3, 2:N3-1, :)

        # Compute boundary coefficients, store in the boundary entries of phicoefs and psicoefs,
        # then solve the inhomogoneous poisson equations for the inner coefficients.
        # Note that phicoefs and psicoefs are overwritten
        factor = -1
        InhomoDirichlet.compute_boundcoefs!(phicoefs,Vcoefs,BoundTensorsPhi,GalerkinMatrices,factor)
        rhs_ininin = -mySplines.spttm(Vcoefs,M1_in,M2_in,M3_in)
        InhomoDirichlet.solve_inhomogenous_poisson!(phicoefs,rhs_ininin,GalerkinMatrices,phicoefs_init,apply_op_phi,cg_tol,cg_maxiters)

        factor = -1/2
        InhomoDirichlet.compute_boundcoefs!(psicoefs,Vcoefs,BoundTensorsPsi,GalerkinMatrices,factor)
        rhs_ininin = -mySplines.spttm(phicoefs,M1_in,M2_in,M3_in)
        InhomoDirichlet.solve_inhomogenous_poisson!(psicoefs,rhs_ininin,GalerkinMatrices,psicoefs_init,apply_op_psi,cg_tol,cg_maxiters)
    end

end
