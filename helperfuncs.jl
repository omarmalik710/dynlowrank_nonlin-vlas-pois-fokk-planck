module HelperFuncs
    using ..LinearAlgebra
    using ..TensorToolbox
    using ..Fourier
    using ..InnerProducts
    using ..Coefficients
    using ..mySplines
    using ..Structs
    using ..Polynomials
    using ..SpecialPolynomials
    using ..TensorOperations

    function computeEnergy(f::Structs.fSVD3D,xDomain::Structs.xDomain3D,SplinesDLRintegs_v::mySplines.DynamicalLowRankIntegrals3D,FourierCoefsPoisson_x::Fourier.FourierCoefsPoiss3D)
        dxDom = xDomain.dDom

        f0Mu = Coefficients.compute_f0_tenop(f,SplinesDLRintegs_v,FourierCoefsPoisson_x)
        energy_Esq = dropdims(sum(f0Mu.^2,dims=(2,3,4))*dxDom)

        return energy_Esq
    end

    # Computes the L2 norm of the difference f1-f2. Makes use of orthonormality of X1,X2 and V1coefs,V2coefs
    function computeL2Error_v2(f1::Structs.fSVD3D,f2::Structs.fSVD3D,xDomain3D::Structs.xDomain3D,GalerkinMatrices_v::mySplines.GalerkinMatrices3D)
        X1 = f1.X; V1coefs = f1.Vcoefs; S1 = f1.S
        X2 = f2.X; V2coefs = f2.Vcoefs; S2 = f2.S
        dxDom = xDomain3D.dDom

        TensorOperations.@tensor Mx12[i1,j1] := X1[k1,k2,k3,i1] * X2[k1,k2,k3,j1]
        Mv12 = InnerProducts.compute_c0_tenop(V1coefs,V2coefs,GalerkinMatrices_v)
        L2error = sum(S1.^2) + sum(S2.^2) - 2*sum((Mx12'*S1).*(S2*Mv12'))

        # Multiply by dxDom because X1,X2 are orthonormal with respect to the
        # standard inner product for vectors instead of functions.
        # (Note: V1coefs,V2coefs are orthonormal with respect to the inner product
        # induced by the mass matrices, so no further multiplication with discretization
        # widths in velocity is needed)
        L2error = sqrt(abs(L2error*dxDom))
        return L2error
    end

    function compute_vprojection(f::Structs.fSVD3D,xdomain::Structs.xDomain3D)
        X = f.X; Vcoefs = f.Vcoefs; S = f.S; phicoefs = f.phicoefs; psicoefs = f.psicoefs
        dx = xdomain.dcomp1; dy = xdomain.dcomp2; dz = xdomain.dcomp3
        Lx = xdomain.Lcomp1; Ly = xdomain.Lcomp2; Lz = xdomain.Lcomp3
        rank = f.r

        Xinteg = dropdims(sum(X,dims=(1,2,3))*(dx*dy*dz)/(Lx*Ly*Lz))
        if rank == 1
            f_vprojcoefs   = (Xinteg[1] * S[1,1]) * Vcoefs[:,:,:,1]
            phi_vprojcoefs = (Xinteg[1] * S[1,1]) * phicoefs[:,:,:,1]
            psi_vprojcoefs = (Xinteg[1] * S[1,1]) * psicoefs[:,:,:,1]
        else
            TensorOperations.@tensor begin
                f_vprojcoefs[n1,n2,n3]   := (Xinteg[i1] * S[i1,i2]) * Vcoefs[n1,n2,n3,i2]
                phi_vprojcoefs[n1,n2,n3] := (Xinteg[i1] * S[i1,i2]) * phicoefs[n1,n2,n3,i2]
                psi_vprojcoefs[n1,n2,n3] := (Xinteg[i1] * S[i1,i2]) * psicoefs[n1,n2,n3,i2]
            end
        end

        return (f_vprojcoefs,phi_vprojcoefs,psi_vprojcoefs)
    end

    function compute_xvprojection(f::Structs.fSVD3D,xdomain::Structs.xDomain3D,SplinesDLRintegs_v::mySplines.DynamicalLowRankIntegrals3D)
        X = f.X; Vcoefs = f.Vcoefs; S = f.S
        dy = xdomain.dcomp2; dz = xdomain.dcomp3
        Ly = xdomain.Lcomp2; Lz = xdomain.Lcomp3
        b0vz = SplinesDLRintegs_v.b0comp3

        yzprojS = dropdims(sum(X,dims=(2,3))*(dy*dz)/(Ly*Lz)) * S
        TensorOperations.@tensor f_xvprojcoefs[m1,n1,n2,n3] := yzprojS[m1,i2] * (Vcoefs[n1,n2,l3,i2] * b0vz[n3,l3])
        f_xvprojcoefs = dropdims(f_xvprojcoefs)
        return f_xvprojcoefs
    end
end