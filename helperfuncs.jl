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

    # Integrals ∫ E_d(x)² dx of the squared electric field for the components d = x, y, z, size (3,), by the trapezoidal rule. The electric
    # energy is half the sum of the three values
    function computeEnergy(f::Structs.fSVD3D,xDomain::Structs.xDomain3D,SplinesDLRintegs_v::mySplines.DynamicalLowRankIntegrals3D,FourierCoefsPoisson_x::Fourier.FourierCoefsPoiss3D)
        dxDom = xDomain.dDom

        E = Coefficients.compute_E_tenop(f,SplinesDLRintegs_v,FourierCoefsPoisson_x)
        energy_Esq = dropdims(sum(E.^2,dims=(2,3,4))*dxDom)

        return energy_Esq
    end

    # L2 norm over x and v of the difference f1-f2. Makes use of the orthonormality of X1, X2 and V1coefs, V2coefs (formula in the section
    # on linear Landau damping, with f1 = f(t_n), f2 = f(t_{n-1})): the square is Σ|S1|² + Σ|S2|² - 2 Σ (Mᵀ S1) (S2 Nᵀ) with M = <X1,X2>, N = <V1,V2>
    function computeL2Error_v2(f1::Structs.fSVD3D,f2::Structs.fSVD3D,xDomain3D::Structs.xDomain3D,GalerkinMatrices_v::mySplines.GalerkinMatrices3D)
        X1 = f1.X; V1coefs = f1.Vcoefs; S1 = f1.S
        X2 = f2.X; V2coefs = f2.Vcoefs; S2 = f2.S
        dxDom = xDomain3D.dDom

        TensorOperations.@tensor M[i1,j1] := X1[m1,m2,m3,i1] * X2[m1,m2,m3,j1]
        N = InnerProducts.compute_e0_tenop(V1coefs,V2coefs,GalerkinMatrices_v)
        L2error = sum(S1.^2) + sum(S2.^2) - 2*sum((M'*S1).*(S2*N'))

        # Multiply by dxDom because X1,X2 are orthonormal with respect to the
        # standard inner product for vectors instead of functions.
        # (Note: V1coefs,V2coefs are orthonormal with respect to the inner product
        # induced by the mass matrices, so no further multiplication with discretization
        # widths in velocity is needed)
        L2error = sqrt(abs(L2error*dxDom))
        return L2error
    end

    # B-spline coefficients of the averages over x of f, φ and ψ, e.g. 1/|Ω_x| ∫f dx = Σ_{i1,i2} (1/|Ω_x| ∫X_{i1} dx) S_{i1,i2} V_{i2}(v), each of size
    # (Nvx,Nvy,Nvz)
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
                f_vprojcoefs[l1,l2,l3]   := (Xinteg[i1] * S[i1,i2]) * Vcoefs[l1,l2,l3,i2]
                phi_vprojcoefs[l1,l2,l3] := (Xinteg[i1] * S[i1,i2]) * phicoefs[l1,l2,l3,i2]
                psi_vprojcoefs[l1,l2,l3] := (Xinteg[i1] * S[i1,i2]) * psicoefs[l1,l2,l3,i2]
            end
        end

        return (f_vprojcoefs,phi_vprojcoefs,psi_vprojcoefs)
    end

    # Projection of f onto (x,v_x,v_y): average over y and z, integral over v_z. The result contains grid values in x and B-spline
    # coefficients in v_x and v_y, size (Nx,Nvx,Nvy)
    function compute_xvprojection(f::Structs.fSVD3D,xdomain::Structs.xDomain3D,SplinesDLRintegs_v::mySplines.DynamicalLowRankIntegrals3D)
        X = f.X; Vcoefs = f.Vcoefs; S = f.S
        dy = xdomain.dcomp2; dz = xdomain.dcomp3
        Ly = xdomain.Lcomp2; Lz = xdomain.Lcomp3
        intBvz = SplinesDLRintegs_v.intBcomp3

        yzprojS = dropdims(sum(X,dims=(2,3))*(dy*dz)/(Ly*Lz)) * S
        TensorOperations.@tensor f_xvprojcoefs[m1,l1,l2,q3] := yzprojS[m1,i2] * (Vcoefs[l1,l2,l3,i2] * intBvz[q3,l3])
        f_xvprojcoefs = dropdims(f_xvprojcoefs)
        return f_xvprojcoefs
    end
end