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

    function computeEnergy(E::Array{Float64,4},xDomain::Structs.xDomain3D)

        dxDom = xDomain.dDom
        energy_Esq = dropdims(sum(E.^2,dims=(2,3,4))*dxDom)

        return energy_Esq
    end

    function computeEnergy(f::Structs.fSVD3D,xDomain::Structs.xDomain3D,vDomain::Structs.vDomain3D,FourierCoefsPoisson::Fourier.FourierCoefsPoiss3D)

        dvDom = vDomain.dDom
        S = f.S; X = f.X; V = f.V
        SX = ttm(X,transpose(S),4) # shape (Nx,Ny,Nz,rv)
        rhoV = dropdims(sum(V,dims=(1,2,3))*dvDom,dims=(1,2)) # shape (1,rv)
        rho = ttm(SX,rhoV,4) # shape (Nx,Ny,Nz,1)
        E = dropdims(Fourier.solve_poissonFourier3D(rho,FourierCoefsPoisson)) # shape (3,Nx,Ny,Nz)
        energy_Esq = computeEnergy(E,xDomain)

        return energy_Esq
    end

    function computeEnergy(f::Structs.fSVD1D,xDomain::Structs.xDomain1D,SplinesDLRintegs_v::mySplines.DynamicalLowRankIntegrals1D,FourierCoefsPoisson_x::Fourier.FourierCoefsPoiss1D)
        dx = xDomain.dx

        f0Mu = Coefficients.compute_f0(f,SplinesDLRintegs_v,FourierCoefsPoisson_x)
        energy_Esq = dropdims(sum(f0Mu.^2,dims=1)*dx)

        return energy_Esq[1]
    end

    function computeEnergy(f::Structs.fSVD3D,xDomain::Structs.xDomain3D,SplinesDLRintegs_v::mySplines.DynamicalLowRankIntegrals3D,FourierCoefsPoisson_x::Fourier.FourierCoefsPoiss3D)
        dxDom = xDomain.dDom

        f0Mu = Coefficients.compute_f0_tenop(f,SplinesDLRintegs_v,FourierCoefsPoisson_x)
        energy_Esq = dropdims(sum(f0Mu.^2,dims=(2,3,4))*dxDom)

        return energy_Esq
    end

    function computeL2Error(f1::Structs.fSVD3D,f2::Structs.fSVD3D,xDomain3D::Structs.xDomain3D,GalerkinMatrices_v::mySplines.GalerkinMatrices3D)
        X1 = f1.X; V1coefs = f1.Vcoefs; S1 = f1.S
        X2 = f2.X; V2coefs = f2.Vcoefs; S2 = f2.S
        dxDom = xDomain3D.dDom

        TensorOperations.@tensor Mx1[i1,j1] := X1[k1,k2,k3,i1] * X1[k1,k2,k3,j1]
        TensorOperations.@tensor Mx2[i1,j1] := X2[k1,k2,k3,i1] * X2[k1,k2,k3,j1]
        TensorOperations.@tensor Mx12[i1,j1] := X1[k1,k2,k3,i1] * X2[k1,k2,k3,j1]
        Mx1 = Mx1*dxDom; Mx2 = Mx2*dxDom; Mx12 = Mx12*dxDom

        Mv1 = InnerProducts.compute_c0_tenop(V1coefs,V1coefs,GalerkinMatrices_v)
        Mv2 = InnerProducts.compute_c0_tenop(V2coefs,V2coefs,GalerkinMatrices_v)
        Mv12 = InnerProducts.compute_c0_tenop(V1coefs,V2coefs,GalerkinMatrices_v)

        TensorOperations.@tensor L2error[] := (Mx1[i1,j1]*S1[i1,i2])*(Mv1[i2,j2]*S1[j1,j2]) +
                                              (Mx2[i1,j1]*S2[i1,i2])*(Mv2[i2,j2]*S2[j1,j2]) -
                                              2*(Mx12[i1,j1]*S1[i1,i2])*(Mv12[i2,j2]*S2[j1,j2])
        L2error = sqrt(abs(L2error[1]))
        return L2error
    end

    # Variant of computeL2Error that makes use of orthonormality of X1,X2 and V1coefs,V2coefs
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

    function compute_vprojection(f::Structs.fSVD3D_Rosbluth,xdomain::Structs.xDomain3D)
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

    function compute_vprojection(f::Structs.fSVD3D_RosbluthDerivs,xdomain::Structs.xDomain3D)
        X = f.X; Vcoefs = f.Vcoefs; S = f.S
        GradPhiCoefs = f.GradPhiCoefs; HessPsiCoefs = f.HessPsiCoefs
        (f_vprojcoefs,GradPhi_vProjCoefs,HessPsi_vProjCoefs) = compute_vprojection(X,Vcoefs,S,GradPhiCoefs,HessPsiCoefs,xdomain)
        return (f_vprojcoefs,GradPhi_vProjCoefs,HessPsi_vProjCoefs)
    end

    function compute_vprojection(X::AbstractArray{Float64,4},Vcoefs::AbstractArray{Float64,4},S::AbstractMatrix{Float64},GradPhiCoefs::Structs.GradPhiCoefs,HessPsiCoefs::Structs.HessPsiCoefs_Symm,xdomain::Structs.xDomain3D)
        dx = xdomain.dcomp1; dy = xdomain.dcomp2; dz = xdomain.dcomp3
        Lx = xdomain.Lcomp1; Ly = xdomain.Lcomp2; Lz = xdomain.Lcomp3
        rank = size(S)[1]

        Xinteg = dropdims(sum(X,dims=(1,2,3))*(dx*dy*dz)/(Lx*Ly*Lz))
        if rank == 1
            f_vprojcoefs         = (Xinteg[1] * S[1,1]) * Vcoefs[:,:,:,1]
            gradphi1_vprojcoefs  = (Xinteg[1] * S[1,1]) * GradPhiCoefs.gradphi1coefs[:,:,:,1]
            gradphi2_vprojcoefs  = (Xinteg[1] * S[1,1]) * GradPhiCoefs.gradphi2coefs[:,:,:,1]
            gradphi3_vprojcoefs  = (Xinteg[1] * S[1,1]) * GradPhiCoefs.gradphi3coefs[:,:,:,1]
            hesspsi11_vprojcoefs = (Xinteg[1] * S[1,1]) * HessPsiCoefs.hesspsi11coefs[:,:,:,1]
            hesspsi12_vprojcoefs = (Xinteg[1] * S[1,1]) * HessPsiCoefs.hesspsi12coefs[:,:,:,1]
            hesspsi13_vprojcoefs = (Xinteg[1] * S[1,1]) * HessPsiCoefs.hesspsi13coefs[:,:,:,1]
            hesspsi22_vprojcoefs = (Xinteg[1] * S[1,1]) * HessPsiCoefs.hesspsi22coefs[:,:,:,1]
            hesspsi23_vprojcoefs = (Xinteg[1] * S[1,1]) * HessPsiCoefs.hesspsi23coefs[:,:,:,1]
            hesspsi33_vprojcoefs = (Xinteg[1] * S[1,1]) * HessPsiCoefs.hesspsi33coefs[:,:,:,1]
        else
            TensorOperations.@tensor begin
                f_vprojcoefs[n1,n2,n3]         := (Xinteg[i1] * S[i1,i2]) * Vcoefs[n1,n2,n3,i2]
                gradphi1_vprojcoefs[n1,n2,n3]  := (Xinteg[i1] * S[i1,i2]) * GradPhiCoefs.gradphi1coefs[n1,n2,n3,i2]
                gradphi2_vprojcoefs[n1,n2,n3]  := (Xinteg[i1] * S[i1,i2]) * GradPhiCoefs.gradphi2coefs[n1,n2,n3,i2]
                gradphi3_vprojcoefs[n1,n2,n3]  := (Xinteg[i1] * S[i1,i2]) * GradPhiCoefs.gradphi3coefs[n1,n2,n3,i2]
                hesspsi11_vprojcoefs[n1,n2,n3] := (Xinteg[i1] * S[i1,i2]) * HessPsiCoefs.hesspsi11coefs[n1,n2,n3,i2]
                hesspsi12_vprojcoefs[n1,n2,n3] := (Xinteg[i1] * S[i1,i2]) * HessPsiCoefs.hesspsi12coefs[n1,n2,n3,i2]
                hesspsi13_vprojcoefs[n1,n2,n3] := (Xinteg[i1] * S[i1,i2]) * HessPsiCoefs.hesspsi13coefs[n1,n2,n3,i2]
                hesspsi22_vprojcoefs[n1,n2,n3] := (Xinteg[i1] * S[i1,i2]) * HessPsiCoefs.hesspsi22coefs[n1,n2,n3,i2]
                hesspsi23_vprojcoefs[n1,n2,n3] := (Xinteg[i1] * S[i1,i2]) * HessPsiCoefs.hesspsi23coefs[n1,n2,n3,i2]
                hesspsi33_vprojcoefs[n1,n2,n3] := (Xinteg[i1] * S[i1,i2]) * HessPsiCoefs.hesspsi33coefs[n1,n2,n3,i2]
            end
        end
        GradPhi_vProjCoefs = Structs.GradPhiCoefs(gradphi1_vprojcoefs,gradphi2_vprojcoefs,gradphi3_vprojcoefs)
        HessPsi_vProjCoefs = Structs.HessPsiCoefs_Symm(hesspsi11_vprojcoefs,hesspsi12_vprojcoefs,hesspsi13_vprojcoefs,
                                                       hesspsi22_vprojcoefs,hesspsi23_vprojcoefs,hesspsi33_vprojcoefs)

        return (f_vprojcoefs,GradPhi_vProjCoefs,HessPsi_vProjCoefs)
    end

    function compute_vprojection(X::AbstractArray{Float64,4},Vcoefs::AbstractArray{Float64,4},S::AbstractMatrix{Float64},GradPhiCoefs::Structs.GradPhiCoefs,HessPsiCoefs::Structs.HessPsiCoefs_NoSymm,xdomain::Structs.xDomain3D)
        dx = xdomain.dcomp1; dy = xdomain.dcomp2; dz = xdomain.dcomp3
        Lx = xdomain.Lcomp1; Ly = xdomain.Lcomp2; Lz = xdomain.Lcomp3
        rank = size(S)[1]

        Xinteg = dropdims(sum(X,dims=(1,2,3))*(dx*dy*dz)/(Lx*Ly*Lz))
        if rank == 1
            f_vprojcoefs         = (Xinteg[1] * S[1,1]) * Vcoefs[:,:,:,1]
            gradphi1_vprojcoefs  = (Xinteg[1] * S[1,1]) * GradPhiCoefs.gradphi1coefs[:,:,:,1]
            gradphi2_vprojcoefs  = (Xinteg[1] * S[1,1]) * GradPhiCoefs.gradphi2coefs[:,:,:,1]
            gradphi3_vprojcoefs  = (Xinteg[1] * S[1,1]) * GradPhiCoefs.gradphi3coefs[:,:,:,1]
            hesspsi11_vprojcoefs = (Xinteg[1] * S[1,1]) * HessPsiCoefs.hesspsi11coefs[:,:,:,1]
            hesspsi12_vprojcoefs = (Xinteg[1] * S[1,1]) * HessPsiCoefs.hesspsi12coefs[:,:,:,1]
            hesspsi13_vprojcoefs = (Xinteg[1] * S[1,1]) * HessPsiCoefs.hesspsi13coefs[:,:,:,1]
            hesspsi21_vprojcoefs = (Xinteg[1] * S[1,1]) * HessPsiCoefs.hesspsi21coefs[:,:,:,1]
            hesspsi22_vprojcoefs = (Xinteg[1] * S[1,1]) * HessPsiCoefs.hesspsi22coefs[:,:,:,1]
            hesspsi23_vprojcoefs = (Xinteg[1] * S[1,1]) * HessPsiCoefs.hesspsi23coefs[:,:,:,1]
            hesspsi31_vprojcoefs = (Xinteg[1] * S[1,1]) * HessPsiCoefs.hesspsi31coefs[:,:,:,1]
            hesspsi32_vprojcoefs = (Xinteg[1] * S[1,1]) * HessPsiCoefs.hesspsi32coefs[:,:,:,1]
            hesspsi33_vprojcoefs = (Xinteg[1] * S[1,1]) * HessPsiCoefs.hesspsi33coefs[:,:,:,1]
        else
            TensorOperations.@tensor begin
                f_vprojcoefs[n1,n2,n3]         := (Xinteg[i1] * S[i1,i2]) * Vcoefs[n1,n2,n3,i2]
                gradphi1_vprojcoefs[n1,n2,n3]  := (Xinteg[i1] * S[i1,i2]) * GradPhiCoefs.gradphi1coefs[n1,n2,n3,i2]
                gradphi2_vprojcoefs[n1,n2,n3]  := (Xinteg[i1] * S[i1,i2]) * GradPhiCoefs.gradphi2coefs[n1,n2,n3,i2]
                gradphi3_vprojcoefs[n1,n2,n3]  := (Xinteg[i1] * S[i1,i2]) * GradPhiCoefs.gradphi3coefs[n1,n2,n3,i2]
                hesspsi11_vprojcoefs[n1,n2,n3] := (Xinteg[i1] * S[i1,i2]) * HessPsiCoefs.hesspsi11coefs[n1,n2,n3,i2]
                hesspsi12_vprojcoefs[n1,n2,n3] := (Xinteg[i1] * S[i1,i2]) * HessPsiCoefs.hesspsi12coefs[n1,n2,n3,i2]
                hesspsi13_vprojcoefs[n1,n2,n3] := (Xinteg[i1] * S[i1,i2]) * HessPsiCoefs.hesspsi13coefs[n1,n2,n3,i2]
                hesspsi21_vprojcoefs[n1,n2,n3] := (Xinteg[i1] * S[i1,i2]) * HessPsiCoefs.hesspsi21coefs[n1,n2,n3,i2]
                hesspsi22_vprojcoefs[n1,n2,n3] := (Xinteg[i1] * S[i1,i2]) * HessPsiCoefs.hesspsi22coefs[n1,n2,n3,i2]
                hesspsi23_vprojcoefs[n1,n2,n3] := (Xinteg[i1] * S[i1,i2]) * HessPsiCoefs.hesspsi23coefs[n1,n2,n3,i2]
                hesspsi31_vprojcoefs[n1,n2,n3] := (Xinteg[i1] * S[i1,i2]) * HessPsiCoefs.hesspsi31coefs[n1,n2,n3,i2]
                hesspsi32_vprojcoefs[n1,n2,n3] := (Xinteg[i1] * S[i1,i2]) * HessPsiCoefs.hesspsi32coefs[n1,n2,n3,i2]
                hesspsi33_vprojcoefs[n1,n2,n3] := (Xinteg[i1] * S[i1,i2]) * HessPsiCoefs.hesspsi33coefs[n1,n2,n3,i2]
            end
        end
        GradPhi_vProjCoefs = Structs.GradPhiCoefs(gradphi1_vprojcoefs,gradphi2_vprojcoefs,gradphi3_vprojcoefs)
        HessPsi_vProjCoefs = Structs.HessPsiCoefs_NoSymm(hesspsi11_vprojcoefs,hesspsi12_vprojcoefs,hesspsi13_vprojcoefs,
                                                         hesspsi21_vprojcoefs,hesspsi22_vprojcoefs,hesspsi23_vprojcoefs,
                                                         hesspsi31_vprojcoefs,hesspsi32_vprojcoefs,hesspsi33_vprojcoefs)

        return (f_vprojcoefs,GradPhi_vProjCoefs,HessPsi_vProjCoefs)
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

    function compute_QS(C::Array{Float64,4},permInds::Vector{Int64},invpermInds::Vector{Int64})

        rowInd = [1]; colInds = [2,3,4]

        Cperm = permutedims(C,permInds)
        sizeCperm = collect(size(Cperm))

        MatiC = tenmat(Cperm,row=rowInd,col=colInds)
        QRMatiCT = qr(transpose(MatiC))
        (MatiQi,SiT) = (Matrix(QRMatiCT.Q),Matrix(QRMatiCT.R))
        Qi = matten(transpose(MatiQi),rowInd,colInds,sizeCperm)
        Qi = permutedims(Qi,invpermInds)

        return (Qi,transpose(SiT))
    end

    function align_QRSigns(R1::Matrix{Float64},Q2::Matrix{Float64},R2::Matrix{Float64})
        (N1_1,N1_2) = size(R1)
        (N2_1,N2_2) = size(R2)

        if ((N1_1,N1_2) != (N2_1,N2_2))
            error("R1 and R2 must have the same size! size(R1) = ($(N1_1),$(N1_2)), size(R2) = ($(N2_1),$(N2_2))")
        end

        if (N1_1 != N1_2) || (N2_1 != N2_2)
            error("R1 and R2 must be square! size(R1) = ($(N1_1),$(N1_2)), size(R2) = ($(N2_1),$(N2_2))")
        end

        N = N1_1
        for i = 1:N
            if (R2[i,i] != 0) # sign(0) returns 0, so ignore zero elements on diagonal
                signR2R1_ii = sign(R2[i,i])*sign(R1[i,i])
                R2[i,:] = R2[i,:] .* signR2R1_ii
                Q2[:,i] = Q2[:,i] .* signR2R1_ii
            end
        end

        return (Q2,R2)
    end

    vh = variable(Polynomial{Rational{Int}})
    hermite(v::Float64,l::Int64) = SpecialPolynomials.basis(Hermite,l)(vh)(v)

    function compute_Wn(v::Float64,n::Int64,gamm::Float64,D::Float64)
        xi = gamm/(2*D)
        factor = ((xi/pi)^(0.25)) / sqrt((2^n)*factorial(n))
        Wn = factor*hermite(sqrt(xi)*v,n)*exp(-xi*v^2)
        return Wn
    end

    function compute_W0(v::Float64,coefs::Vector{Float64},modes::Vector{Int64},gamm::Float64,D::Float64)
        @assert length(coefs) == length(modes)
        output = 0.0
        for n = eachindex(modes)
            output = output + coefs[n]*compute_Wn(v,modes[n],gamm,D)
        end
        return output
    end

    function compute_Wtrue(v::Float64,gamm::Float64,D::Float64)
        factor = D/gamm
        W = exp(-(v^2)/(2*factor))/sqrt(2*pi*factor)
        return W
    end

end