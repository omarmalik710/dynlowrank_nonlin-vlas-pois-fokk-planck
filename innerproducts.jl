module InnerProducts
	using ..TensorToolbox
	using ..TensorOperations
	using ..FFTW
	using ..Fourier
	using ..Structs
	using ..mySplines

	function compute_c0(U1::Matrix{Float64},U2::Matrix{Float64})

		output = U1'*U2

		return output
	end

	function compute_c0_tentb(U1::Array{Float64,4},U2::Array{Float64,4})

		output = TensorToolbox.contract(U1,[1,2,3],U2,[1,2,3])

		return output
	end

	function compute_c0_tenop(U1::Array{Float64,4},U2::Array{Float64,4})

		TensorOperations.@tensor begin
			output[i,j] := U1[k1,k2,k3,i] * U2[k1,k2,k3,j]
		end

		return output
	end

	function compute_c0(U1::Matrix{Float64},U2::Matrix{Float64},GalerkinMatrices::mySplines.GalerkinMatrices1D)

		M = GalerkinMatrices.M00
		output = U1'*(M*U2)

		return output
	end

	function compute_c0_tentb(U1::Array{Float64,4},U2::Array{Float64,4},GalerkinMatrices::mySplines.GalerkinMatrices3D)

		M1 = GalerkinMatrices.Mcomp1_00
		M2 = GalerkinMatrices.Mcomp2_00
		M3 = GalerkinMatrices.Mcomp3_00
		output = TensorToolbox.contract(U1,[1,2,3],mySplines.spttm(U2,M1,M2,M3),[1,2,3])

		return output
	end

	function compute_c0_tenop(U1::Array{Float64,4},U2::Array{Float64,4},GalerkinMatrices::mySplines.GalerkinMatrices3D)

		M1 = GalerkinMatrices.Mcomp1_00
		M2 = GalerkinMatrices.Mcomp2_00
		M3 = GalerkinMatrices.Mcomp3_00
		TensorOperations.@tensor begin
			output[i,j] := U1[k1,k2,k3,i] * (U2[l1,l2,l3,j] * M1[k1,l1] * M2[k2,l2] * M3[k3,l3])
		end

		return output
	end

	function compute_c1(U1::Matrix{Float64},U2::Matrix{Float64},SplinesDLRintegs::mySplines.DynamicalLowRankIntegrals1D)

		b1 = SplinesDLRintegs.b1
		output = U1'*(b1*U2)

	    return output
	end

	function compute_c1_tentb(U1::Array{Float64,4},U2::Array{Float64,4},GalerkinMatrices::mySplines.GalerkinMatrices3D,SplinesDLRintegs::mySplines.DynamicalLowRankIntegrals3D)

		r1 = size(U1)[end]
		r2 = size(U2)[end]
		output = zeros((3,r1,r2))

		M1 = GalerkinMatrices.Mcomp1_00
		M2 = GalerkinMatrices.Mcomp2_00
		M3 = GalerkinMatrices.Mcomp3_00
		b1_1 = SplinesDLRintegs.b1comp1
		b1_2 = SplinesDLRintegs.b1comp2
		b1_3 = SplinesDLRintegs.b1comp3

		output[1,:,:] .= TensorToolbox.contract(U1,mySplines.spttm(U2,b1_1,M2,M3),[1,2,3],[1,2,3])
		output[2,:,:] .= TensorToolbox.contract(U1,mySplines.spttm(U2,M1,b1_2,M3),[1,2,3],[1,2,3])
		output[3,:,:] .= TensorToolbox.contract(U1,mySplines.spttm(U2,M1,M2,b1_3),[1,2,3],[1,2,3])

	    return output
	end

	function compute_c1_tenop(U1::Array{Float64,4},U2::Array{Float64,4},GalerkinMatrices::mySplines.GalerkinMatrices3D,SplinesDLRintegs::mySplines.DynamicalLowRankIntegrals3D)

		r1 = size(U1)[end]
		r2 = size(U2)[end]
		output = zeros((3,r1,r2))

		M1 = GalerkinMatrices.Mcomp1_00
		M2 = GalerkinMatrices.Mcomp2_00
		M3 = GalerkinMatrices.Mcomp3_00
		b1_1 = SplinesDLRintegs.b1comp1
		b1_2 = SplinesDLRintegs.b1comp2
		b1_3 = SplinesDLRintegs.b1comp3

		TensorOperations.@tensor begin
			output[1,:,:][i,j] = U1[k1,k2,k3,i] * (U2[l1,l2,l3,j] * b1_1[k1,l1] * M2[k2,l2] * M3[k3,l3])
			output[2,:,:][i,j] = U1[k1,k2,k3,i] * (U2[l1,l2,l3,j] * M1[k1,l1] * b1_2[k2,l2] * M3[k3,l3])
			output[3,:,:][i,j] = U1[k1,k2,k3,i] * (U2[l1,l2,l3,j] * M1[k1,l1] * M2[k2,l2] * b1_3[k3,l3])
		end

	    return output
	end

	function compute_c2(U1::Matrix{Float64},U2::Matrix{Float64},fcoefs_deriv::Vector{ComplexF64})

	    gradU2 = Fourier.compute_grad(U2,fcoefs_deriv)
		output = U1'*gradU2

	    return output
	end

	function compute_c2_tentb(U1::Array{Float64,4},U2::Array{Float64,4},FourierCoefs3D::Fourier.FourierCoefsGrad3D)
	
	    r1 = size(U1)[end]
	    r2 = size(U2)[end]
	    output = zeros((3,r1,r2))
	
	    gradU2 = Fourier.compute_grad(U2,FourierCoefs3D)
	    output[1,:,:] .= contract(U1,[1,2,3], gradU2[1,:,:,:,:],[1,2,3])
	    output[2,:,:] .= contract(U1,[1,2,3], gradU2[2,:,:,:,:],[1,2,3])
	    output[3,:,:] .= contract(U1,[1,2,3], gradU2[3,:,:,:,:],[1,2,3])
	
	    return output
	end

	function compute_c2_tenop(U1::Array{Float64,4},U2::Array{Float64,4},FourierCoefs3D::Fourier.FourierCoefsGrad3D)
	
	    r1 = size(U1)[end]
	    r2 = size(U2)[end]
	    output = zeros((3,r1,r2))
	
	    gradU2 = Fourier.compute_grad(U2,FourierCoefs3D)
		TensorOperations.@tensor begin
	    	output[1,:,:][i,j] = U1[k1,k2,k3,i] * gradU2[1,:,:,:,:][k1,k2,k3,j]
	    	output[2,:,:][i,j] = U1[k1,k2,k3,i] * gradU2[2,:,:,:,:][k1,k2,k3,j]
	    	output[3,:,:][i,j] = U1[k1,k2,k3,i] * gradU2[3,:,:,:,:][k1,k2,k3,j]
		end
	
	    return output
	end

	function compute_c2(U1::Matrix{Float64},U2::Matrix{Float64},SplinesDLRintegs::mySplines.DynamicalLowRankIntegrals1D)

		b2 = SplinesDLRintegs.b2
		output = U1'*(b2*U2)

	    return output
	end

	function compute_c2_tentb(U1::Array{Float64,4},U2::Array{Float64,4},GalerkinMatrices::mySplines.GalerkinMatrices3D,SplinesDLRintegs::mySplines.DynamicalLowRankIntegrals3D)

		r1 = size(U1)[end]
		r2 = size(U2)[end]
		output = zeros((3,r1,r2))

		M1 = GalerkinMatrices.Mcomp1_00
		M2 = GalerkinMatrices.Mcomp2_00
		M3 = GalerkinMatrices.Mcomp3_00
		b2_1 = SplinesDLRintegs.b2comp1
		b2_2 = SplinesDLRintegs.b2comp2
		b2_3 = SplinesDLRintegs.b2comp3

		output[1,:,:] .= contract(U1,mySplines.spttm(U2,b2_1,M2,M3),[1,2,3],[1,2,3])
		output[2,:,:] .= contract(U1,mySplines.spttm(U2,M1,b2_2,M3),[1,2,3],[1,2,3])
		output[3,:,:] .= contract(U1,mySplines.spttm(U2,M1,M2,b2_3),[1,2,3],[1,2,3])

	    return output
	end

	function compute_c2_tenop(U1::Array{Float64,4},U2::Array{Float64,4},GalerkinMatrices::mySplines.GalerkinMatrices3D,SplinesDLRintegs::mySplines.DynamicalLowRankIntegrals3D)

		r1 = size(U1)[end]
		r2 = size(U2)[end]
		output = zeros((3,r1,r2))

		M1 = GalerkinMatrices.Mcomp1_00
		M2 = GalerkinMatrices.Mcomp2_00
		M3 = GalerkinMatrices.Mcomp3_00
		b2_1 = SplinesDLRintegs.b2comp1
		b2_2 = SplinesDLRintegs.b2comp2
		b2_3 = SplinesDLRintegs.b2comp3
		TensorOperations.@tensor begin
			output[1,:,:][i,j] = U1[k1,k2,k3,i] * (U2[l1,l2,l3,j] * b2_1[k1,l1] * M2[k2,l2] * M3[k3,l3])
			output[2,:,:][i,j] = U1[k1,k2,k3,i] * (U2[l1,l2,l3,j] * M1[k1,l1] * b2_2[k2,l2] * M3[k3,l3])
			output[3,:,:][i,j] = U1[k1,k2,k3,i] * (U2[l1,l2,l3,j] * M1[k1,l1] * M2[k2,l2] * b2_3[k3,l3])
		end

	    return output
	end

	function compute_d1(U1::Array{Float64,4},U2::Array{Float64,4},FourierCoefsPoisson::Fourier.FourierCoefsPoiss3D)

		(N1,N2,N3,r1) = size(U1)
		(_,_,_,r2) = size(U2)
		eb5 = zeros((3,N1,N2,N3,r1,r2))

		for j = 1:r2
			eb5[:,:,:,:,:,j] = Fourier.solve_poissonFourier3D(U1.*U2[:,:,:,j],FourierCoefsPoisson)
		end

		return eb5
	end

	function compute_d3(U1::Matrix{Float64},U2::Matrix{Float64},e5::Matrix{Float64})

		r1 = size(U1)[end]	
		r2 = size(U2)[end]	
		r3 = size(e5)[end]
		output = zeros((r1,r2,r3))

		for k = 1:r3
			output[:,:,k] = U1'*(e5[:,k].*U2)
		end

	    return output
	end

	function compute_d3_tentb(U1::Array{Float64,4},U2::Array{Float64,4},e5::Array{Float64,5})
	    
	    r1 = size(U1)[end]
	    r2 = size(U2)[end]
	    r3 = size(e5)[end]
	    output = zeros((3,r1,r2,r3))
	
	    for k = 1:r3
	        output[1,:,:,k] = TensorToolbox.contract(U1,[1,2,3], (e5[1,:,:,:,k].*U2),[1,2,3])
	        output[2,:,:,k] = TensorToolbox.contract(U1,[1,2,3], (e5[2,:,:,:,k].*U2),[1,2,3])
	        output[3,:,:,k] = TensorToolbox.contract(U1,[1,2,3], (e5[3,:,:,:,k].*U2),[1,2,3])
	    end

	    return output
	end

	function compute_d3_tenop(U1::Array{Float64,4},U2::Array{Float64,4},e5::Array{Float64,5})
	    
	    r1 = size(U1)[end]
	    r2 = size(U2)[end]
	    r3 = size(e5)[end]
	    output = zeros((3,r1,r2,r3))
	
	    for k = 1:r3
			TensorOperations.@tensor begin
				output[1,:,:,k][i,j] = U1[l1,l2,l3,i] * (e5[1,:,:,:,k].*U2)[l1,l2,l3,j]
				output[2,:,:,k][i,j] = U1[l1,l2,l3,i] * (e5[2,:,:,:,k].*U2)[l1,l2,l3,j]
				output[3,:,:,k][i,j] = U1[l1,l2,l3,i] * (e5[3,:,:,:,k].*U2)[l1,l2,l3,j]
			end
	    end

	    return output
	end

	function apply_tensor_kron_v_tenop(cMu::AbstractMatrix{Float64},cNu::AbstractMatrix{Float64},T::AbstractArray{Float64,3})

		TensorOperations.@tensor begin
			TMuNu_v[k,i1,j1] := T[k,m,l] * cNu[l,j1] * cMu[m,i1]
		end

	    return TMuNu_v
	end

	function apply_tensor_kron_v_tenop(cMu::AbstractArray{Float64,4},cNu::AbstractArray{Float64,4},T1::mySplines.AbstractBandedTensor,T2::mySplines.AbstractBandedTensor,T3::mySplines.AbstractBandedTensor)

		N1 = size(T1)[1]; N2 = size(T2)[1]; N3 = size(T3)[1]
		r1 = size(cMu)[end]; r2 = size(cNu)[end]
		TMuNu_v = zeros(N1,N2,N3,r1,r2)
		apply_tensor_kron_v_tenop!(TMuNu_v,cMu,cNu,T1,T2,T3)

	    return TMuNu_v
	end

	function apply_tensor_kron_v_tenop!(output::Array{Float64,5},cMu::AbstractArray{Float64,4},cNu::AbstractArray{Float64,4},T1::mySplines.AbstractBandedTensor,T2::mySplines.AbstractBandedTensor,T3::mySplines.AbstractBandedTensor)
		TensorOperations.@tensor begin
			output[k1,k2,k3,i1,j1] += ( (T3[k3,m3,l3] * cNu[l1,l2,l3,j1]) *
										(T2[k2,m2,l2] * cMu[m1,m2,m3,i1]) *
										T1[k1,m1,l1] )
		end
	end

	function apply_tensor_kron_vproj_tenop(cMu::AbstractMatrix{Float64},cNu::AbstractMatrix{Float64},T::AbstractArray{Float64,3})
		TensorOperations.@tensor begin
			TMuNu[ip1,i1,j1] := T[k,m,l] * cNu[l,j1] * cMu[m,i1] * cMu[k,ip1]
		end
	    return TMuNu
	end

	function apply_tensor_kron_vproj_tenop(cMu::AbstractArray{Float64,4},cNu::AbstractArray{Float64,4},T1::mySplines.AbstractBandedTensor,T2::mySplines.AbstractBandedTensor,T3::mySplines.AbstractBandedTensor)

		r1 = size(cMu)[end]; r2 = size(cNu)[end]
		TMuNu_vproj = zeros(r1,r1,r2)
		apply_tensor_kron_vproj_tenop!(TMuNu_vproj,cMu,cNu,T1,T2,T3)

	    return TMuNu_vproj
	end

	function apply_tensor_kron_vproj_tenop!(output::AbstractArray{Float64,3},cMu::AbstractArray{Float64,4},cNu::AbstractArray{Float64,4},T1::mySplines.AbstractBandedTensor,T2::mySplines.AbstractBandedTensor,T3::mySplines.AbstractBandedTensor)
		TensorOperations.@tensor begin
			output[ip1,i1,j1] += ( (T3[k3,m3,l3] * cNu[l1,l2,l3,j1]) *
								   (T2[k2,m2,l2] * cMu[m1,m2,m3,i1]) *
								   (T1[k1,m1,l1] * cMu[k1,k2,k3,ip1]) )
		end
	end

	function compute_colltermMuChi_v_tenop(VMucoefs::AbstractArray{Float64,4},phiChicoefs::AbstractArray{Float64,4},psiChicoefs::AbstractArray{Float64,4},GalerkinTensors::mySplines.GalerkinTensors3D)

		T1_000 = GalerkinTensors.Tcomp1_000
		T2_000 = GalerkinTensors.Tcomp2_000
		T3_000 = GalerkinTensors.Tcomp3_000
		T1_011 = GalerkinTensors.Tcomp1_011
		T2_011 = GalerkinTensors.Tcomp2_011
		T3_011 = GalerkinTensors.Tcomp3_011
		T1_101 = GalerkinTensors.Tcomp1_101
		T2_101 = GalerkinTensors.Tcomp2_101
		T3_101 = GalerkinTensors.Tcomp3_101
		T1_112 = GalerkinTensors.Tcomp1_112
		T2_112 = GalerkinTensors.Tcomp2_112
		T3_112 = GalerkinTensors.Tcomp3_112

		T1_phi1 = T1_101;	T2_phi1 = T2_000;	T3_phi1 = T3_000
		T1_phi2 = T1_000;	T2_phi2 = T2_101;	T3_phi2 = T3_000
		T1_phi3 = T1_000;	T2_phi3 = T2_000;	T3_phi3 = T3_101

		T1_psi11 = T1_112;	T2_psi11 = T2_000;	T3_psi11 = T3_000
		T1_psi12 = T1_101;	T2_psi12 = T2_011;	T3_psi12 = T3_000
		T1_psi13 = T1_101;	T2_psi13 = T2_000;	T3_psi13 = T3_011
		T1_psi21 = T1_011;	T2_psi21 = T2_101;	T3_psi21 = T3_000
		T1_psi22 = T1_000;	T2_psi22 = T2_112;	T3_psi22 = T3_000
		T1_psi23 = T1_000;	T2_psi23 = T2_101;	T3_psi23 = T3_011
		T1_psi31 = T1_011;	T2_psi31 = T2_000;	T3_psi31 = T3_101
		T1_psi32 = T1_000;	T2_psi32 = T2_011;	T3_psi32 = T3_101
		T1_psi33 = T1_000;	T2_psi33 = T2_000;	T3_psi33 = T3_112

		colltermMuChi = compute_colltermMuChi_v_tenop(VMucoefs,
													  phiChicoefs,T1_phi1,T2_phi1,T3_phi1,
													  phiChicoefs,T1_phi2,T2_phi2,T3_phi2,
													  phiChicoefs,T1_phi3,T2_phi3,T3_phi3,
													  psiChicoefs,T1_psi11,T2_psi11,T3_psi11,
													  psiChicoefs,T1_psi12,T2_psi12,T3_psi12,
													  psiChicoefs,T1_psi13,T2_psi13,T3_psi13,
													  psiChicoefs,T1_psi21,T2_psi21,T3_psi21,
													  psiChicoefs,T1_psi22,T2_psi22,T3_psi22,
													  psiChicoefs,T1_psi23,T2_psi23,T3_psi23,
													  psiChicoefs,T1_psi31,T2_psi31,T3_psi31,
													  psiChicoefs,T1_psi32,T2_psi32,T3_psi32,
													  psiChicoefs,T1_psi33,T2_psi33,T3_psi33)

	    return colltermMuChi
	end

	function compute_colltermMuChi_v_tenop(VMucoefs::AbstractArray{Float64,4},
										   phiChicoefs_phi1::AbstractArray{Float64,4},T1_phi1::AbstractArray{Float64,3},T2_phi1::AbstractArray{Float64,3},T3_phi1::AbstractArray{Float64,3},
										   phiChicoefs_phi2::AbstractArray{Float64,4},T1_phi2::AbstractArray{Float64,3},T2_phi2::AbstractArray{Float64,3},T3_phi2::AbstractArray{Float64,3},
										   phiChicoefs_phi3::AbstractArray{Float64,4},T1_phi3::AbstractArray{Float64,3},T2_phi3::AbstractArray{Float64,3},T3_phi3::AbstractArray{Float64,3},
										   psiChicoefs_psi11::AbstractArray{Float64,4},T1_psi11::AbstractArray{Float64,3},T2_psi11::AbstractArray{Float64,3},T3_psi11::AbstractArray{Float64,3},
										   psiChicoefs_psi12::AbstractArray{Float64,4},T1_psi12::AbstractArray{Float64,3},T2_psi12::AbstractArray{Float64,3},T3_psi12::AbstractArray{Float64,3},
										   psiChicoefs_psi13::AbstractArray{Float64,4},T1_psi13::AbstractArray{Float64,3},T2_psi13::AbstractArray{Float64,3},T3_psi13::AbstractArray{Float64,3},
										   psiChicoefs_psi21::AbstractArray{Float64,4},T1_psi21::AbstractArray{Float64,3},T2_psi21::AbstractArray{Float64,3},T3_psi21::AbstractArray{Float64,3},
										   psiChicoefs_psi22::AbstractArray{Float64,4},T1_psi22::AbstractArray{Float64,3},T2_psi22::AbstractArray{Float64,3},T3_psi22::AbstractArray{Float64,3},
										   psiChicoefs_psi23::AbstractArray{Float64,4},T1_psi23::AbstractArray{Float64,3},T2_psi23::AbstractArray{Float64,3},T3_psi23::AbstractArray{Float64,3},
										   psiChicoefs_psi31::AbstractArray{Float64,4},T1_psi31::AbstractArray{Float64,3},T2_psi31::AbstractArray{Float64,3},T3_psi31::AbstractArray{Float64,3},
										   psiChicoefs_psi32::AbstractArray{Float64,4},T1_psi32::AbstractArray{Float64,3},T2_psi32::AbstractArray{Float64,3},T3_psi32::AbstractArray{Float64,3},
										   psiChicoefs_psi33::AbstractArray{Float64,4},T1_psi33::AbstractArray{Float64,3},T2_psi33::AbstractArray{Float64,3},T3_psi33::AbstractArray{Float64,3},)

		# Generic function for evaluating the collision term. Performs tensor contractions of the form:
		# C[m1,m2,m3,i,j] = A[k1,k2,k3,i] * B[l1,l2,l3,j] * T1[m1,k1,l1] * T2[m2,k2,l2] * T3[m3,k3,l3],
		# where A = VMucoefs and B, T1-T3 are passed in as input arguments

	    phi_term = apply_tensor_kron_v_tenop(VMucoefs,phiChicoefs_phi1,T1_phi1,T2_phi1,T3_phi1) .+
				   apply_tensor_kron_v_tenop(VMucoefs,phiChicoefs_phi2,T1_phi2,T2_phi2,T3_phi2) .+
				   apply_tensor_kron_v_tenop(VMucoefs,phiChicoefs_phi3,T1_phi3,T2_phi3,T3_phi3)

	    psi_term = apply_tensor_kron_v_tenop(VMucoefs,psiChicoefs_psi11,T1_psi11,T2_psi11,T3_psi11) .+
				   apply_tensor_kron_v_tenop(VMucoefs,psiChicoefs_psi12,T1_psi12,T2_psi12,T3_psi12) .+
				   apply_tensor_kron_v_tenop(VMucoefs,psiChicoefs_psi13,T1_psi13,T2_psi13,T3_psi13) .+
				   apply_tensor_kron_v_tenop(VMucoefs,psiChicoefs_psi21,T1_psi21,T2_psi21,T3_psi21) .+
				   apply_tensor_kron_v_tenop(VMucoefs,psiChicoefs_psi22,T1_psi22,T2_psi22,T3_psi22) .+
				   apply_tensor_kron_v_tenop(VMucoefs,psiChicoefs_psi23,T1_psi23,T2_psi23,T3_psi23) .+
				   apply_tensor_kron_v_tenop(VMucoefs,psiChicoefs_psi31,T1_psi31,T2_psi31,T3_psi31) .+
				   apply_tensor_kron_v_tenop(VMucoefs,psiChicoefs_psi32,T1_psi32,T2_psi32,T3_psi32) .+
				   apply_tensor_kron_v_tenop(VMucoefs,psiChicoefs_psi33,T1_psi33,T2_psi33,T3_psi33)
	
	    colltermMuChi = -phi_term .+ psi_term
	    return colltermMuChi
	end

	function compute_colltermMuChi_vproj_tenop(VMucoefs::AbstractArray{Float64,4},phiChicoefs::AbstractArray{Float64,4},psiChicoefs::AbstractArray{Float64,4},GalerkinTensors::mySplines.GalerkinTensors3D)

		T1_000 = GalerkinTensors.Tcomp1_000
		T2_000 = GalerkinTensors.Tcomp2_000
		T3_000 = GalerkinTensors.Tcomp3_000
		T1_011 = GalerkinTensors.Tcomp1_011
		T2_011 = GalerkinTensors.Tcomp2_011
		T3_011 = GalerkinTensors.Tcomp3_011
		T1_101 = GalerkinTensors.Tcomp1_101
		T2_101 = GalerkinTensors.Tcomp2_101
		T3_101 = GalerkinTensors.Tcomp3_101
		T1_112 = GalerkinTensors.Tcomp1_112
		T2_112 = GalerkinTensors.Tcomp2_112
		T3_112 = GalerkinTensors.Tcomp3_112

		T1_phi1 = T1_101;	T2_phi1 = T2_000;	T3_phi1 = T3_000
		T1_phi2 = T1_000;	T2_phi2 = T2_101;	T3_phi2 = T3_000
		T1_phi3 = T1_000;	T2_phi3 = T2_000;	T3_phi3 = T3_101

		T1_psi11 = T1_112;	T2_psi11 = T2_000;	T3_psi11 = T3_000
		T1_psi12 = T1_101;	T2_psi12 = T2_011;	T3_psi12 = T3_000
		T1_psi13 = T1_101;	T2_psi13 = T2_000;	T3_psi13 = T3_011
		T1_psi21 = T1_011;	T2_psi21 = T2_101;	T3_psi21 = T3_000
		T1_psi22 = T1_000;	T2_psi22 = T2_112;	T3_psi22 = T3_000
		T1_psi23 = T1_000;	T2_psi23 = T2_101;	T3_psi23 = T3_011
		T1_psi31 = T1_011;	T2_psi31 = T2_000;	T3_psi31 = T3_101
		T1_psi32 = T1_000;	T2_psi32 = T2_011;	T3_psi32 = T3_101
		T1_psi33 = T1_000;	T2_psi33 = T2_000;	T3_psi33 = T3_112

		colltermMuChi = compute_colltermMuChi_vproj_tenop(VMucoefs,
													   	  phiChicoefs,T1_phi1,T2_phi1,T3_phi1,
													   	  phiChicoefs,T1_phi2,T2_phi2,T3_phi2,
													   	  phiChicoefs,T1_phi3,T2_phi3,T3_phi3,
													   	  psiChicoefs,T1_psi11,T2_psi11,T3_psi11,
													   	  psiChicoefs,T1_psi12,T2_psi12,T3_psi12,
													   	  psiChicoefs,T1_psi13,T2_psi13,T3_psi13,
													   	  psiChicoefs,T1_psi21,T2_psi21,T3_psi21,
													   	  psiChicoefs,T1_psi22,T2_psi22,T3_psi22,
													   	  psiChicoefs,T1_psi23,T2_psi23,T3_psi23,
													   	  psiChicoefs,T1_psi31,T2_psi31,T3_psi31,
													   	  psiChicoefs,T1_psi32,T2_psi32,T3_psi32,
													   	  psiChicoefs,T1_psi33,T2_psi33,T3_psi33)

	    return colltermMuChi
	end

	function compute_colltermMuChi_vproj_tenop(VMucoefs::AbstractArray{Float64,4},
											   phiChicoefs_phi1::AbstractArray{Float64,4},T1_phi1::AbstractArray{Float64,3},T2_phi1::AbstractArray{Float64,3},T3_phi1::AbstractArray{Float64,3},
											   phiChicoefs_phi2::AbstractArray{Float64,4},T1_phi2::AbstractArray{Float64,3},T2_phi2::AbstractArray{Float64,3},T3_phi2::AbstractArray{Float64,3},
											   phiChicoefs_phi3::AbstractArray{Float64,4},T1_phi3::AbstractArray{Float64,3},T2_phi3::AbstractArray{Float64,3},T3_phi3::AbstractArray{Float64,3},
											   psiChicoefs_psi11::AbstractArray{Float64,4},T1_psi11::AbstractArray{Float64,3},T2_psi11::AbstractArray{Float64,3},T3_psi11::AbstractArray{Float64,3},
											   psiChicoefs_psi12::AbstractArray{Float64,4},T1_psi12::AbstractArray{Float64,3},T2_psi12::AbstractArray{Float64,3},T3_psi12::AbstractArray{Float64,3},
											   psiChicoefs_psi13::AbstractArray{Float64,4},T1_psi13::AbstractArray{Float64,3},T2_psi13::AbstractArray{Float64,3},T3_psi13::AbstractArray{Float64,3},
											   psiChicoefs_psi21::AbstractArray{Float64,4},T1_psi21::AbstractArray{Float64,3},T2_psi21::AbstractArray{Float64,3},T3_psi21::AbstractArray{Float64,3},
											   psiChicoefs_psi22::AbstractArray{Float64,4},T1_psi22::AbstractArray{Float64,3},T2_psi22::AbstractArray{Float64,3},T3_psi22::AbstractArray{Float64,3},
											   psiChicoefs_psi23::AbstractArray{Float64,4},T1_psi23::AbstractArray{Float64,3},T2_psi23::AbstractArray{Float64,3},T3_psi23::AbstractArray{Float64,3},
											   psiChicoefs_psi31::AbstractArray{Float64,4},T1_psi31::AbstractArray{Float64,3},T2_psi31::AbstractArray{Float64,3},T3_psi31::AbstractArray{Float64,3},
											   psiChicoefs_psi32::AbstractArray{Float64,4},T1_psi32::AbstractArray{Float64,3},T2_psi32::AbstractArray{Float64,3},T3_psi32::AbstractArray{Float64,3},
											   psiChicoefs_psi33::AbstractArray{Float64,4},T1_psi33::AbstractArray{Float64,3},T2_psi33::AbstractArray{Float64,3},T3_psi33::AbstractArray{Float64,3},)

		# Generic function for evaluating the projected collision term. Performs tensor contractions of the form:
		# D[i',i,j] = A[k'1,k'2,k'3,i'] * B[k1,k2,k3,i] * C[l1,l2,l3,j] * T1[m1,k1,l1] * T2[m2,k2,l2] * T3[m3,k3,l3],
		# where A = B = VMucoefs and C, T1-T3 are passed in as input arguments

	    phi_term = apply_tensor_kron_vproj_tenop(VMucoefs,phiChicoefs_phi1,T1_phi1,T2_phi1,T3_phi1) .+
				   apply_tensor_kron_vproj_tenop(VMucoefs,phiChicoefs_phi2,T1_phi2,T2_phi2,T3_phi2) .+
				   apply_tensor_kron_vproj_tenop(VMucoefs,phiChicoefs_phi3,T1_phi3,T2_phi3,T3_phi3)

	    psi_term = apply_tensor_kron_vproj_tenop(VMucoefs,psiChicoefs_psi11,T1_psi11,T2_psi11,T3_psi11) .+
				   apply_tensor_kron_vproj_tenop(VMucoefs,psiChicoefs_psi12,T1_psi12,T2_psi12,T3_psi12) .+
				   apply_tensor_kron_vproj_tenop(VMucoefs,psiChicoefs_psi13,T1_psi13,T2_psi13,T3_psi13) .+
				   apply_tensor_kron_vproj_tenop(VMucoefs,psiChicoefs_psi21,T1_psi21,T2_psi21,T3_psi21) .+
				   apply_tensor_kron_vproj_tenop(VMucoefs,psiChicoefs_psi22,T1_psi22,T2_psi22,T3_psi22) .+
				   apply_tensor_kron_vproj_tenop(VMucoefs,psiChicoefs_psi23,T1_psi23,T2_psi23,T3_psi23) .+
				   apply_tensor_kron_vproj_tenop(VMucoefs,psiChicoefs_psi31,T1_psi31,T2_psi31,T3_psi31) .+
				   apply_tensor_kron_vproj_tenop(VMucoefs,psiChicoefs_psi32,T1_psi32,T2_psi32,T3_psi32) .+
				   apply_tensor_kron_vproj_tenop(VMucoefs,psiChicoefs_psi33,T1_psi33,T2_psi33,T3_psi33)
	
	    colltermMuChi = -phi_term .+ psi_term
	    return colltermMuChi
	end

	function compute_colltermMuChi_vproj_tenop(VMucoefs::AbstractMatrix{Float64},colltermMuChi_v::AbstractArray{Float64,3})
		TensorOperations.@tensor begin
			colltermMuChi_vproj[ip1,i1,j1] := VMucoefs[k,ip1] * colltermMuChi_v[k,i1,j1] # shape (rMu',rMu,rChi)
		end
	    return colltermMuChi_vproj
	end

	function compute_colltermMuChi_vproj_tenop(VMucoefs::AbstractArray{Float64,4},colltermMuChi_v::AbstractArray{Float64,5})
		TensorOperations.@tensor begin
			colltermMuChi_vproj[ip1,i1,j1] := VMucoefs[k1,k2,k3,ip1] * colltermMuChi_v[k1,k2,k3,i1,j1] # shape (rMu',rMu,rChi)
		end
	    return colltermMuChi_vproj
	end

end