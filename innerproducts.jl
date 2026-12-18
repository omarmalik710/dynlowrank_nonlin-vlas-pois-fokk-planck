module InnerProducts
	using ..TensorToolbox
	using ..TensorOperations
	using ..FFTW
	using ..Fourier
	using ..Structs
	using ..mySplines

	# <u_{i'},u_i> over x of functions given by their values on the grid in x (last index: number of the function), size (r1,r2).
	# All inner products over x in this module are sums over the grid points without the weight Δx*Δy*Δz of the trapezoidal
	# rule: the columns of X are orthonormal with respect to this sum, and S contains the remaining factor
	function compute_e0_tenop(U1::Array{Float64,4},U2::Array{Float64,4})

		TensorOperations.@tensor begin
			output[ip,i] := U1[m1,m2,m3,ip] * U2[m1,m2,m3,i]
		end

		return output
	end

	# <u_{i'},u_i> over v of functions given by their B-spline coefficients U1, U2 (1D version of eq:integral_vfuncs2)
	function compute_e0(U1::Matrix{Float64},U2::Matrix{Float64},GalerkinMatrices::mySplines.GalerkinMatrices1D)

		M = GalerkinMatrices.M
		output = U1'*(M*U2)

		return output
	end

	# <u_{i'},u_i> over v of functions given by their B-spline coefficients U1, U2 (eq:integral_vfuncs2), size (r1,r2).
	# The paper has no symbol e0 for this term; the name only continues the numbering of e1,...,e4
	function compute_e0_tenop(U1::Array{Float64,4},U2::Array{Float64,4},GalerkinMatrices::mySplines.GalerkinMatrices3D)

		Mvx = GalerkinMatrices.Mcomp1
		Mvy = GalerkinMatrices.Mcomp2
		Mvz = GalerkinMatrices.Mcomp3
		TensorOperations.@tensor begin
			output[ip,i] := U1[lp1,lp2,lp3,ip] * (U2[l1,l2,l3,i] * Mvx[lp1,l1] * Mvy[lp2,l2] * Mvz[lp3,l3])
		end

		return output
	end

	# e1_{i2',i2} = <V_{i2'},v V_{i2}> in 1D, see compute_e1_tenop
	function compute_e1(V1::Matrix{Float64},V2::Matrix{Float64},SplinesDLRintegs::mySplines.DynamicalLowRankIntegrals1D)

		Mbar = SplinesDLRintegs.Mbar
		e1 = V1'*(Mbar*V2)

	    return e1
	end

	# e1_{i2',i2} = <V_{i2'},v V_{i2}> over v (eq:K-equations, eq:integral_vfuncs1) for v = (v_x,v_y,v_z), size (3,r1,r2)
	function compute_e1_tenop(V1::Array{Float64,4},V2::Array{Float64,4},GalerkinMatrices::mySplines.GalerkinMatrices3D,SplinesDLRintegs::mySplines.DynamicalLowRankIntegrals3D)

		r1 = size(V1)[end]
		r2 = size(V2)[end]
		e1 = zeros((3,r1,r2))

		Mvx = GalerkinMatrices.Mcomp1
		Mvy = GalerkinMatrices.Mcomp2
		Mvz = GalerkinMatrices.Mcomp3
		Mbarvx = SplinesDLRintegs.Mbarcomp1
		Mbarvy = SplinesDLRintegs.Mbarcomp2
		Mbarvz = SplinesDLRintegs.Mbarcomp3
		TensorOperations.@tensor begin
			e1[1,:,:][ip2,i2] = V1[lp1,lp2,lp3,ip2] * (V2[l1,l2,l3,i2] * Mbarvx[lp1,l1] * Mvy[lp2,l2] * Mvz[lp3,l3])
			e1[2,:,:][ip2,i2] = V1[lp1,lp2,lp3,ip2] * (V2[l1,l2,l3,i2] * Mvx[lp1,l1] * Mbarvy[lp2,l2] * Mvz[lp3,l3])
			e1[3,:,:][ip2,i2] = V1[lp1,lp2,lp3,ip2] * (V2[l1,l2,l3,i2] * Mvx[lp1,l1] * Mvy[lp2,l2] * Mbarvz[lp3,l3])
		end

	    return e1
	end

	# e3_{i1',i1} = <X_{i1'},dX_{i1}/dx> in 1D, see compute_e3_tenop
	function compute_e3(X1::Matrix{Float64},X2::Matrix{Float64},fcoefs_deriv::Vector{ComplexF64})

	    gradX2 = Fourier.compute_grad(X2,fcoefs_deriv)
		e3 = X1'*gradX2

	    return e3
	end

	# e3_{i1',i1} = <X_{i1'},∇_x X_{i1}> over x (eq:L-equations), size (3,r1,r2). The gradient is computed in the Fourier basis
	function compute_e3_tenop(X1::Array{Float64,4},X2::Array{Float64,4},FourierCoefs3D::Fourier.FourierCoefsGrad3D)

	    r1 = size(X1)[end]
	    r2 = size(X2)[end]
	    e3 = zeros((3,r1,r2))

	    gradX2 = Fourier.compute_grad(X2,FourierCoefs3D)
		TensorOperations.@tensor begin
	    	e3[1,:,:][ip1,i1] = X1[m1,m2,m3,ip1] * gradX2[1,:,:,:,:][m1,m2,m3,i1]
	    	e3[2,:,:][ip1,i1] = X1[m1,m2,m3,ip1] * gradX2[2,:,:,:,:][m1,m2,m3,i1]
	    	e3[3,:,:][ip1,i1] = X1[m1,m2,m3,ip1] * gradX2[3,:,:,:,:][m1,m2,m3,i1]
		end

	    return e3
	end

	# e2_{i2',i2} = <V_{i2'},dV_{i2}/dv> in 1D, see compute_e2_tenop
	function compute_e2(V1::Matrix{Float64},V2::Matrix{Float64},SplinesDLRintegs::mySplines.DynamicalLowRankIntegrals1D)

		Mtilde = SplinesDLRintegs.Mtilde
		e2 = V1'*(Mtilde*V2)

	    return e2
	end

	# e2_{i2',i2} = <V_{i2'},∇_v V_{i2}> over v (eq:K-equations, eq:integral_vfuncs1), size (3,r1,r2)
	function compute_e2_tenop(V1::Array{Float64,4},V2::Array{Float64,4},GalerkinMatrices::mySplines.GalerkinMatrices3D,SplinesDLRintegs::mySplines.DynamicalLowRankIntegrals3D)

		r1 = size(V1)[end]
		r2 = size(V2)[end]
		e2 = zeros((3,r1,r2))

		Mvx = GalerkinMatrices.Mcomp1
		Mvy = GalerkinMatrices.Mcomp2
		Mvz = GalerkinMatrices.Mcomp3
		Mtildevx = SplinesDLRintegs.Mtildecomp1
		Mtildevy = SplinesDLRintegs.Mtildecomp2
		Mtildevz = SplinesDLRintegs.Mtildecomp3
		TensorOperations.@tensor begin
			e2[1,:,:][ip2,i2] = V1[lp1,lp2,lp3,ip2] * (V2[l1,l2,l3,i2] * Mtildevx[lp1,l1] * Mvy[lp2,l2] * Mvz[lp3,l3])
			e2[2,:,:][ip2,i2] = V1[lp1,lp2,lp3,ip2] * (V2[l1,l2,l3,i2] * Mvx[lp1,l1] * Mtildevy[lp2,l2] * Mvz[lp3,l3])
			e2[3,:,:][ip2,i2] = V1[lp1,lp2,lp3,ip2] * (V2[l1,l2,l3,i2] * Mvx[lp1,l1] * Mvy[lp2,l2] * Mtildevz[lp3,l3])
		end

	    return e2
	end

	# e4_{i1',i1} = <X_{i1'},E X_{i1}> in 1D, see compute_e4_tenop
	function compute_e4(X1::Matrix{Float64},X2::Matrix{Float64},E::Matrix{Float64})

		r1 = size(X1)[end]
		r2 = size(X2)[end]
		r3 = size(E)[end]
		e4 = zeros((r1,r2,r3))

		for k = 1:r3
			e4[:,:,k] = X1'*(E[:,k].*X2)
		end

	    return e4
	end

	# e4_{i1',i1} = <X_{i1'},E X_{i1}> over x (eq:L-equations) for the electric field E of size (3,Nx,Ny,Nz,r3), size (3,r1,r2,r3).
	# r3 is the number of electric fields, which is 1 in the solver
	function compute_e4_tenop(X1::Array{Float64,4},X2::Array{Float64,4},E::Array{Float64,5})

	    r1 = size(X1)[end]
	    r2 = size(X2)[end]
	    r3 = size(E)[end]
	    e4 = zeros((3,r1,r2,r3))

	    for k = 1:r3
			TensorOperations.@tensor begin
				e4[1,:,:,k][ip1,i1] = X1[m1,m2,m3,ip1] * (E[1,:,:,:,k].*X2)[m1,m2,m3,i1]
				e4[2,:,:,k][ip1,i1] = X1[m1,m2,m3,ip1] * (E[2,:,:,:,k].*X2)[m1,m2,m3,i1]
				e4[3,:,:,k][ip1,i1] = X1[m1,m2,m3,ip1] * (E[3,:,:,:,k].*X2)[m1,m2,m3,i1]
			end
	    end

	    return e4
	end

	# e6_{i1',i1,j1} = <X_{i1'},X_{i1} X_{j1}> over x (<X,XX> in eq:L-equations and eq:S-equations), size (r1,r2,r3).
	# The paper has no symbol e6 for this term
	function compute_e6_tenop(X1::Array{Float64,4},X2::Array{Float64,4},X3::Array{Float64,4})

	    r1 = size(X1)[end]
	    r2 = size(X2)[end]
	    r3 = size(X3)[end]
	    e6 = zeros((r1,r2,r3))

	    for j1 = 1:r3
			TensorOperations.@tensor begin
	        	e6[:,:,j1][ip1,i1] = X1[m1,m2,m3,ip1] * (X2.*X3[:,:,:,j1])[m1,m2,m3,i1]
			end
	    end

	    return e6
	end

	# Contraction of 1D tensors T1, T2, T3 with B-spline coefficients, see apply_tensor_kron_v_tenop!, with the result as return value
	function apply_tensor_kron_v_tenop(dtilde::AbstractArray{Float64,4},dbar::AbstractArray{Float64,4},T1::mySplines.AbstractBandedTensor,T2::mySplines.AbstractBandedTensor,T3::mySplines.AbstractBandedTensor)

		N1 = size(T1)[1]; N2 = size(T2)[1]; N3 = size(T3)[1]
		r1 = size(dtilde)[end]; r2 = size(dbar)[end]
		d = zeros(N1,N2,N3,r1,r2)
		apply_tensor_kron_v_tenop!(d,dtilde,dbar,T1,T2,T3)

	    return d
	end

	# Adds to d the contraction
	# d_{l1',l2',l3',i1,j1} = Σ_{l,k} d̃_{l1,l2,l3,i1} d̄_{k1,k2,k3,j1} T1_{l1',l1,k1} T2_{l2',l2,k2} T3_{l3',l3,k3}
	# in the order of eq:colltermLstep1. Every term of the projected collision term (eq:colltermL) has this form. The order
	# eq:colltermLstep2, which exploits the band structure of T1, T2, T3, is implemented in groupbandedtensors.jl
	function apply_tensor_kron_v_tenop!(d::Array{Float64,5},dtilde::AbstractArray{Float64,4},dbar::AbstractArray{Float64,4},T1::mySplines.AbstractBandedTensor,T2::mySplines.AbstractBandedTensor,T3::mySplines.AbstractBandedTensor)
		TensorOperations.@tensor begin
			d[lp1,lp2,lp3,i1,j1] += ( (T3[lp3,l3,k3] * dbar[k1,k2,k3,j1]) *
									  (T2[lp2,l2,k2] * dtilde[l1,l2,l3,i1]) *
									  T1[lp1,l1,k1] )
		end
	end

	# Projected contraction, see apply_tensor_kron_vproj_tenop!, with the result as return value
	function apply_tensor_kron_vproj_tenop(dtilde::AbstractArray{Float64,4},dbar::AbstractArray{Float64,4},T1::mySplines.AbstractBandedTensor,T2::mySplines.AbstractBandedTensor,T3::mySplines.AbstractBandedTensor)

		r1 = size(dtilde)[end]; r2 = size(dbar)[end]
		d = zeros(r1,r1,r2)
		apply_tensor_kron_vproj_tenop!(d,dtilde,dbar,T1,T2,T3)

	    return d
	end

	# Adds to d the contraction of apply_tensor_kron_v_tenop! multiplied with d̃_{l1',l2',l3',i2'} and summed over l1', l2', l3',
	# size (r,r,r). Every term of <V,C[V,V]> (last line of eq:integral_vfuncs1) has this form
	function apply_tensor_kron_vproj_tenop!(d::AbstractArray{Float64,3},dtilde::AbstractArray{Float64,4},dbar::AbstractArray{Float64,4},T1::mySplines.AbstractBandedTensor,T2::mySplines.AbstractBandedTensor,T3::mySplines.AbstractBandedTensor)
		TensorOperations.@tensor begin
			d[ip2,i2,j2] += ( (T3[lp3,l3,k3] * dbar[k1,k2,k3,j2]) *
							  (T2[lp2,l2,k2] * dtilde[l1,l2,l3,i2]) *
							  (T1[lp1,l1,k1] * dtilde[lp1,lp2,lp3,ip2]) )
		end
	end

	# Collision term C[V_{i2},V_{j2}] (eq:FP_lowrank) projected onto the B-splines, size (Nvx,Nvy,Nvz,r,r), i.e. eq:colltermL with V instead
	# of L, where phicoefs and psicoefs are the B-spline coefficients of φ_{j2} and ψ_{j2}.
	# CVV contains the minus sign from the integration by parts, so that it is -1 times the term (C[L,L]) defined in eq:colltermL:
	#   CVV_{l1',l2',l3',i2,j2} = ∫ B_l' C[V_{i2},V_{j2}] dv = -∫ ∇B_l'·( V_{i2} ∇φ_{j2} - H ψ_{j2} ∇V_{i2} ) dv
	# This method selects the tensors T^{s1,s2,s3} of the terms: phi1, phi2, phi3 are the components of ∇B_l'·∇φ; in psi11,...,psi33,
	# the first number is the direction in which B_l' is differentiated, the second one that for V
	function compute_CVV_tenop(Vcoefs::AbstractArray{Float64,4},phicoefs::AbstractArray{Float64,4},psicoefs::AbstractArray{Float64,4},GalerkinTensors::mySplines.GalerkinTensors3D)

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

		CVV = compute_CVV_tenop(Vcoefs,
								phicoefs,T1_phi1,T2_phi1,T3_phi1,
								phicoefs,T1_phi2,T2_phi2,T3_phi2,
								phicoefs,T1_phi3,T2_phi3,T3_phi3,
								psicoefs,T1_psi11,T2_psi11,T3_psi11,
								psicoefs,T1_psi12,T2_psi12,T3_psi12,
								psicoefs,T1_psi13,T2_psi13,T3_psi13,
								psicoefs,T1_psi21,T2_psi21,T3_psi21,
								psicoefs,T1_psi22,T2_psi22,T3_psi22,
								psicoefs,T1_psi23,T2_psi23,T3_psi23,
								psicoefs,T1_psi31,T2_psi31,T3_psi31,
								psicoefs,T1_psi32,T2_psi32,T3_psi32,
								psicoefs,T1_psi33,T2_psi33,T3_psi33)

	    return CVV
	end

	# CVV as the sum of all terms, -(phi1+phi2+phi3) + (psi11+...+psi33), where every term has its own coefficients of the potential and
	# its own tensors T1, T2, T3 for the directions v_x, v_y, v_z. Each term is a contraction as in apply_tensor_kron_v_tenop! with
	# d̃ = Vcoefs and d̄ = phicoefs_* or psicoefs_*
	function compute_CVV_tenop(Vcoefs::AbstractArray{Float64,4},
							   phicoefs_phi1::AbstractArray{Float64,4},T1_phi1::AbstractArray{Float64,3},T2_phi1::AbstractArray{Float64,3},T3_phi1::AbstractArray{Float64,3},
							   phicoefs_phi2::AbstractArray{Float64,4},T1_phi2::AbstractArray{Float64,3},T2_phi2::AbstractArray{Float64,3},T3_phi2::AbstractArray{Float64,3},
							   phicoefs_phi3::AbstractArray{Float64,4},T1_phi3::AbstractArray{Float64,3},T2_phi3::AbstractArray{Float64,3},T3_phi3::AbstractArray{Float64,3},
							   psicoefs_psi11::AbstractArray{Float64,4},T1_psi11::AbstractArray{Float64,3},T2_psi11::AbstractArray{Float64,3},T3_psi11::AbstractArray{Float64,3},
							   psicoefs_psi12::AbstractArray{Float64,4},T1_psi12::AbstractArray{Float64,3},T2_psi12::AbstractArray{Float64,3},T3_psi12::AbstractArray{Float64,3},
							   psicoefs_psi13::AbstractArray{Float64,4},T1_psi13::AbstractArray{Float64,3},T2_psi13::AbstractArray{Float64,3},T3_psi13::AbstractArray{Float64,3},
							   psicoefs_psi21::AbstractArray{Float64,4},T1_psi21::AbstractArray{Float64,3},T2_psi21::AbstractArray{Float64,3},T3_psi21::AbstractArray{Float64,3},
							   psicoefs_psi22::AbstractArray{Float64,4},T1_psi22::AbstractArray{Float64,3},T2_psi22::AbstractArray{Float64,3},T3_psi22::AbstractArray{Float64,3},
							   psicoefs_psi23::AbstractArray{Float64,4},T1_psi23::AbstractArray{Float64,3},T2_psi23::AbstractArray{Float64,3},T3_psi23::AbstractArray{Float64,3},
							   psicoefs_psi31::AbstractArray{Float64,4},T1_psi31::AbstractArray{Float64,3},T2_psi31::AbstractArray{Float64,3},T3_psi31::AbstractArray{Float64,3},
							   psicoefs_psi32::AbstractArray{Float64,4},T1_psi32::AbstractArray{Float64,3},T2_psi32::AbstractArray{Float64,3},T3_psi32::AbstractArray{Float64,3},
							   psicoefs_psi33::AbstractArray{Float64,4},T1_psi33::AbstractArray{Float64,3},T2_psi33::AbstractArray{Float64,3},T3_psi33::AbstractArray{Float64,3},)

	    phi_term = apply_tensor_kron_v_tenop(Vcoefs,phicoefs_phi1,T1_phi1,T2_phi1,T3_phi1) .+
				   apply_tensor_kron_v_tenop(Vcoefs,phicoefs_phi2,T1_phi2,T2_phi2,T3_phi2) .+
				   apply_tensor_kron_v_tenop(Vcoefs,phicoefs_phi3,T1_phi3,T2_phi3,T3_phi3)

	    psi_term = apply_tensor_kron_v_tenop(Vcoefs,psicoefs_psi11,T1_psi11,T2_psi11,T3_psi11) .+
				   apply_tensor_kron_v_tenop(Vcoefs,psicoefs_psi12,T1_psi12,T2_psi12,T3_psi12) .+
				   apply_tensor_kron_v_tenop(Vcoefs,psicoefs_psi13,T1_psi13,T2_psi13,T3_psi13) .+
				   apply_tensor_kron_v_tenop(Vcoefs,psicoefs_psi21,T1_psi21,T2_psi21,T3_psi21) .+
				   apply_tensor_kron_v_tenop(Vcoefs,psicoefs_psi22,T1_psi22,T2_psi22,T3_psi22) .+
				   apply_tensor_kron_v_tenop(Vcoefs,psicoefs_psi23,T1_psi23,T2_psi23,T3_psi23) .+
				   apply_tensor_kron_v_tenop(Vcoefs,psicoefs_psi31,T1_psi31,T2_psi31,T3_psi31) .+
				   apply_tensor_kron_v_tenop(Vcoefs,psicoefs_psi32,T1_psi32,T2_psi32,T3_psi32) .+
				   apply_tensor_kron_v_tenop(Vcoefs,psicoefs_psi33,T1_psi33,T2_psi33,T3_psi33)
	
	    CVV = -phi_term .+ psi_term
	    return CVV
	end

	# e5_{i2',i2,j2} = <V_{i2'},C[V_{i2},V_{j2}]> over v (eq:K-equations, eq:S-equations, last line of eq:integral_vfuncs1), size (r,r,r),
	# computed without storing CVV. As in compute_CVV_tenop, the minus sign from the integration by parts is included.
	# The paper has no symbol e5 for this term. This method selects the tensors T^{s1,s2,s3} of the terms as in compute_CVV_tenop
	function compute_e5_tenop(Vcoefs::AbstractArray{Float64,4},phicoefs::AbstractArray{Float64,4},psicoefs::AbstractArray{Float64,4},GalerkinTensors::mySplines.GalerkinTensors3D)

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

		e5 = compute_e5_tenop(Vcoefs,
							  phicoefs,T1_phi1,T2_phi1,T3_phi1,
							  phicoefs,T1_phi2,T2_phi2,T3_phi2,
							  phicoefs,T1_phi3,T2_phi3,T3_phi3,
							  psicoefs,T1_psi11,T2_psi11,T3_psi11,
							  psicoefs,T1_psi12,T2_psi12,T3_psi12,
							  psicoefs,T1_psi13,T2_psi13,T3_psi13,
							  psicoefs,T1_psi21,T2_psi21,T3_psi21,
							  psicoefs,T1_psi22,T2_psi22,T3_psi22,
							  psicoefs,T1_psi23,T2_psi23,T3_psi23,
							  psicoefs,T1_psi31,T2_psi31,T3_psi31,
							  psicoefs,T1_psi32,T2_psi32,T3_psi32,
							  psicoefs,T1_psi33,T2_psi33,T3_psi33)

	    return e5
	end

	# e5 as the sum of all terms, each with its own coefficients of the potential and its own tensors, as in compute_CVV_tenop
	function compute_e5_tenop(Vcoefs::AbstractArray{Float64,4},
							  phicoefs_phi1::AbstractArray{Float64,4},T1_phi1::AbstractArray{Float64,3},T2_phi1::AbstractArray{Float64,3},T3_phi1::AbstractArray{Float64,3},
							  phicoefs_phi2::AbstractArray{Float64,4},T1_phi2::AbstractArray{Float64,3},T2_phi2::AbstractArray{Float64,3},T3_phi2::AbstractArray{Float64,3},
							  phicoefs_phi3::AbstractArray{Float64,4},T1_phi3::AbstractArray{Float64,3},T2_phi3::AbstractArray{Float64,3},T3_phi3::AbstractArray{Float64,3},
							  psicoefs_psi11::AbstractArray{Float64,4},T1_psi11::AbstractArray{Float64,3},T2_psi11::AbstractArray{Float64,3},T3_psi11::AbstractArray{Float64,3},
							  psicoefs_psi12::AbstractArray{Float64,4},T1_psi12::AbstractArray{Float64,3},T2_psi12::AbstractArray{Float64,3},T3_psi12::AbstractArray{Float64,3},
							  psicoefs_psi13::AbstractArray{Float64,4},T1_psi13::AbstractArray{Float64,3},T2_psi13::AbstractArray{Float64,3},T3_psi13::AbstractArray{Float64,3},
							  psicoefs_psi21::AbstractArray{Float64,4},T1_psi21::AbstractArray{Float64,3},T2_psi21::AbstractArray{Float64,3},T3_psi21::AbstractArray{Float64,3},
							  psicoefs_psi22::AbstractArray{Float64,4},T1_psi22::AbstractArray{Float64,3},T2_psi22::AbstractArray{Float64,3},T3_psi22::AbstractArray{Float64,3},
							  psicoefs_psi23::AbstractArray{Float64,4},T1_psi23::AbstractArray{Float64,3},T2_psi23::AbstractArray{Float64,3},T3_psi23::AbstractArray{Float64,3},
							  psicoefs_psi31::AbstractArray{Float64,4},T1_psi31::AbstractArray{Float64,3},T2_psi31::AbstractArray{Float64,3},T3_psi31::AbstractArray{Float64,3},
							  psicoefs_psi32::AbstractArray{Float64,4},T1_psi32::AbstractArray{Float64,3},T2_psi32::AbstractArray{Float64,3},T3_psi32::AbstractArray{Float64,3},
							  psicoefs_psi33::AbstractArray{Float64,4},T1_psi33::AbstractArray{Float64,3},T2_psi33::AbstractArray{Float64,3},T3_psi33::AbstractArray{Float64,3},)

	    phi_term = apply_tensor_kron_vproj_tenop(Vcoefs,phicoefs_phi1,T1_phi1,T2_phi1,T3_phi1) .+
				   apply_tensor_kron_vproj_tenop(Vcoefs,phicoefs_phi2,T1_phi2,T2_phi2,T3_phi2) .+
				   apply_tensor_kron_vproj_tenop(Vcoefs,phicoefs_phi3,T1_phi3,T2_phi3,T3_phi3)

	    psi_term = apply_tensor_kron_vproj_tenop(Vcoefs,psicoefs_psi11,T1_psi11,T2_psi11,T3_psi11) .+
				   apply_tensor_kron_vproj_tenop(Vcoefs,psicoefs_psi12,T1_psi12,T2_psi12,T3_psi12) .+
				   apply_tensor_kron_vproj_tenop(Vcoefs,psicoefs_psi13,T1_psi13,T2_psi13,T3_psi13) .+
				   apply_tensor_kron_vproj_tenop(Vcoefs,psicoefs_psi21,T1_psi21,T2_psi21,T3_psi21) .+
				   apply_tensor_kron_vproj_tenop(Vcoefs,psicoefs_psi22,T1_psi22,T2_psi22,T3_psi22) .+
				   apply_tensor_kron_vproj_tenop(Vcoefs,psicoefs_psi23,T1_psi23,T2_psi23,T3_psi23) .+
				   apply_tensor_kron_vproj_tenop(Vcoefs,psicoefs_psi31,T1_psi31,T2_psi31,T3_psi31) .+
				   apply_tensor_kron_vproj_tenop(Vcoefs,psicoefs_psi32,T1_psi32,T2_psi32,T3_psi32) .+
				   apply_tensor_kron_vproj_tenop(Vcoefs,psicoefs_psi33,T1_psi33,T2_psi33,T3_psi33)
	
	    e5 = -phi_term .+ psi_term
	    return e5
	end

	# e5_{i2',i2,j2} from the B-spline coefficients of V and the already computed term CVV (last line of eq:integral_vfuncs1)
	function compute_e5_tenop(Vcoefs::AbstractArray{Float64,4},CVV::AbstractArray{Float64,5})
		TensorOperations.@tensor begin
			e5[ip2,i2,j2] := Vcoefs[lp1,lp2,lp3,ip2] * CVV[lp1,lp2,lp3,i2,j2] # shape (r,r,r)
		end
	    return e5
	end
end