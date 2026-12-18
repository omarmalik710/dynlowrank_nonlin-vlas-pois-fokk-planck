module mySplines
	using ..BSplineKit
	using ..LinearAlgebra
	using ..SparseArrays
	using ..TensorToolbox
	using ..TensorOperations
	using ..Trapz

	# 3D tensors T^{s1,s2,s3}_{l',l,k} (eq:colltermL), stored as banded tensor (BSplineKit) or as full array
	AbstractBandedTensor = Union{BandedTensor3D,AbstractArray{Float64,3}}

	# B-spline basis {B_l}, l = 1,...,N_v of order k (= order, i.e. piecewise polynomials of degree k-1) on [v_min,v_max]
	struct BSplines1D
		bsplines::RecombinedBSplineBasis
		order::Int64
		Nbsplines::Int64
	end

	# B-spline bases in the directions v_x, v_y, v_z (comp1, comp2, comp3), whose tensor product is the basis in v (eq:bsplinesbasis3D)
	struct BSplines3D
		bsplines_comp1::RecombinedBSplineBasis
		bsplines_comp2::RecombinedBSplineBasis
		bsplines_comp3::RecombinedBSplineBasis
		order_comp1::Int64
		order_comp2::Int64
		order_comp3::Int64
		Nbsplines_comp1::Int64
		Nbsplines_comp2::Int64
		Nbsplines_comp3::Int64
		Nbsplines::Int64
	end

	# Values B[n,l] = B_l(v_n) of the B-splines and of their first and second derivatives at given points v_n
	struct EvaluationMatrices1D
		B::SparseMatrixCSC{Float64,Int64}
		B_deriv1::SparseMatrixCSC{Float64,Int64}
		B_deriv2::SparseMatrixCSC{Float64,Int64}
	end

	# Evaluation matrices (see EvaluationMatrices1D) in the directions v_x, v_y, v_z
	struct EvaluationMatrices3D
		Bcomp1::SparseMatrixCSC{Float64,Int64}
		Bcomp2::SparseMatrixCSC{Float64,Int64}
		Bcomp3::SparseMatrixCSC{Float64,Int64}
		Bcomp1_deriv1::SparseMatrixCSC{Float64,Int64}
		Bcomp2_deriv1::SparseMatrixCSC{Float64,Int64}
		Bcomp3_deriv1::SparseMatrixCSC{Float64,Int64}
		Bcomp1_deriv2::SparseMatrixCSC{Float64,Int64}
		Bcomp2_deriv2::SparseMatrixCSC{Float64,Int64}
		Bcomp3_deriv2::SparseMatrixCSC{Float64,Int64}
	end

	# Integrals over v of products of two B-splines (eq:mass_surface, eq:inhomopoisson_tensorsys, eq:galerkinmatrices)
	struct GalerkinMatrices1D
		M::SparseMatrixCSC{Float64,Int64} # mass matrix, B_l'(v)*B_l(v)
		L::SparseMatrixCSC{Float64,Int64} # Cholesky factor M = L*L' (up to a permutation)
		S::SparseMatrixCSC{Float64,Int64} # stiffness matrix, dB_l'/dv*dB_l/dv
	end

	# Galerkin matrices (see GalerkinMatrices1D) in the directions v_x, v_y, v_z
	mutable struct GalerkinMatrices3D
		# Mass matrices M, B_l'(v)*B_l(v)
		Mcomp1::SparseMatrixCSC{Float64,Int64}
		Mcomp2::SparseMatrixCSC{Float64,Int64}
		Mcomp3::SparseMatrixCSC{Float64,Int64}
		# Cholesky factors, M = L*L' (up to a permutation)
		Lcomp1::SparseMatrixCSC{Float64,Int64}
		Lcomp2::SparseMatrixCSC{Float64,Int64}
		Lcomp3::SparseMatrixCSC{Float64,Int64}
		# Stiffness matrices S, dB_l'/dv*dB_l/dv
		Scomp1::SparseMatrixCSC{Float64,Int64}
		Scomp2::SparseMatrixCSC{Float64,Int64}
		Scomp3::SparseMatrixCSC{Float64,Int64}
	end

	# Integrals T^{s1,s2,s3}_{l',l,k} over v of products of three B-splines, where s1,s2,s3 are the orders of the derivatives
	# (eq:colltermL), in the directions v_x, v_y, v_z. The indices belong to the test function (l'), to V or L (l), and to the
	# Rosenbluth potential (k)
	mutable struct GalerkinTensors3D
		# T000: B_l'*B_l*B_k
		Tcomp1_000::AbstractBandedTensor
		Tcomp2_000::AbstractBandedTensor
		Tcomp3_000::AbstractBandedTensor
		# T101: dB_l'/dv*B_l*dB_k/dv
		Tcomp1_101::AbstractBandedTensor
		Tcomp2_101::AbstractBandedTensor
		Tcomp3_101::AbstractBandedTensor
		# T011: B_l'*dB_l/dv*dB_k/dv
		Tcomp1_011::AbstractBandedTensor
		Tcomp2_011::AbstractBandedTensor
		Tcomp3_011::AbstractBandedTensor
		# T112: dB_l'/dv*dB_l/dv*d²B_k/dv²
		Tcomp1_112::AbstractBandedTensor
		Tcomp2_112::AbstractBandedTensor
		Tcomp3_112::AbstractBandedTensor
	end

	# Integrals over v for the mass ∫V dv (eq:rho_vintegral) and for e1, e2 and the L-step (eq:galerkinmatrices)
	struct DynamicalLowRankIntegrals1D
		intB::Matrix{Float64} # Integrals of the B-splines, size (1,N_v)
		Mbar::SparseMatrixCSC{Float64,Int64} # M̄: B_l'(v)*v*B_l(v)
		Mtilde::SparseMatrixCSC{Float64,Int64} # M̃: B_l'(v)*dB_l/dv
	end

	# Integrals (see DynamicalLowRankIntegrals1D) in the directions v_x, v_y, v_z
	struct DynamicalLowRankIntegrals3D
		# Integrals of the B-splines, each of size (1,N_v)
		intBcomp1::Matrix{Float64}	
		intBcomp2::Matrix{Float64}	
		intBcomp3::Matrix{Float64}	
		# M̄: B_l'(v)*v*B_l(v)
		Mbarcomp1::SparseMatrixCSC{Float64,Int64}
		Mbarcomp2::SparseMatrixCSC{Float64,Int64}
		Mbarcomp3::SparseMatrixCSC{Float64,Int64}
		# M̃: B_l'(v)*dB_l/dv
		Mtildecomp1::SparseMatrixCSC{Float64,Int64}
		Mtildecomp2::SparseMatrixCSC{Float64,Int64}
		Mtildecomp3::SparseMatrixCSC{Float64,Int64}
	end

	# Parameters for the conjugate gradient solver of the Poisson equations for φ and ψ (alg:conjgrad_tensorsys): initial values
	# for the inner coefficients, operators for the left-hand side of eq:inhomopoisson_tensorsys, tolerance tol_CG, and maximum
	# number of iterations
	mutable struct ConjugateGradientParameters
		phicoefs_init::Array{Float64,N} where N <: Any
		psicoefs_init::Array{Float64,N} where N <: Any
		const apply_operator_phi::Function
		const apply_operator_psi::Function
		const tolerance::Float64
		const max_iterations::Int64
	end

	EvaluationMatrices = Union{EvaluationMatrices1D,EvaluationMatrices3D}
	GalerkinMatrices = Union{GalerkinMatrices1D,GalerkinMatrices3D}
	DynamicalLowRankIntegrals = Union{DynamicalLowRankIntegrals1D,DynamicalLowRankIntegrals3D}

	# Parameters for the conjugate gradient solver with zero as initial value. Ns are the numbers of inner B-splines in each
	# direction (N_v-2 each), r is the rank
	function initialize_cg_parameters(Ns::NTuple{N,Int64},r::Int64,apply_operator_phi::Function,apply_operator_psi::Function,tolerance::Float64,max_iterations::Int64) where N <: Any

		phicoefs_init = zeros(Ns...,r)
		psicoefs_init = zeros(Ns...,r)
		cg_params = mySplines.ConjugateGradientParameters(phicoefs_init,psicoefs_init,apply_operator_phi,apply_operator_psi,tolerance,max_iterations)
	    return cg_params
	end

	# B-spline basis of the given order on the breakpoints x, which are the distinct knots of eq:knots, recombined to satisfy the
	# boundary conditions boundconds (nothing: no conditions). Returns the basis and the number of B-splines
	function _compute_bsplines(x::Vector{Float64},order::Int64,boundconds)

		x_copy = copy(x)
		bsplines = BSplineBasis(BSplineOrder(order),x_copy)

		# Recombine B-splines to form a new basis that satisfies
		# the specified boundary conditions
		recbsplines = RecombinedBSplineBasis(bsplines,boundconds)
		Nrecbsplines = length(recbsplines)
		return (recbsplines,Nrecbsplines)
	end

	# B-spline basis in one direction (1D)
	function compute_bsplines(x::Vector{Float64},order::Int64,boundconds)

		(bsplines,Nbsplines) = _compute_bsplines(x,order,boundconds)
		BSplines = BSplines1D(bsplines,order,Nbsplines)
		return BSplines
	end

	# B-spline bases in three directions (3D), each with its own breakpoints, order and boundary conditions
	function compute_bsplines(x::Vector{Float64},y::Vector{Float64},z::Vector{Float64},orderx::Int64,ordery::Int64,orderz::Int64,bcondscomp1,bcondscomp2,bcondscomp3)

		(bsplinesx,Nbsplinesx) = _compute_bsplines(x,orderx,bcondscomp1)
		(bsplinesy,Nbsplinesy) = _compute_bsplines(y,ordery,bcondscomp2)
		(bsplinesz,Nbsplinesz) = _compute_bsplines(z,orderz,bcondscomp3)

		Nbsplines = Nbsplinesx*Nbsplinesy*Nbsplinesz
		BSplines = BSplines3D(bsplinesx,bsplinesy,bsplinesz,orderx,ordery,orderz,Nbsplinesx,Nbsplinesy,Nbsplinesz,Nbsplines)
		return BSplines
	end

	# Values at the points x_eval of the B-splines in one direction and of their first and second derivatives
	function _compute_evaluation_matrices(x_eval::Vector{Float64},bsplines::RecombinedBSplineBasis)

		B = collocation_matrix(bsplines,x_eval,SparseMatrixCSC{Float64})
		B_deriv1 = collocation_matrix(bsplines,x_eval,Derivative(1),SparseMatrixCSC{Float64})
		B_deriv2 = collocation_matrix(bsplines,x_eval,Derivative(2),SparseMatrixCSC{Float64})

		return (B,B_deriv1,B_deriv2)
	end

	# Evaluation matrices for the points x (1D). The values of V at these points are B*Vcoefs
	function compute_evaluation_matrices(x::Vector{Float64},BSplines::BSplines1D)

		bsplines = BSplines.bsplines
		(B,B_deriv1,B_deriv2) = _compute_evaluation_matrices(x,bsplines)

		EvaluationMatrices = EvaluationMatrices1D(B,B_deriv1,B_deriv2)
		return EvaluationMatrices
	end

	# Evaluation matrices for the tensor grid given by the points x, y, z (3D). The values of V on this grid are
	# spttm(Vcoefs,Bcomp1,Bcomp2,Bcomp3)
	function compute_evaluation_matrices(x::Vector{Float64},y::Vector{Float64},z::Vector{Float64},BSplines::BSplines3D)

		bsplinesx = BSplines.bsplines_comp1
		bsplinesy = BSplines.bsplines_comp2
		bsplinesz = BSplines.bsplines_comp3
		(Bx,Bx_deriv1,Bx_deriv2) = _compute_evaluation_matrices(x,bsplinesx)	
		(By,By_deriv1,By_deriv2) = _compute_evaluation_matrices(y,bsplinesy)	
		(Bz,Bz_deriv1,Bz_deriv2) = _compute_evaluation_matrices(z,bsplinesz)	

		EvaluationMatrices = EvaluationMatrices3D(Bx,By,Bz,Bx_deriv1,By_deriv1,Bz_deriv1,Bx_deriv2,By_deriv2,Bz_deriv2)
		return EvaluationMatrices
	end

	# Mass matrix M, its Cholesky factor L, and stiffness matrix S in one direction (eq:mass_surface, eq:inhomopoisson_tensorsys)
	function _compute_galerkin_matrices(bsplines::RecombinedBSplineBasis)

		M = SparseMatrixCSC( galerkin_matrix(bsplines, (Derivative(0),Derivative(0))) )
		L = compute_cholesky(M)
		S = SparseMatrixCSC( galerkin_matrix(bsplines, (Derivative(1),Derivative(1))) )

		return (M,L,S)
	end

	# Galerkin matrices M, L, S (1D)
	function compute_galerkin_matrices(BSplines::BSplines1D)

		bsplines = BSplines.bsplines
		(M,L,S) = _compute_galerkin_matrices(bsplines)

		GalerkinMatrices = GalerkinMatrices1D(M,L,S)
		return GalerkinMatrices
	end

	# Galerkin matrices M, L, S in the directions v_x, v_y, v_z (3D)
	function compute_galerkin_matrices(BSplines::BSplines3D)

		bsplinesx = BSplines.bsplines_comp1
		bsplinesy = BSplines.bsplines_comp2
		bsplinesz = BSplines.bsplines_comp3

		(Mx,Lx,Sx) = _compute_galerkin_matrices(bsplinesx)
		(My,Ly,Sy) = _compute_galerkin_matrices(bsplinesy)
		(Mz,Lz,Sz) = _compute_galerkin_matrices(bsplinesz)

		GalerkinMatrices = GalerkinMatrices3D(Mx,My,Mz,Lx,Ly,Lz,
											  Sx,Sy,Sz)
		return GalerkinMatrices
	end

	# Tensors T000, T101, T011, T112 in one direction, T^{s1,s2,s3}_{l',l,k} = ∫ B_l'^(s1) B_l^(s2) B_k^(s3) dv (eq:colltermL)
	function _compute_galerkin_tensors(bsplines::RecombinedBSplineBasis)

		T000 = galerkin_tensor(bsplines,(Derivative(0),Derivative(0),Derivative(0)))
		T101 = galerkin_tensor(bsplines,(Derivative(1),Derivative(0),Derivative(1)))
		T011 = galerkin_tensor(bsplines,(Derivative(0),Derivative(1),Derivative(1)))
		T112 = galerkin_tensor(bsplines,(Derivative(1),Derivative(1),Derivative(2)))

		return (T000,T101,T011,T112)
	end

	# Tensors T000, T101, T011, T112 in the directions v_x, v_y, v_z (3D)
	function compute_galerkin_tensors(bsplines::BSplines3D)

		bsplinesx = bsplines.bsplines_comp1
		bsplinesy = bsplines.bsplines_comp2
		bsplinesz = bsplines.bsplines_comp3
		(Tx000,Tx101,Tx011,Tx112) = _compute_galerkin_tensors(bsplinesx) 
		(Ty000,Ty101,Ty011,Ty112) = _compute_galerkin_tensors(bsplinesy) 
		(Tz000,Tz101,Tz011,Tz112) = _compute_galerkin_tensors(bsplinesz) 

		GalerkinTensors = GalerkinTensors3D(Tx000,Ty000,Tz000,Tx101,Ty101,Tz101,
											Tx011,Ty011,Tz011,Tx112,Ty112,Tz112)
		return GalerkinTensors
	end

	# Integrals in one direction: intB_l = ∫B_l dv, M̄_{l',l} = ∫B_l' v B_l dv and M̃_{l',l} = ∫B_l' dB_l/dv dv
	# (eq:rho_vintegral, eq:galerkinmatrices). For the advection tests, the weight v in M̄ can be replaced by 1 (advection = "ones") or
	# 0 ("zeros"); the default "off" gives the weight v of the VPFP equation
	function _compute_dynlowrank_integrals(bsplines::RecombinedBSplineBasis,order::Int64;advection="off"::String)
	
		# Integrals are computed using gauss-legendre quadrature, the library BSplineKit
		# employs a number of quadrature points that assumes the integrand is a piece-wise
		# polynomial of degree up to [2*order-2], where [order] is the order of the B-spline basis,
		# which corresponds to piece-wise polynomials of order [order-1]. The default number of
		# quadrature nodes in BSplineKit is computed using cld(x,y), which rounds x/y up to the
		# nearest integer. For M̄ with weight v, the degree of the integrand is [2*order-1]. However,
		# the rounding in cld(x,y) results in the same number of quadrature points for piece-wise polynomial
		# integrands of degree [2*order-2] and [2*order-1].
		# In conclusion: the default number of quadrature nodes in BSplineKit gives the exact value of all
		# following variables, including M̄ with weight v.
		
		advection = lowercase(advection)
		
		intB = galerkin_projection(v->1,bsplines)
		intB = reshape(intB,(1,size(intB)...))
		if advection == "off"
			Mbar = SparseMatrixCSC(galerkin_matrix(v->v,bsplines,(Derivative(0),Derivative(0))))
		elseif advection == "ones"
			Mbar = SparseMatrixCSC(galerkin_matrix(v->1,bsplines,(Derivative(0),Derivative(0))))
		elseif advection == "zeros"
			Mbar = SparseMatrixCSC(galerkin_matrix(v->0,bsplines,(Derivative(0),Derivative(0))))
		else
			error("[ERROR] Invalid flag: advection = $(advection). \nAccepted values are 'off', 'ones', or zeros'.")
		end
		Mtilde = SparseMatrixCSC(galerkin_matrix(bsplines,(Derivative(0),Derivative(1))))

		return (intB,Mbar,Mtilde)
	end

	# Integrals ∫B dv, M̄ and M̃ (1D)
	function compute_dynlowrank_integrals(BSplines::BSplines1D;advection="off"::String)

		bsplines = BSplines.bsplines
		order = BSplines.order
		(intB,Mbar,Mtilde) = _compute_dynlowrank_integrals(bsplines,order;advection=advection)

		DynamicalLowRankIntegrals = DynamicalLowRankIntegrals1D(intB,Mbar,Mtilde)
		return DynamicalLowRankIntegrals
	end

	# Integrals ∫B dv, M̄ and M̃ in the directions v_x, v_y, v_z (3D), where advection has one entry per direction
	function compute_dynlowrank_integrals(BSplines::BSplines3D;advection=("off","off","off")::NTuple{3,String})

		(advectionx,advectiony,advectionz) = advection
		bsplinesx = BSplines.bsplines_comp1
		bsplinesy = BSplines.bsplines_comp2
		bsplinesz = BSplines.bsplines_comp3
		orderx = BSplines.order_comp1
		ordery = BSplines.order_comp2
		orderz = BSplines.order_comp3
		(intBx,Mbarx,Mtildex) = _compute_dynlowrank_integrals(bsplinesx,orderx;advection=advectionx)
		(intBy,Mbary,Mtildey) = _compute_dynlowrank_integrals(bsplinesy,ordery;advection=advectiony)
		(intBz,Mbarz,Mtildez) = _compute_dynlowrank_integrals(bsplinesz,orderz;advection=advectionz)

		DynamicalLowRankIntegrals = DynamicalLowRankIntegrals3D(intBx,intBy,intBz,Mbarx,Mbary,Mbarz,Mtildex,Mtildey,Mtildez)
		return DynamicalLowRankIntegrals
	end

	# Cholesky factor L of a sparse symmetric positive definite matrix, M = L*Lᵀ. CHOLMOD permutes the rows and columns of M to
	# keep the factor sparse; the permutation is included in the returned matrix, so that M = L*Lᵀ holds but L is triangular
	# only up to this permutation
	function compute_cholesky(M::SparseMatrixCSC)
	    (N1,N2) = size(M)
	    @assert N1 == N2

	    cholfac = cholesky(M)
	    L = sparse(cholfac.L) # Cholesky factor
	    P = sparse(1:N1,cholfac.p,ones(N1)) # Permutation matrix

	    Lp = P'*L
	    return Lp
	end

	# QR decomposition V = Ṽ*R with respect to the inner product induced by the mass matrix M, Ṽᵀ*M*Ṽ = I (1D version of
	# alg:U-orthonormal_basis). The columns of V and Ṽ are B-spline coefficients
	function qr(V::Matrix{Float64},GalerkinMatrices::GalerkinMatrices1D)
		L = GalerkinMatrices.L # Cholesky factor M = LL' (up to a permutation)
		qrfac = LinearAlgebra.qr(L'*V)

		(Vtilde,R) = (Matrix(qrfac.Q),qrfac.R)
		Vtilde = L'\Vtilde
		return (Vtilde,R)
	end

	# QR decomposition with respect to the inner product induced by the mass matrix M⊗M⊗M (3D, alg:U-orthonormal_basis with
	# U_m = M in direction m), as needed for the orthonormal basis V̂ after the L-step (eq:thinQR). V and Ṽ are B-spline
	# coefficients of size (N1,N2,N3,r); R is of size (r,r) and acts on the last index
	function qr(V::Array{Float64,4},GalerkinMatrices::GalerkinMatrices3D)
		# Cholesky factors Mi = Li*Li' (up to a permutation)
		# in direction i = {1,2,3}
		L1 = GalerkinMatrices.Lcomp1
		L2 = GalerkinMatrices.Lcomp2
		L3 = GalerkinMatrices.Lcomp3

		(N1,N2,N3,r) = size(V) 
		dimens = [N1,N2,N3,r]
		rowinds = [4]; colinds = [1,2,3]
		W = tenmat(spttm(V,L1',L2',L3'),row=rowinds,col=colinds)'
		qrfac = LinearAlgebra.qr(W)

		(Vtilde,R) = (Matrix(qrfac.Q),qrfac.R)
		Vtilde = sptdm(matten(Vtilde',rowinds,colinds,dimens),L1',L2',L3')
		return (Vtilde,R)
	end

	# Sequence of m-mode products Y = X ×1 A1 ×2 A2 ×3 A3, where X is of size (M1,M2,M3,r), Y is of size (N1,N2,N3,r), and
	# A1, A2, A3 are sparse matrices of size (N1,M1), (N2,M2) and (N3,M3)
	function spttm(X::AbstractArray{Float64,4},A1::AbstractMatrix,A2::AbstractMatrix,A3::AbstractMatrix)
	    r = size(X)[end]
		(N1,_) = size(A1)
		(N2,M2) = size(A2)
		(N3,M3) = size(A3)
	
	    Y = deepcopy(X)
	    rowind = [1]; colinds = [2,3,4]; dimens = [N1,M2,M3,r]
	    Y = matten( A1*tenmat(Y,row=rowind,col=colinds), rowind,colinds,dimens)
	    rowind = [2]; colinds = [1,3,4]; dimens = [N1,N2,M3,r]
	    Y = matten( A2*tenmat(Y,row=rowind,col=colinds), rowind,colinds,dimens)
	    rowind = [3]; colinds = [1,2,4]; dimens = [N1,N2,N3,r]
	    Y = matten( A3*tenmat(Y,row=rowind,col=colinds), rowind,colinds,dimens)
	
	    return Y
	end

	# Solves the tensor linear system X ×1 U1 ×2 U2 = Y (alg:multilinear_system with d = 2), where X, Y are of size (N1,N2,r) and
	# U1, U2 are sparse matrices of size (N1,N1) and (N2,N2). Used for the boundary coefficients (eq:mass_surface)
	function sptdm(Y::AbstractArray{Float64,3},U1::AbstractMatrix,U2::AbstractMatrix)
	    (N1,N2,r) = size(Y)
	    dimens = [N1,N2,r]
	
	    X = deepcopy(Y)
	    rowind = [1]; colinds = [2,3]
	    X = matten( U1\tenmat(X,row=rowind,col=colinds), rowind,colinds,dimens)
	    rowind = [2]; colinds = [1,3]
	    X = matten( U2\tenmat(X,row=rowind,col=colinds), rowind,colinds,dimens)
	
	    return X
	end

	# Solves the tensor linear system X ×1 U1 ×2 U2 ×3 U3 = Y (alg:multilinear_system with d = 3), where X, Y are of size
	# (N1,N2,N3,r) and U1, U2, U3 are sparse matrices of size (N1,N1), (N2,N2) and (N3,N3). Used for the L-step (eq:L-equations2)
	# and for Galerkin projections onto the B-splines
	function sptdm(Y::AbstractArray{Float64,4},U1::AbstractMatrix,U2::AbstractMatrix,U3::AbstractMatrix)
	    (N1,N2,N3,r) = size(Y)
	    dimens = [N1,N2,N3,r]
	
	    X = deepcopy(Y)
	    rowind = [1]; colinds = [2,3,4]
	    X = matten( U1\tenmat(X,row=rowind,col=colinds), rowind,colinds,dimens)
	    rowind = [2]; colinds = [1,3,4]
	    X = matten( U2\tenmat(X,row=rowind,col=colinds), rowind,colinds,dimens)
	    rowind = [3]; colinds = [1,2,4]
	    X = matten( U3\tenmat(X,row=rowind,col=colinds), rowind,colinds,dimens)
	
	    return X
	end

	# Contribution of a single 3D knot segment to the integrals computed by integrate_bsplines_gaussquad, added to output:
	# integrand holds the values of the function at the quadrature points of the segment, ms are the indices of the segment, and
	# ioffs the numbers of B-splines removed at the left boundary by boundary conditions
	function _integrate_bsplines_gaussquad!(output::Array{Float64,3},integrand::Array{Float64,3},bsplines::NTuple{3,RecombinedBSplineBasis},quadpoints::NTuple{3,Vector{Float64}},weights::NTuple{3,Vector{Float64}},ms::NTuple{3,Int64},ioffs::NTuple{3,Int64})

		(bsplinesx,bsplinesy,bsplinesz) = bsplines
		(x_quad,y_quad,z_quad) = quadpoints
		(x_weights,y_weights,z_weights) = weights
		(m1,m2,m3) = ms
		(i1off,i2off,i3off) = ioffs

		nx_quad = length(x_quad)
		ny_quad = length(y_quad)
		nz_quad = length(z_quad)
		@inbounds for q3 = 1:nz_quad
			z = z_quad[q3]
			wz = z_weights[q3]
			i3last = m3 - i3off
			(_,bi3s) = evaluate_all(bsplinesz, z; ileft = i3last)
			for q2 = 1:ny_quad
				y = y_quad[q2]
				wy = y_weights[q2]
				i2last = m2 - i2off
				(_,bi2s) = evaluate_all(bsplinesy, y; ileft = i2last)
				for q1 = 1:nx_quad
					x = x_quad[q1]
					wx = x_weights[q1]
					i1last = m1 - i1off
					(_,bi1s) = evaluate_all(bsplinesx, x; ileft = i1last)
					factor = wx*wy*wz*integrand[q1,q2,q3]
					for (deltai3, bi3) ∈ pairs(bi3s)
						i3 = i3last + 1 - deltai3
						if i3 ∉ axes(output,3)  # this can be true for recombined bases
							continue
						end
						factorz = factor*bi3
						for (deltai2, bi2) ∈ pairs(bi2s)
							i2 = i2last + 1 - deltai2
							if i2 ∉ axes(output,2)  # this can be true for recombined bases
								continue
							end
							factoryz = factorz*bi2
							for (deltai1, bi1) ∈ pairs(bi1s)
								i1 = i1last + 1 - deltai1
								if i1 ∉ axes(output,1)  # this can be true for recombined bases
									continue
								end
								output[i1,i2,i3] += factoryz*bi1
							end
						end
					end
				end
			end
		end

		return output
	end

	# Integrals ∫ g(v) B_l1'(v_x) B_l2'(v_y) B_l3'(v_z) dv of the function g = integfunc(vx,vy,vz) with all B-splines, size (N1,N2,N3).
	# quadpoints and quadweights are Gauss-Legendre points and weights on [-1,1] for each direction. Solving the mass matrix
	# system with this right-hand side (sptdm) gives the B-spline coefficients of the projection of g
	function integrate_bsplines_gaussquad(integfunc::Function,bsplines::NTuple{3,RecombinedBSplineBasis},quadpoints::NTuple{3,Vector{Float64}},quadweights::NTuple{3,Vector{Float64}})
		# Based on the 'galerkin_projection!()' function in the BSplineKit package

		bsplinesx = bsplines[1]
		bsplinesy = bsplines[2]
		bsplinesz = bsplines[3]

		# Knots 't' defining the 'n' B-splines
		tx = bsplinesx.B.t
		ty = bsplinesy.B.t
		tz = bsplinesz.B.t
		Nx = bsplinesx.B.N
		Ny = bsplinesy.B.N
		Nz = bsplinesz.B.N

	    (x_quad,y_quad,z_quad) = quadpoints
	    (x_weights,y_weights,z_weights) = quadweights
		nx_quad = length(x_quad)
		ny_quad = length(y_quad)
		nz_quad = length(z_quad)

		# Indices corresponding to final knots in x, y, and z
    	m1last = last(eachindex(tx))
    	m2last = last(eachindex(ty))
    	m3last = last(eachindex(tz))
		# Constraints on B-splines to satisfy boundary conditions;
		# returns a zero-tuple when no boundary conditions are imposed
		constraintsx = BSplineKit.Recombinations.num_constraints(bsplinesx)
		constraintsy = BSplineKit.Recombinations.num_constraints(bsplinesy)
		constraintsz = BSplineKit.Recombinations.num_constraints(bsplinesz)
    	i1off = first(constraintsx)
    	i2off = first(constraintsy)
    	i3off = first(constraintsz)
		ioffs = (i1off,i2off,i3off)

		# For each constraint on each boundary, remove one B-spline
		Nx = Nx - sum(constraintsx)
		Ny = Ny - sum(constraintsy)
		Nz = Nz - sum(constraintsz)

    	# We loop over all knot segments Ω[n] = (ts[n], ts[n + 1]).
    	# For all B-splines with support in this segment, we integrate the product
    	# B[i] * f over this segment, adding the result to the output.
		integrand = zeros(nx_quad,ny_quad,nz_quad)
	    output = zeros((Nx,Ny,Nz))
    	@inbounds for m3 in eachindex(tz)
			m3 == m3last && break
			(tz_m3, tz_m3p1) = (tz[m3], tz[m3+1])
			tz_m3p1 == tz_m3 && continue  # interval of length = 0
			zs = 0.5*( (tz_m3p1-tz_m3)*z_quad .+ (tz_m3p1+tz_m3) )
			wzs = 0.5*(tz_m3p1-tz_m3)*z_weights
    		for m2 in eachindex(ty)
				m2 == m2last && break
				(ty_m2, ty_m2p1) = (ty[m2], ty[m2+1])
				ty_m2p1 == ty_m2 && continue  # interval of length = 0
				ys = 0.5*( (ty_m2p1-ty_m2)*y_quad .+ (ty_m2p1+ty_m2) )
				wys = 0.5*(ty_m2p1-ty_m2)*y_weights
    			for m1 in eachindex(tx)
					m1 == m1last && break
					(tx_m1, tx_m1p1) = (tx[m1], tx[m1+1])
					tx_m1p1 == tx_m1 && continue  # interval of length = 0
					xs = 0.5*( (tx_m1p1-tx_m1)*x_quad .+ (tx_m1p1+tx_m1) )
					wxs = 0.5*(tx_m1p1-tx_m1)*x_weights

					ms = (m1,m2,m3)
					quadpoints_unnorm = (xs,ys,zs)
					quadweights_unnorm = (wxs,wys,wzs)
					integrand .= integfunc(xs,ys,zs)
					_integrate_bsplines_gaussquad!(output,integrand,bsplines,quadpoints_unnorm,quadweights_unnorm,ms,ioffs)
				end
			end
    	end

    	return output
	end

	# 5D integrals ∫ g(x1,y1,x2,y2,z2) B_l'(x1) B_l(y1) B_k1(x2) B_k2(y2) B_k3(z2) d(x1,y1,x2,y2,z2) with all B-splines, size
	# (Nx1,Ny1,Nx2,Ny2,Nz2), where g = integfunc. With g = A(|v-v'|), (x1,y1) as coordinates of v on a face of the domain and
	# (x2,y2,z2) = v', this is the boundary tensor T_{l',l,k1,k2,k3} of eq:mass_surface2 without the factor c.
	# derivs are the orders of the derivatives of the B-splines in each direction
	function integrate_bsplines_gaussquad2(integfunc::Function,bsplines::NTuple{5,RecombinedBSplineBasis},quadpoints::NTuple{5,Vector{Float64}},quadweights::NTuple{5,Vector{Float64}},derivs::NTuple{5,BSplineKit.Derivative})
		# Based on the 'galerkin_projection!()' function in the BSplineKit package

		bsplinesx1 = bsplines[1]; bsplinesy1 = bsplines[2];
		bsplinesx2 = bsplines[3]; bsplinesy2 = bsplines[4]; bsplinesz2 = bsplines[5]
		orderx1 = order(bsplinesx1); ordery1 = order(bsplinesy1)
		orderx2 = order(bsplinesx2); ordery2 = order(bsplinesy2); orderz2 = order(bsplinesz2)
		derivsx1 = derivs[1]; derivsy1 = derivs[2];
		derivsx2 = derivs[3]; derivsy2 = derivs[4]; derivsz2 = derivs[5]
		
		# Knots 't' defining the 'n' B-splines
		tx1 = bsplinesx1.B.t; ty1 = bsplinesy1.B.t
		tx2 = bsplinesx2.B.t; ty2 = bsplinesy2.B.t; tz2 = bsplinesz2.B.t
		Nx1 = bsplinesx1.B.N; Ny1 = bsplinesy1.B.N
		Nx2 = bsplinesx2.B.N; Ny2 = bsplinesy2.B.N; Nz2 = bsplinesz2.B.N

		# Ignore the first and last (repeated) 'order-1' knots.
		# (NOTE: this assumes distinct inner knots!!)
		# To correct the B-spline indices in the following loops,
		# 'order-1' will be added back
		tx1 = tx1[orderx1 : end-orderx1+1]; ty1 = ty1[ordery1 : end-ordery1+1]
		tx2 = tx2[orderx2 : end-orderx2+1]; ty2 = ty2[ordery2 : end-ordery2+1]; tz2 = tz2[orderz2 : end-orderz2+1]

	    (x1_quad,y1_quad,x2_quad,y2_quad,z2_quad) = quadpoints
	    (x1_weights,y1_weights,x2_weights,y2_weights,z2_weights) = quadweights
		nx1_quad = length(x1_quad); ny1_quad = length(y1_quad)
		nx2_quad = length(x2_quad); ny2_quad = length(y2_quad); nz2_quad = length(z2_quad)

		## Indices corresponding to final knots in x1, y1, x2, y2, and z2
    	m1last = last(eachindex(tx1)); m2last = last(eachindex(ty1))
    	m3last = last(eachindex(tx2)); m4last = last(eachindex(ty2)); m5last = last(eachindex(tz2))
		# Constraints on B-splines to satisfy boundary conditions;
		# returns a zero-tuple when no boundary conditions are imposed
    	constraintsx1 = BSplineKit.Recombinations.num_constraints(bsplinesx1)
    	constraintsy1 = BSplineKit.Recombinations.num_constraints(bsplinesy1)
    	constraintsx2 = BSplineKit.Recombinations.num_constraints(bsplinesx2)
    	constraintsy2 = BSplineKit.Recombinations.num_constraints(bsplinesy2)
    	constraintsz2 = BSplineKit.Recombinations.num_constraints(bsplinesz2)
    	i1off = first(constraintsx1); i2off = first(constraintsy1)
    	i3off = first(constraintsx2); i4off = first(constraintsy2); i5off = first(constraintsz2)

		# For each constraint on each boundary, remove one B-spline
		Nx1 = Nx1 - sum(constraintsx1); Ny1 = Ny1 - sum(constraintsy1)
		Nx2 = Nx2 - sum(constraintsx2); Ny2 = Ny2 - sum(constraintsy2); Nz2 = Nz2 - sum(constraintsz2)

    	# We loop over all knot segments Ω[n] = (ts[n], ts[n + 1]).
    	# For all B-splines with support in this segment, we integrate the product
    	# B[i] * f over this segment, adding the result to the output.
		Bx1_weighted = zeros((nx1_quad,orderx1)); By1_weighted = zeros((ny1_quad,ordery1))
		Bx2_weighted = zeros((nx2_quad,orderx2)); By2_weighted = zeros((ny2_quad,ordery2)); Bz2_weighted = zeros((nz2_quad,orderz2))
		integrand = zeros(nx1_quad,ny1_quad,nx2_quad,ny2_quad,nz2_quad)
	    temp = zeros((orderx1,ordery1,orderx2,ordery2,orderz2))
	    output = zeros((Nx1,Ny1,Nx2,Ny2,Nz2))
    	@inbounds for m5 in eachindex(tz2)
			m5 == m5last && break
			(tz2_m5, tz2_m5p1) = (tz2[m5], tz2[m5+1])
			i5last = m5 - i5off + orderz2 - 1
			i5inds = (i5last-orderz2+1):i5last

			z2s = 0.5*( (tz2_m5p1-tz2_m5)*z2_quad .+ (tz2_m5p1+tz2_m5) )
			wz2s = 0.5*(tz2_m5p1-tz2_m5)*z2_weights
			for q in eachindex(z2s)
				Bz2_weighted[q,:] .= wz2s[q].*evaluate_all.(bsplinesz2,z2s[q],derivsz2;ileft=i5last)[2][end:-1:1]
			end

    		for m4 in eachindex(ty2)
				m4 == m4last && break
				(ty2_m4, ty2_m4p1) = (ty2[m4], ty2[m4+1])
				i4last = m4 - i4off + ordery2 - 1
				i4inds = (i4last-ordery2+1):i4last

				y2s = 0.5*( (ty2_m4p1-ty2_m4)*y2_quad .+ (ty2_m4p1+ty2_m4) )
				wy2s = 0.5*(ty2_m4p1-ty2_m4)*y2_weights
				for q in eachindex(y2s)
					By2_weighted[q,:] .= wy2s[q].*evaluate_all.(bsplinesy2,y2s[q],derivsy2;ileft=i4last)[2][end:-1:1]
				end

    			for m3 in eachindex(tx2)
					m3 == m3last && break
					(tx2_m3, tx2_m3p1) = (tx2[m3], tx2[m3+1])
					i3last = m3 - i3off + orderx2 - 1
					i3inds = (i3last-orderx2+1):i3last

					x2s = 0.5*( (tx2_m3p1-tx2_m3)*x2_quad .+ (tx2_m3p1+tx2_m3) )
					wx2s = 0.5*(tx2_m3p1-tx2_m3)*x2_weights
					for q in eachindex(x2s)
						Bx2_weighted[q,:] .= wx2s[q].*evaluate_all.(bsplinesx2,x2s[q],derivsx2;ileft=i3last)[2][end:-1:1]
					end

    				for m2 in eachindex(ty1)
						m2 == m2last && break
						(ty1_m2, ty1_m2p1) = (ty1[m2], ty1[m2+1])
						i2last = m2 - i2off + ordery1 - 1
						i2inds = (i2last-ordery1+1):i2last

						y1s = 0.5*( (ty1_m2p1-ty1_m2)*y1_quad .+ (ty1_m2p1+ty1_m2) )
						wy1s = 0.5*(ty1_m2p1-ty1_m2)*y1_weights
						for q in eachindex(y1s)
							By1_weighted[q,:] .= wy1s[q].*evaluate_all.(bsplinesy1,y1s[q],derivsy1;ileft=i2last)[2][end:-1:1]
						end

    					for m1 in eachindex(tx1)
							m1 == m1last && break
							(tx1_m1, tx1_m1p1) = (tx1[m1], tx1[m1+1])
							i1last = m1 - i1off + orderx1 - 1
							i1inds = (i1last-orderx1+1):i1last

							x1s = 0.5*( (tx1_m1p1-tx1_m1)*x1_quad .+ (tx1_m1p1+tx1_m1) )
							wx1s = 0.5*(tx1_m1p1-tx1_m1)*x1_weights
							for q in eachindex(x1s)
								Bx1_weighted[q,:] .= wx1s[q].*evaluate_all.(bsplinesx1,x1s[q],derivsx1;ileft=i1last)[2][end:-1:1]
							end

							integrand .= integfunc(x1s,y1s,x2s,y2s,z2s)
							TensorOperations.@tensor temp[lp,l,k1,k2,k3] = integrand[q1,q2,q3,q4,q5] * Bx1_weighted[q1,lp] * By1_weighted[q2,l] * Bx2_weighted[q3,k1] * By2_weighted[q4,k2] * Bz2_weighted[q5,k3]
							output[i1inds,i2inds,i3inds,i4inds,i5inds] += temp
						end
					end
				end
			end
    	end

    	return output
	end

	# The same integrals without derivatives of the B-splines
	function integrate_bsplines_gaussquad2(integfunc::Function,bsplines::NTuple{5,RecombinedBSplineBasis},quadpoints::NTuple{5,Vector{Float64}},quadweights::NTuple{5,Vector{Float64}})

		derivsx1 = Derivative(0); derivsy1 = Derivative(0);
		derivsx2 = Derivative(0); derivsy2 = Derivative(0); derivsz2 = Derivative(0)
		derivs = (derivsx1,derivsy1,derivsx2,derivsy2,derivsz2)

		output = integrate_bsplines_gaussquad2(integfunc,bsplines,quadpoints,quadweights,derivs)
    	return output
	end

	# Points, weighted B-spline values and B-spline indices for every knot segment of a 1D basis, as in the
	# loops of integrate_bsplines_gaussquad2: for segment m, Bw[m][q,:] are the weighted values of the
	# 'order' B-splines with support on the segment at quadrature point q, with indices inds[m]
	function _segment_quadrature(bsplines::RecombinedBSplineBasis,quadpoints::Vector{Float64},quadweights::Vector{Float64},deriv::BSplineKit.Derivative)
		k = order(bsplines)
		t = bsplines.B.t[k:end-k+1]
		ioff = first(BSplineKit.Recombinations.num_constraints(bsplines))
		nseg = length(t)-1
		pts = Vector{Vector{Float64}}(undef,nseg)
		Bw = Vector{Matrix{Float64}}(undef,nseg)
		inds = Vector{UnitRange{Int64}}(undef,nseg)
		for m = 1:nseg
			ilast = m - ioff + k - 1
			inds[m] = (ilast-k+1):ilast
			pts[m] = 0.5*( (t[m+1]-t[m])*quadpoints .+ (t[m+1]+t[m]) )
			ws = 0.5*(t[m+1]-t[m])*quadweights
			Bw[m] = zeros(length(quadpoints),k)
			for q in eachindex(quadpoints)
				Bw[m][q,:] .= ws[q].*evaluate_all.(bsplines,pts[m][q],deriv;ileft=ilast)[2][end:-1:1]
			end
		end
		return (pts,Bw,inds)
	end

	# Multithreaded version of integrate_bsplines_gaussquad2 writing into the preallocated array 'output'
	# (same quadrature, same result up to round-off). The (y2,z2) knot-segment pairs are distributed over the
	# threads; segment pairs processed at the same time are coloured by (m4 mod k4, m5 mod k5), so that they
	# write to disjoint index blocks of 'output'. Assumes bases without boundary conditions (no recombination)
	function integrate_bsplines_gaussquad2_threaded!(output::AbstractArray{Float64,5},integfunc::Function,bsplines::NTuple{5,RecombinedBSplineBasis},quadpoints::NTuple{5,Vector{Float64}},quadweights::NTuple{5,Vector{Float64}},derivs::NTuple{5,BSplineKit.Derivative};
	                                                 progress::Bool=false)
		segs = ntuple(d->_segment_quadrature(bsplines[d],quadpoints[d],quadweights[d],derivs[d]),5)
		@assert size(output) == ntuple(d->bsplines[d].B.N,5) "[ERROR] output has the wrong size (bases with boundary conditions are not supported)"
		nsegs = ntuple(d->length(segs[d][1]),5)
		ks = ntuple(d->order(bsplines[d]),5)
		nq = ntuple(d->length(quadpoints[d]),5)
		fill!(output,0.0)

		ncolours = ks[4]*ks[5]
		done = Threads.Atomic{Int}(0)
		ntotal = nsegs[4]*nsegs[5]
		for colour = 0:ncolours-1
			c4 = colour % ks[4]; c5 = colour ÷ ks[4]
			pairs = [(m4,m5) for m5 in 1:nsegs[5] for m4 in 1:nsegs[4] if (m4-1) % ks[4] == c4 && (m5-1) % ks[5] == c5]
			Threads.@threads for (m4,m5) in pairs
				(y2s,By2,i4inds) = (segs[4][1][m4],segs[4][2][m4],segs[4][3][m4])
				(z2s,Bz2,i5inds) = (segs[5][1][m5],segs[5][2][m5],segs[5][3][m5])
				integrand = zeros(nq)
				temp = zeros(ks)
				for m3 = 1:nsegs[3]
					(x2s,Bx2,i3inds) = (segs[3][1][m3],segs[3][2][m3],segs[3][3][m3])
					for m2 = 1:nsegs[2]
						(y1s,By1,i2inds) = (segs[2][1][m2],segs[2][2][m2],segs[2][3][m2])
						for m1 = 1:nsegs[1]
							(x1s,Bx1,i1inds) = (segs[1][1][m1],segs[1][2][m1],segs[1][3][m1])
							integrand .= integfunc(x1s,y1s,x2s,y2s,z2s)
							TensorOperations.@tensor temp[lp,l,k1,k2,k3] = integrand[q1,q2,q3,q4,q5] * Bx1[q1,lp] * By1[q2,l] * Bx2[q3,k1] * By2[q4,k2] * Bz2[q5,k3]
							@views output[i1inds,i2inds,i3inds,i4inds,i5inds] .+= temp
						end
					end
				end
				n = Threads.atomic_add!(done,1) + 1
				if progress && (n % max(1,ntotal÷20) == 0)
					println("    $(round(100*n/ntotal,digits=1)) % of the knot-segment pairs done"); flush(stdout)
				end
			end
		end
		return output
	end

	# Applies the operator on the left-hand side of eq:inhomopoisson_tensorsys to the inner coefficients X, size (Nx-2,Ny-2,Nz-2):
	# only the entries l',l = 2,...,N_v-1 of the mass and stiffness matrices enter
	function apply_poisson1_tenop_nobconds(X::Array{Float64,3},GalerkinMatrices::GalerkinMatrices3D)
		Nx = size(GalerkinMatrices.Mcomp1)[1]
		Ny = size(GalerkinMatrices.Mcomp2)[1]
		Nz = size(GalerkinMatrices.Mcomp3)[1]
	    Mx = view(GalerkinMatrices.Mcomp1, 2:Nx-1, 2:Nx-1)
	    My = view(GalerkinMatrices.Mcomp2, 2:Ny-1, 2:Ny-1)
	    Mz = view(GalerkinMatrices.Mcomp3, 2:Nz-1, 2:Nz-1)
	    Sx = view(GalerkinMatrices.Scomp1, 2:Nx-1, 2:Nx-1)
	    Sy = view(GalerkinMatrices.Scomp2, 2:Ny-1, 2:Ny-1)
	    Sz = view(GalerkinMatrices.Scomp3, 2:Nz-1, 2:Nz-1)

		Y = apply_poisson1_tenop(X,Mx,My,Mz,Sx,Sy,Sz)
	    return Y
	end

	# Y = X ×1 S ×2 M ×3 M + X ×1 M ×2 S ×3 M + X ×1 M ×2 M ×3 S with the given mass matrices Mx, My, Mz and stiffness matrices
	# Sx, Sy, Sz (operator 𝒜 in alg:conjgrad_tensorsys, left-hand side of eq:inhomopoisson_tensorsys)
	function apply_poisson1_tenop(X::Array{Float64,3},Mx::AbstractMatrix{Float64},My::AbstractMatrix{Float64},Mz::AbstractMatrix{Float64},
								  Sx::AbstractMatrix{Float64},Sy::AbstractMatrix{Float64},Sz::AbstractMatrix{Float64})
		TensorOperations.@tensor begin	
			Y[lp1,lp2,lp3] := (X[l1,l2,l3] * Sx[lp1,l1] * My[lp2,l2] * Mz[lp3,l3]) +
			                  (X[l1,l2,l3] * Mx[lp1,l1] * Sy[lp2,l2] * Mz[lp3,l3]) +
			                  (X[l1,l2,l3] * Mx[lp1,l1] * My[lp2,l2] * Sz[lp3,l3])
		end
	    return Y
	end

	# Conjugate gradient method, see conjugate_gradient!, with the solution as return value. The solution is accumulated from
	# zero, so that only X0 = 0 gives the correct result; the solver always uses this initial value
	function conjugate_gradient(X0::AbstractArray{Float64,3},Y::AbstractArray{Float64,3},GalerkinMatrices::GalerkinMatrices3D;apply_operator=apply_poisson1_tenop_nobconds::Function,tol=1e-9::Float64,maxiters=500::Int64)
	    (N1,N2,N3) = size(X0)
	    X = zeros((N1,N2,N3))
		conjugate_gradient!(X,X0,Y,GalerkinMatrices;apply_operator=apply_operator,tol=tol,maxiters=maxiters)
		return X
	end

	# Conjugate gradient method for the tensor linear system 𝒜(X) = Y (alg:conjgrad_tensorsys), where 𝒜 = apply_operator and X0 is
	# the initial value. X, R, P, alpha, beta are the quantities 𝒳_k, ℛ_k, 𝒫_k, α_k, β_k of the algorithm. Stops when
	# sqrt(<R,𝒜(R)>) < tol. The updates are added to X, which must therefore contain X0 or, for X0 = 0, zeros on entry
	function conjugate_gradient!(X::AbstractArray{Float64,3},X0::AbstractArray{Float64,3},Y::AbstractArray{Float64,3},GalerkinMatrices::GalerkinMatrices3D;apply_operator=apply_poisson1_tenop_nobconds::Function,tol=1e-9::Float64,maxiters=500::Int64)
	    (N1,N2,N3) = size(X0)
	    NDom = N1*N2*N3
	    iters = 0
		AX0 = apply_operator(X0,GalerkinMatrices)
		R = reshape(Y .- AX0,(NDom,))
		P = zeros((NDom,))
		beta = 0.0
		i = 0
		while i < maxiters
			P = R .+ beta*P
			P_reshp = reshape(P,(N1,N2,N3))
			AP = reshape(apply_operator(P_reshp,GalerkinMatrices),(NDom,))
			RR = dot(R,R)
			alpha = RR/dot(P,AP)
			X .= X .+ alpha*P_reshp
			R = R .- alpha*AP
			R_reshp = reshape(R,(N1,N2,N3))
			AR = reshape(apply_operator(R_reshp,GalerkinMatrices),(NDom,))
			error = sqrt(dot(R,AR))
			if error < tol
				#println("Converged after $(i) iterations")
				break
			end
			beta = dot(R,R)/RR
			i = i + 1
		end
		iters = i
		if iters == maxiters
			println("Error: CG failed to converge within $(maxiters) iterations!")
		end
	end
end