module mySplines
	using ..BSplineKit
	using ..LinearAlgebra
	using ..SparseArrays
	using ..TensorToolbox
	using ..TensorOperations
	using ..Trapz

	AbstractSparseMatrix = Union{SparseMatrixCSC{Float64,Int64},Adjoint{Float64,SparseMatrixCSC{Float64,Int64}},Diagonal{Float64}}
	AbstractBandedTensor = Union{BandedTensor3D,AbstractArray{Float64,3}}

	struct BSplines1D
		bsplines::RecombinedBSplineBasis
		order::Int64
		Nbsplines::Int64
	end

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

	struct EvaluationMatrices1D
		B::SparseMatrixCSC{Float64,Int64}
		B_deriv1::SparseMatrixCSC{Float64,Int64}
		B_deriv2::SparseMatrixCSC{Float64,Int64}
		B_deriv3::SparseMatrixCSC{Float64,Int64}
		B_deriv4::SparseMatrixCSC{Float64,Int64}
	end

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
		Bcomp1_deriv3::SparseMatrixCSC{Float64,Int64}
		Bcomp2_deriv3::SparseMatrixCSC{Float64,Int64}
		Bcomp3_deriv3::SparseMatrixCSC{Float64,Int64}
		Bcomp1_deriv4::SparseMatrixCSC{Float64,Int64}
		Bcomp2_deriv4::SparseMatrixCSC{Float64,Int64}
		Bcomp3_deriv4::SparseMatrixCSC{Float64,Int64}
	end

	struct GalerkinMatrices1D
		M00::SparseMatrixCSC{Float64,Int64} # B_i(v)*B_j(v)
		L00::SparseMatrixCSC{Float64,Int64} # Cholesky factor M00 = L00*L00' (up to a permutation)
		M01::SparseMatrixCSC{Float64,Int64} # B_i(v)*B'_j(v)
		M0v1::SparseMatrixCSC{Float64,Int64} # B_i(v)*v*B'_j(v)
		M11::SparseMatrixCSC{Float64,Int64} # B'_i(v)*B'_j(v)
		M02::SparseMatrixCSC{Float64,Int64} # B_i(v)*B''_j(v)
		M22::SparseMatrixCSC{Float64,Int64} # B''_i(v)*B''_j(v)
	end

	mutable struct GalerkinMatrices3D
		# B_i(v)*B_j(v)
		Mcomp1_00::SparseMatrixCSC{Float64,Int64}
		Mcomp2_00::SparseMatrixCSC{Float64,Int64}
		Mcomp3_00::SparseMatrixCSC{Float64,Int64}
		# Cholesky factors Mcompi_00 = Lcompi_00*Lcompi_00' (up to a permutation)
		Lcomp1_00::SparseMatrixCSC{Float64,Int64}
		Lcomp2_00::SparseMatrixCSC{Float64,Int64}
		Lcomp3_00::SparseMatrixCSC{Float64,Int64}
		# B_i(v)*B'_j(v)
		Mcomp1_01::SparseMatrixCSC{Float64,Int64}
		Mcomp2_01::SparseMatrixCSC{Float64,Int64}
		Mcomp3_01::SparseMatrixCSC{Float64,Int64}
		# B_i(v)*v*B'_j(v)
		Mcomp1_0v1::SparseMatrixCSC{Float64,Int64}
		Mcomp2_0v1::SparseMatrixCSC{Float64,Int64}
		Mcomp3_0v1::SparseMatrixCSC{Float64,Int64}
		# B'_i(v)*B'_j(v)
		Mcomp1_11::SparseMatrixCSC{Float64,Int64}
		Mcomp2_11::SparseMatrixCSC{Float64,Int64}
		Mcomp3_11::SparseMatrixCSC{Float64,Int64}
		# B_i(v)*B''_j(v)
		Mcomp1_02::SparseMatrixCSC{Float64,Int64}
		Mcomp2_02::SparseMatrixCSC{Float64,Int64}
		Mcomp3_02::SparseMatrixCSC{Float64,Int64}
		# B''_i(v)*B''_j(v)
		Mcomp1_22::SparseMatrixCSC{Float64,Int64}
		Mcomp2_22::SparseMatrixCSC{Float64,Int64}
		Mcomp3_22::SparseMatrixCSC{Float64,Int64}
	end

	struct GalerkinTensors1D
		T000::AbstractBandedTensor # B_i(v)*B_j(v)*B_k(v)
		T100::AbstractBandedTensor # B'_i(v)*B_j(v)*B_k(v)
		T110::AbstractBandedTensor # B'_i(v)*B'_j(v)*B_k(v)
		T101::AbstractBandedTensor # B'_i(v)*B_j(v)*B'_k(v)
		T011::AbstractBandedTensor # B_i(v)*B'_j(v)*B'_k(v)
		T002::AbstractBandedTensor # B_i(v)*B_j(v)*B''_k(v)
		T112::AbstractBandedTensor # B'_i(v)*B'_j(v)*B''_k(v)
		T202::AbstractBandedTensor # B''_i(v)*B_j(v)*B''_k(v)
		T022::AbstractBandedTensor # B_i(v)*B''_j(v)*B''_k(v)
	end

	mutable struct GalerkinTensors3D
		# B_i(v)*B_j(v)*B_k(v)
		Tcomp1_000::AbstractBandedTensor
		Tcomp2_000::AbstractBandedTensor
		Tcomp3_000::AbstractBandedTensor
		# B'_i(v)*B_j(v)*B_k(v)
		Tcomp1_100::AbstractBandedTensor
		Tcomp2_100::AbstractBandedTensor
		Tcomp3_100::AbstractBandedTensor
		# B'_i(v)*B'_j(v)*B_k(v)
		Tcomp1_110::AbstractBandedTensor
		Tcomp2_110::AbstractBandedTensor
		Tcomp3_110::AbstractBandedTensor
		# B'_i(v)*B_j(v)*B'_k(v)
		Tcomp1_101::AbstractBandedTensor
		Tcomp2_101::AbstractBandedTensor
		Tcomp3_101::AbstractBandedTensor
		# B_i(v)*B'_j(v)*B'_k(v)
		Tcomp1_011::AbstractBandedTensor
		Tcomp2_011::AbstractBandedTensor
		Tcomp3_011::AbstractBandedTensor
		# B_i(v)*B_j(v)*B''_k(v)
		Tcomp1_002::AbstractBandedTensor
		Tcomp2_002::AbstractBandedTensor
		Tcomp3_002::AbstractBandedTensor
		# B'_i(v)*B'_j(v)*B''_k(v)
		Tcomp1_112::AbstractBandedTensor
		Tcomp2_112::AbstractBandedTensor
		Tcomp3_112::AbstractBandedTensor
		# B''_i(v)*B_j(v)*B''_k(v)
		Tcomp1_202::AbstractBandedTensor
		Tcomp2_202::AbstractBandedTensor
		Tcomp3_202::AbstractBandedTensor
		# B_i(v)*B''_j(v)*B''_k(v)
		Tcomp1_022::AbstractBandedTensor
		Tcomp2_022::AbstractBandedTensor
		Tcomp3_022::AbstractBandedTensor
	end

	struct DynamicalLowRankIntegrals1D
		b0::Matrix{Float64} # Mass of B-splines
		b1::SparseMatrixCSC{Float64,Int64} # Product of B-splines weighted by v
		b2::SparseMatrixCSC{Float64,Int64} # Product of B-splines and 1st deriv.
	end

	struct DynamicalLowRankIntegrals3D
		# Masses of B-splines
		b0comp1::Matrix{Float64}	
		b0comp2::Matrix{Float64}	
		b0comp3::Matrix{Float64}	
		# Products of B-splines weighted by v
		b1comp1::SparseMatrixCSC{Float64,Int64}
		b1comp2::SparseMatrixCSC{Float64,Int64}
		b1comp3::SparseMatrixCSC{Float64,Int64}
		# Products of B-splines and 1st deriv.
		b2comp1::SparseMatrixCSC{Float64,Int64}
		b2comp2::SparseMatrixCSC{Float64,Int64}
		b2comp3::SparseMatrixCSC{Float64,Int64}
	end

	mutable struct ConjugateGradientParameters
		phicoefs_init::Array{Float64,N} where N <: Any
		psicoefs_init::Array{Float64,N} where N <: Any
		const apply_operator_phi::Function
		const apply_operator_psi::Function
		const tolerance::Float64
		const max_iterations::Int64
	end

	BSplinesND = Union{BSplines1D,BSplines3D}
	EvaluationMatrices = Union{EvaluationMatrices1D,EvaluationMatrices3D}
	GalerkinMatrices = Union{GalerkinMatrices1D,GalerkinMatrices3D}
	GalerkinTensors = Union{GalerkinTensors1D,GalerkinTensors3D}
	DynamicalLowRankIntegrals = Union{DynamicalLowRankIntegrals1D,DynamicalLowRankIntegrals3D}

	function initialize_cg_parameters(Ns::NTuple{N,Int64},r::Int64,apply_operator_phi::Function,apply_operator_psi::Function,tolerance::Float64,max_iterations::Int64) where N <: Any

		phicoefs_init = zeros(Ns...,r)
		psicoefs_init = zeros(Ns...,r)
		cg_params = mySplines.ConjugateGradientParameters(phicoefs_init,psicoefs_init,apply_operator_phi,apply_operator_psi,tolerance,max_iterations)
	    return cg_params
	end

	function _compute_bsplines(x::Vector{Float64},order::Int64,boundconds)

		x_copy = copy(x)
		bsplines = BSplineBasis(BSplineOrder(order),x_copy)

		# Recombine B-splines to form a new basis that satisfies
		# the specified boundary conditions
		recbsplines = RecombinedBSplineBasis(bsplines,boundconds)
		Nrecbsplines = length(recbsplines)
		return (recbsplines,Nrecbsplines)
	end

	function compute_bsplines(x::Vector{Float64},order::Int64,boundconds)

		(bsplines,Nbsplines) = _compute_bsplines(x,order,boundconds)
		BSplines = BSplines1D(bsplines,order,Nbsplines)
		return BSplines
	end

	function compute_bsplines(x::Vector{Float64},y::Vector{Float64},z::Vector{Float64},orderx::Int64,ordery::Int64,orderz::Int64,bcondscomp1,bcondscomp2,bcondscomp3)

		(bsplinesx,Nbsplinesx) = _compute_bsplines(x,orderx,bcondscomp1)
		(bsplinesy,Nbsplinesy) = _compute_bsplines(y,ordery,bcondscomp2)
		(bsplinesz,Nbsplinesz) = _compute_bsplines(z,orderz,bcondscomp3)

		Nbsplines = Nbsplinesx*Nbsplinesy*Nbsplinesz
		BSplines = BSplines3D(bsplinesx,bsplinesy,bsplinesz,orderx,ordery,orderz,Nbsplinesx,Nbsplinesy,Nbsplinesz,Nbsplines)
		return BSplines
	end

	function _compute_evaluation_matrices(x_eval::Vector{Float64},bsplines::RecombinedBSplineBasis)

		B = collocation_matrix(bsplines,x_eval,SparseMatrixCSC{Float64})
		B_deriv1 = collocation_matrix(bsplines,x_eval,Derivative(1),SparseMatrixCSC{Float64})
		B_deriv2 = collocation_matrix(bsplines,x_eval,Derivative(2),SparseMatrixCSC{Float64})
		B_deriv3 = collocation_matrix(bsplines,x_eval,Derivative(3),SparseMatrixCSC{Float64})
		B_deriv4 = collocation_matrix(bsplines,x_eval,Derivative(4),SparseMatrixCSC{Float64})

		return (B,B_deriv1,B_deriv2,B_deriv3,B_deriv4)
	end

	function compute_evaluation_matrices(x::Vector{Float64},BSplines::BSplines1D)

		bsplines = BSplines.bsplines
		(B,B_deriv1,B_deriv2,B_deriv3,B_deriv4) = _compute_evaluation_matrices(x,bsplines)

		EvaluationMatrices = EvaluationMatrices1D(B,B_deriv1,B_deriv2,B_deriv3,B_deriv4)
		return EvaluationMatrices
	end

	function compute_evaluation_matrices(x::Vector{Float64},y::Vector{Float64},z::Vector{Float64},BSplines::BSplines3D)

		bsplinesx = BSplines.bsplines_comp1
		bsplinesy = BSplines.bsplines_comp2
		bsplinesz = BSplines.bsplines_comp3
		(Bx,Bx_deriv1,Bx_deriv2,Bx_deriv3,Bx_deriv4) = _compute_evaluation_matrices(x,bsplinesx)	
		(By,By_deriv1,By_deriv2,By_deriv3,By_deriv4) = _compute_evaluation_matrices(y,bsplinesy)	
		(Bz,Bz_deriv1,Bz_deriv2,Bz_deriv3,Bz_deriv4) = _compute_evaluation_matrices(z,bsplinesz)	

		EvaluationMatrices = EvaluationMatrices3D(Bx,By,Bz,Bx_deriv1,By_deriv1,Bz_deriv1,Bx_deriv2,By_deriv2,Bz_deriv2,
												  Bx_deriv3,By_deriv3,Bz_deriv3,Bx_deriv4,By_deriv4,Bz_deriv4)
		return EvaluationMatrices
	end

	function _compute_galerkin_matrices(bsplines::RecombinedBSplineBasis)

		M00 = SparseMatrixCSC( galerkin_matrix(bsplines, (Derivative(0),Derivative(0))) )
		L00 = compute_cholesky(M00)
		M01 = SparseMatrixCSC( galerkin_matrix(bsplines, (Derivative(0),Derivative(1))) )
		M0v1 = SparseMatrixCSC( galerkin_matrix(v->v, bsplines, (Derivative(0),Derivative(1))) )
		M11 = SparseMatrixCSC( galerkin_matrix(bsplines, (Derivative(1),Derivative(1))) )
		M02 = SparseMatrixCSC( galerkin_matrix(bsplines, (Derivative(0),Derivative(2))) )
		M22 = SparseMatrixCSC( galerkin_matrix(bsplines, (Derivative(2),Derivative(2))) )

		return (M00,L00,M01,M0v1,M11,M02,M22)
	end

	function compute_galerkin_matrices(BSplines::BSplines1D)

		bsplines = BSplines.bsplines
		(M00,L00,M01,M0v1,M11,M02,M22) = _compute_galerkin_matrices(bsplines)

		GalerkinMatrices = GalerkinMatrices1D(M00,L00,M01,M0v1,M11,M02,M22)
		return GalerkinMatrices
	end

	function compute_galerkin_matrices(BSplines::BSplines3D)

		bsplinesx = BSplines.bsplines_comp1
		bsplinesy = BSplines.bsplines_comp2
		bsplinesz = BSplines.bsplines_comp3

		(Mx00,Lx00,Mx01,Mx0v1,Mx11,Mx02,Mx22) = _compute_galerkin_matrices(bsplinesx)
		(My00,Ly00,My01,My0v1,My11,My02,My22) = _compute_galerkin_matrices(bsplinesy)
		(Mz00,Lz00,Mz01,Mz0v1,Mz11,Mz02,Mz22) = _compute_galerkin_matrices(bsplinesz)

		GalerkinMatrices = GalerkinMatrices3D(Mx00,My00,Mz00,Lx00,Ly00,Lz00,
											  Mx01,My01,Mz01,Mx0v1,My0v1,Mz0v1,
											  Mx11,My11,Mz11,Mx02,My02,Mz02,
											  Mx22,My22,Mz22)
		return GalerkinMatrices
	end

	function _compute_galerkin_tensors(bsplines::RecombinedBSplineBasis)

		T000 = galerkin_tensor(bsplines,(Derivative(0),Derivative(0),Derivative(0)))
		T100 = galerkin_tensor(bsplines,(Derivative(1),Derivative(0),Derivative(0)))
		T110 = galerkin_tensor(bsplines,(Derivative(1),Derivative(1),Derivative(0)))
		T101 = galerkin_tensor(bsplines,(Derivative(1),Derivative(0),Derivative(1)))
		T011 = galerkin_tensor(bsplines,(Derivative(0),Derivative(1),Derivative(1)))
		T002 = galerkin_tensor(bsplines,(Derivative(0),Derivative(0),Derivative(2)))
		T112 = galerkin_tensor(bsplines,(Derivative(1),Derivative(1),Derivative(2)))
		T202 = galerkin_tensor(bsplines,(Derivative(2),Derivative(0),Derivative(2)))
		T022 = galerkin_tensor(bsplines,(Derivative(0),Derivative(2),Derivative(2)))

		return (T000,T100,T110,T101,T011,T002,T112,T202,T022)
	end

	function compute_galerkin_tensors(BSplines::BSplines1D)

		bsplines = BSplines.bsplines

		(T000,T100,T110,T101,T011,T002,T112,T202,T022) = _compute_galerkin_tensors(bsplines) 

		GalerkinTensors = GalerkinTensors1D(T000,T100,T110,T101,T011,T002,T112,T202,T022)

		return GalerkinTensors
	end

	function compute_galerkin_tensors(bsplines::BSplines3D)

		bsplinesx = bsplines.bsplines_comp1
		bsplinesy = bsplines.bsplines_comp2
		bsplinesz = bsplines.bsplines_comp3
		(Tx000,Tx100,Tx110,Tx101,Tx011,Tx002,Tx112,Tx202,Tx022) = _compute_galerkin_tensors(bsplinesx) 
		(Ty000,Ty100,Ty110,Ty101,Ty011,Ty002,Ty112,Ty202,Ty022) = _compute_galerkin_tensors(bsplinesy) 
		(Tz000,Tz100,Tz110,Tz101,Tz011,Tz002,Tz112,Tz202,Tz022) = _compute_galerkin_tensors(bsplinesz) 

		GalerkinTensors = GalerkinTensors3D(Tx000,Ty000,Tz000,Tx100,Ty100,Tz100,
											Tx110,Ty110,Tz110,Tx101,Ty101,Tz101,
											Tx011,Ty011,Tz011,Tx002,Ty002,Tz002,
											Tx112,Ty112,Tz112,Tx202,Ty202,Tz202,
											Tx022,Ty022,Tz022)
		return GalerkinTensors
	end

	function _compute_dynlowrank_integrals(bsplines::RecombinedBSplineBasis,order::Int64;advection="off"::String)
	
		# Integrals are computed using gauss-legendre quadrature, the library BSplineKit
		# employs a number of quadrature points that assumes the integrand is a piece-wise
		# polynomial of degree up to [2*order-2], where [order] is the order of the B-spline basis,
		# which corresponds to piece-wise polynomials of order [order-1]. The default number of
		# quadrature nodes in BSplineKit is computed using cld(x,y), which rounds x/y up to the
		# nearest integer. For b1 with weight v, the degree of the integrand is [2*order-1]. However,
		# the rounding in cld(x,y) results in the same number of quadrature points for piece-wise polynomial
		# integrands of degree [2*order-2] and [2*order-1].
		# In conclusion: the default number of quadrature nodes in BSplineKit gives the exact value of all
		# following variables, including b1 with weight v.
		
		advection = lowercase(advection)
		
		b0 = galerkin_projection(v->1,bsplines)
		b0 = reshape(b0,(1,size(b0)...))
		if advection == "off"
			b1 = SparseMatrixCSC(galerkin_matrix(v->v,bsplines,(Derivative(0),Derivative(0))))
		elseif advection == "ones"
			b1 = SparseMatrixCSC(galerkin_matrix(v->1,bsplines,(Derivative(0),Derivative(0))))
		elseif advection == "zeros"
			b1 = SparseMatrixCSC(galerkin_matrix(v->0,bsplines,(Derivative(0),Derivative(0))))
		else
			error("[ERROR] Invalid flag: advection = $(advection). \nAccepted values are 'off', 'ones', or zeros'.")
		end
		b2 = SparseMatrixCSC(galerkin_matrix(bsplines,(Derivative(0),Derivative(1))))

		return (b0,b1,b2)
	end

	function compute_dynlowrank_integrals(BSplines::BSplines1D;advection="off"::String)

		bsplines = BSplines.bsplines
		order = BSplines.order
		(b0,b1,b2) = _compute_dynlowrank_integrals(bsplines,order;advection=advection)

		DynamicalLowRankIntegrals = DynamicalLowRankIntegrals1D(b0,b1,b2)
		return DynamicalLowRankIntegrals
	end

	function compute_dynlowrank_integrals(BSplines::BSplines3D;advection=("off","off","off")::NTuple{3,String})

		(advectionx,advectiony,advectionz) = advection
		bsplinesx = BSplines.bsplines_comp1
		bsplinesy = BSplines.bsplines_comp2
		bsplinesz = BSplines.bsplines_comp3
		orderx = BSplines.order_comp1
		ordery = BSplines.order_comp2
		orderz = BSplines.order_comp3
		(b0x,b1x,b2x) = _compute_dynlowrank_integrals(bsplinesx,orderx;advection=advectionx)
		(b0y,b1y,b2y) = _compute_dynlowrank_integrals(bsplinesy,ordery;advection=advectiony)
		(b0z,b1z,b2z) = _compute_dynlowrank_integrals(bsplinesz,orderz;advection=advectionz)

		DynamicalLowRankIntegrals = DynamicalLowRankIntegrals3D(b0x,b0y,b0z,b1x,b1y,b1z,b2x,b2y,b2z)
		return DynamicalLowRankIntegrals
	end

	function compute_cholesky(M::SparseMatrixCSC)
		# Computes the Cholesky factor of a sparse
		# matrix (up to a permutation of the columns)

	    (N1,N2) = size(M)
	    @assert N1 == N2

	    cholfac = cholesky(M)
	    L = sparse(cholfac.L) # Cholesky factor
	    P = sparse(1:N1,cholfac.p,ones(N1)) # Permutation matrix

	    Lp = P'*L
	    return Lp
	end

	function qr(Y::Matrix{Float64},GalerkinMatrices::GalerkinMatrices1D)
		# Computes the QR decomposition with respect to
		# the norm induced by the mass matrix M  

		L = GalerkinMatrices.L00 # Cholesky factor M = LL' (up to a permutation)
		qrfac = LinearAlgebra.qr(L'*Y)

		(Ynew,R) = (Matrix(qrfac.Q),qrfac.R)
		Ynew = L'\Ynew
		return (Ynew,R)
	end

	function qr(Y::Array{Float64,4},GalerkinMatrices::GalerkinMatrices3D)
		# Computes the QR decomposition with respect to
		# the norm induced by the mass matrices M1, M2, and M3  

		# Cholesky factors Mi = Li*Li' (up to a permutation)
		# in direction i = {1,2,3}
		L1 = GalerkinMatrices.Lcomp1_00
		L2 = GalerkinMatrices.Lcomp2_00
		L3 = GalerkinMatrices.Lcomp3_00

		(N1,N2,N3,r) = size(Y) 
		dimens = [N1,N2,N3,r]
		rowinds = [4]; colinds = [1,2,3]
		LTY = tenmat(spttm(Y,L1',L2',L3'),row=rowinds,col=colinds)'
		qrfac = LinearAlgebra.qr(LTY)

		(Ynew,R) = (Matrix(qrfac.Q),qrfac.R)
		Ynew = sptdm(matten(Ynew',rowinds,colinds,dimens),L1',L2',L3')
		return (Ynew,R)
	end

	function spttm(X::AbstractArray{Float64,3},A1::AbstractMatrix,A2::AbstractMatrix)
	    # Computes the sequence of n-mode products  Y = X \times1 A1 \times2 A2 where X is of
		# size (M1,M2), Y is of size (N1,N2), and  A1, and A2 are sparse matrices of size
		# (N1,M1), and (N2,M2), respectively
		r = size(X)[end]
		(N1,_) = size(A1)
		(N2,M2) = size(A2)
	
	    Y = deepcopy(X)
	    rowind = [1]; colinds = [2,3]; dimens = [N1,M2,r]
	    Y = matten( A1*tenmat(Y,row=rowind,col=colinds), rowind,colinds,dimens)
	    rowind = [2]; colinds = [1,3]; dimens = [N1,N2,r]
	    Y = matten( A2*tenmat(Y,row=rowind,col=colinds), rowind,colinds,dimens)
	
	    return Y
	end

	function spttm(X::AbstractArray{Float64,3},A1::AbstractMatrix,A2::AbstractMatrix,A3::AbstractMatrix)
	    # Computes the sequence of n-mode products Y = X \times1 A1 \times2 A2 \times3 A3
	    # where X is of size (M1,M2,M3), Y is of size (N1,N2,N3), and A1,A2,A3 are sparse
	    # matrices of size (N1,M1), (N2,M2), and (N3,M3), respectively
		(N1,_) = size(A1)
		(N2,M2) = size(A2)
		(N3,M3) = size(A3)
	
	    Y = deepcopy(X)
	    rowind = [1]; colinds = [2,3]; dimens = [N1,M2,M3]
	    Y = matten( A1*tenmat(Y,row=rowind,col=colinds), rowind,colinds,dimens)
	    rowind = [2]; colinds = [1,3]; dimens = [N1,N2,M3]
	    Y = matten( A2*tenmat(Y,row=rowind,col=colinds), rowind,colinds,dimens)
	    rowind = [3]; colinds = [1,2]; dimens = [N1,N2,N3]
	    Y = matten( A3*tenmat(Y,row=rowind,col=colinds), rowind,colinds,dimens)
	
	    return Y
	end

	function spttm(X::AbstractArray{Float64,4},A1::AbstractMatrix,A2::AbstractMatrix,A3::AbstractMatrix)
	    # Computes the sequence of n-mode products Y = X \times1 A1 \times2 A2 \times3 A3
	    # where X is of size (M1,M2,M3,r), Y is of size (N1,N2,N3,r), and A1,A2,A3 are sparse
	    # matrices of size (N1,M1), (N2,M2), and (N3,M3), respectively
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

	function sptdm(b::AbstractArray{Float64,3},A1::AbstractMatrix,A2::AbstractMatrix)
	    # Solves the tensor linear system of equations X \times1 A1 \times2 A2 = b, 
		# where X,b are of size (N1,N2,r) and A1,A2 are sparse matrices of size (N1,N1)
		# and (N2,N2), respectively
	    (N1,N2,r) = size(b)
	    dimens = [N1,N2,r]
	
	    X = deepcopy(b)
	    rowind = [1]; colinds = [2,3]
	    X = matten( A1\tenmat(X,row=rowind,col=colinds), rowind,colinds,dimens)
	    rowind = [2]; colinds = [1,3]
	    X = matten( A2\tenmat(X,row=rowind,col=colinds), rowind,colinds,dimens)
	
	    return X
	end

	function sptdm(b::AbstractArray{Float64,4},A1::AbstractMatrix,A2::AbstractMatrix,A3::AbstractMatrix)
	    # Solves the tensor linear system of equations X \times1 A1 \times2 A2 \times3 A3 = b
	    # where X,b are of size (N1,N2,N3,r) and A1,A2,A3 are sparse matrices of size
		# (N1,N1), (N2,N2), and (N3,N3), respectively
	    (N1,N2,N3,r) = size(b)
	    dimens = [N1,N2,N3,r]
	
	    X = deepcopy(b)
	    rowind = [1]; colinds = [2,3,4]
	    X = matten( A1\tenmat(X,row=rowind,col=colinds), rowind,colinds,dimens)
	    rowind = [2]; colinds = [1,3,4]
	    X = matten( A2\tenmat(X,row=rowind,col=colinds), rowind,colinds,dimens)
	    rowind = [3]; colinds = [1,2,4]
	    X = matten( A3\tenmat(X,row=rowind,col=colinds), rowind,colinds,dimens)
	
	    return X
	end

	function _integrate_bsplines_gaussquad!(output::Matrix{Float64},integrand::Matrix{Float64},bsplines::NTuple{2,RecombinedBSplineBasis},quadpoints::NTuple{2,Vector{Float64}},weights::NTuple{2,Vector{Float64}},ms::NTuple{2,Int64},ioffs::NTuple{2,Int64})

		(bsplinesx,bsplinesy) = bsplines
		(x_quad,y_quad) = quadpoints
		(x_weights,y_weights) = weights
		(m1,m2) = ms
		(i1off,i2off) = ioffs

		nx_quad = length(x_quad)
		ny_quad = length(y_quad)
		@inbounds for q2 = 1:ny_quad
			y = y_quad[q2]
			wy = y_weights[q2]
			i2last = m2 - i2off
			(_,bi2s) = evaluate_all(bsplinesy, y; ileft = i2last)
			for q1 = 1:nx_quad
				x = x_quad[q1]
				wx = x_weights[q1]
				i1last = m1 - i1off
				(_,bi1s) = evaluate_all(bsplinesx, x; ileft = i1last)
				factor = wx*wy*integrand[q1,q2]
				for (deltai2, bi2) ∈ pairs(bi2s)
					i2 = i2last + 1 - deltai2
					if i2 ∉ axes(output,2)  # this can be true for recombined bases
						continue
					end
					factory = factor*bi2
					for (deltai1, bi1) ∈ pairs(bi1s)
						i1 = i1last + 1 - deltai1
						if i1 ∉ axes(output,1)  # this can be true for recombined bases
							continue
						end
						output[i1,i2] += factory*bi1
					end
				end
			end
		end

		return output
	end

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

	function _integrate_bsplines_gaussquad!(output::Array{Float64,5},integrand::Array{Float64,5},bsplines::NTuple{5,RecombinedBSplineBasis},quadpoints::NTuple{5,Vector{Float64}},weights::NTuple{5,Vector{Float64}},ms::NTuple{5,Int64},ioffs::NTuple{5,Int64})

		(bsplinesx1,bsplinesy1,bsplinesx2,bsplinesy2,bsplinesz2) = bsplines
		(x1_quad,y1_quad,x2_quad,y2_quad,z2_quad) = quadpoints
		(x1_weights,y1_weights,x2_weights,y2_weights,z2_weights) = weights
		(m1,m2,m3,m4,m5) = ms
		(i1off,i2off,i3off,i4off,i5off) = ioffs

		nx1_quad = length(x1_quad)
		ny1_quad = length(y1_quad)
		nx2_quad = length(x2_quad)
		ny2_quad = length(y2_quad)
		nz2_quad = length(z2_quad)
		@inbounds for q5 = 1:nz2_quad
			z2 = z2_quad[q5]
			wz2 = z2_weights[q5]
			i5last = m5 - i5off
			(_,bi5s) = evaluate_all(bsplinesz2, z2; ileft = i5last)
			for q4 = 1:ny2_quad
				y2 = y2_quad[q4]
				wy2 = y2_weights[q4]
				i4last = m4 - i4off
				(_,bi4s) = evaluate_all(bsplinesy2, y2; ileft = i4last)
				for q3 = 1:nx2_quad
					x2 = x2_quad[q3]
					wx2 = x2_weights[q3]
					i3last = m3 - i3off
					(_,bi3s) = evaluate_all(bsplinesx2, x2; ileft = i3last)
					for q2 = 1:ny1_quad
						y1 = y1_quad[q2]
						wy1 = y1_weights[q2]
						i2last = m2 - i2off
						(_,bi2s) = evaluate_all(bsplinesy1, y1; ileft = i2last)
						for q1 = 1:nx1_quad
							x1 = x1_quad[q1]
							wx1 = x1_weights[q1]
							i1last = m1 - i1off
							(_,bi1s) = evaluate_all(bsplinesx1, x1; ileft = i1last)
							factor = wx1*wy1*wx2*wy2*wz2*integrand[q1,q2,q3,q4,q5]
							for (deltai5, bi5) ∈ pairs(bi5s)
								i5 = i5last + 1 - deltai5
								if i5 ∉ axes(output,5)  # this can be true for recombined bases
									continue
								end
								factorz2 = factor*bi5
								for (deltai4, bi4) ∈ pairs(bi4s)
									i4 = i4last + 1 - deltai4
									if i4 ∉ axes(output,4)  # this can be true for recombined bases
										continue
									end
									factory2z2 = factorz2*bi4
									for (deltai3, bi3) ∈ pairs(bi3s)
										i3 = i3last + 1 - deltai3
										if i3 ∉ axes(output,3)  # this can be true for recombined bases
											continue
										end
										factorx2y2z2 = factory2z2*bi3
										for (deltai2, bi2) ∈ pairs(bi2s)
											i2 = i2last + 1 - deltai2
											if i2 ∉ axes(output,2)  # this can be true for recombined bases
												continue
											end
											factory1x2y2z2 = factorx2y2z2*bi2
											for (deltai1, bi1) ∈ pairs(bi1s)
												i1 = i1last + 1 - deltai1
												if i1 ∉ axes(output,1)  # this can be true for recombined bases
													continue
												end
												output[i1,i2,i3,i4,i5] += factory1x2y2z2*bi1
											end
										end
									end
								end
							end
						end
					end
				end
			end
		end

		return output
	end

	function integrate_bsplines_gaussquad(integfunc::Function,bsplines::NTuple{2,RecombinedBSplineBasis},quadpoints::NTuple{2,Vector{Float64}},quadweights::NTuple{2,Vector{Float64}})
		# Based on the 'galerkin_projection!()' function in the BSplineKit package

		bsplinesx = bsplines[1]
		bsplinesy = bsplines[2]

		# Knots 't' defining the 'n' B-splines
		tx = bsplinesx.B.t
		ty = bsplinesy.B.t
		Nx = bsplinesx.B.N
		Ny = bsplinesy.B.N

	    (x_quad,y_quad) = quadpoints
	    (x_weights,y_weights) = quadweights
		nx_quad = length(x_quad)
		ny_quad = length(y_quad)

		# Indices corresponding to final knots in x, y, and z
    	m1last = last(eachindex(tx))
    	m2last = last(eachindex(ty))
		# Constraints on B-splines to satisfy boundary conditions;
		# returns a zero-tuple when no boundary conditions are imposed
		constraintsx = BSplineKit.Recombinations.num_constraints(bsplinesx)	
		constraintsy = BSplineKit.Recombinations.num_constraints(bsplinesy)
    	i1off = first(constraintsx)
    	i2off = first(constraintsy)
		ioffs = (i1off,i2off)

		# For each constraint on each boundary, remove one B-spline
		Nx = Nx - sum(constraintsx)
		Ny = Ny - sum(constraintsy)

    	# We loop over all knot segments Ω[n] = (ts[n], ts[n + 1]).
    	# For all B-splines with support in this segment, we integrate the product
    	# B[i] * f over this segment, adding the result to the output.
		integrand = zeros(nx_quad,ny_quad)
	    output = zeros((Nx,Ny))
		@inbounds for m2 in eachindex(ty)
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

				ms = (m1,m2)
				quadpoints_unnorm = (xs,ys)
				quadweights_unnorm = (wxs,wys)
				integrand .= integfunc(xs,ys)
				_integrate_bsplines_gaussquad!(output,integrand,bsplines,quadpoints_unnorm,quadweights_unnorm,ms,ioffs)
			end
		end

    	return output
	end

	function integrate_bsplines_gaussquad2(integfunc::Function,bsplines::NTuple{2,RecombinedBSplineBasis},quadpoints::NTuple{2,Vector{Float64}},quadweights::NTuple{2,Vector{Float64}})
		# Based on the 'galerkin_projection!()' function in the BSplineKit package

		bsplinesx = bsplines[1]
		bsplinesy = bsplines[2]
		(orderx,ordery) = (order(bsplinesx),order(bsplinesy))

		# Knots 't' defining the 'n' B-splines
		tx = bsplinesx.B.t
		ty = bsplinesy.B.t
		Nx = bsplinesx.B.N
		Ny = bsplinesy.B.N

	    (x_quad,y_quad) = quadpoints
	    (x_weights,y_weights) = quadweights
		nx_quad = length(x_quad)
		ny_quad = length(y_quad)

		# Indices corresponding to final knots in x, y, and z
    	m1last = last(eachindex(tx))
    	m2last = last(eachindex(ty))
		# Constraints on B-splines to satisfy boundary conditions;
		# returns a zero-tuple when no boundary conditions are imposed
		constraintsx = BSplineKit.Recombinations.num_constraints(bsplinesx)	
		constraintsy = BSplineKit.Recombinations.num_constraints(bsplinesy)
    	i1off = first(constraintsx)
    	i2off = first(constraintsy)

		# For each constraint on each boundary, remove one B-spline
		Nx = Nx - sum(constraintsx)
		Ny = Ny - sum(constraintsy)

    	# We loop over all knot segments Ω[n] = (ts[n], ts[n + 1]).
    	# For all B-splines with support in this segment, we integrate the product
    	# B[i] * f over this segment, adding the result to the output.
		Bx_weighted = zeros((orderx,orderx))
		By_weighted = zeros((ordery,ordery))
		integrand = zeros(nx_quad,ny_quad)
	    output = zeros((Nx,Ny))
		@inbounds for m2 in eachindex(ty)
			m2 == m2last && break
			(ty_m2, ty_m2p1) = (ty[m2], ty[m2+1])
			ty_m2p1 == ty_m2 && continue  # interval of length = 0
			i2last = m2 - i2off
			i2inds = (i2last-ordery+1):i2last

			ys = 0.5*( (ty_m2p1-ty_m2)*y_quad .+ (ty_m2p1+ty_m2) )
			wys = 0.5*(ty_m2p1-ty_m2)*y_weights
			#By = collocation_matrix(bsplinesy, ys, SparseMatrixCSC{Float64})
			#By_weighted .= wys.*By[:,i2inds]
			for q in eachindex(ys)
				By_weighted[q,:] .= wys[q].*evaluate_all.(bsplinesy,ys[q];ileft=i2last)[2][end:-1:1]
			end

			for m1 in eachindex(tx)
				m1 == m1last && break
				(tx_m1, tx_m1p1) = (tx[m1], tx[m1+1])
				tx_m1p1 == tx_m1 && continue  # interval of length = 0
        		i1last = m1 - i1off
        		i1inds = (i1last-orderx+1):i1last

				xs = 0.5*( (tx_m1p1-tx_m1)*x_quad .+ (tx_m1p1+tx_m1) )
				wxs = 0.5*(tx_m1p1-tx_m1)*x_weights
        		#Bx = collocation_matrix(bsplinesx, xs, SparseMatrixCSC{Float64})
        		#Bx_weighted .= wxs.*Bx[:,i1inds]
            	for q in eachindex(xs)
            	    Bx_weighted[q,:] .= wxs[q].*evaluate_all.(bsplinesx,xs[q];ileft=i1last)[2][end:-1:1]
            	end

				integrand .= integfunc(xs,ys)
        		output[i1inds,i2inds] += Bx_weighted'*integrand*By_weighted
			end
		end

    	return output
	end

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

	function integrate_bsplines_gaussquad2(integfunc::Function,bsplines::NTuple{3,RecombinedBSplineBasis},quadpoints::NTuple{3,Vector{Float64}},quadweights::NTuple{3,Vector{Float64}},derivs::NTuple{3,BSplineKit.Derivative})
		# Based on the 'galerkin_projection!()' function in the BSplineKit package

		bsplinesx = bsplines[1]; bsplinesy = bsplines[2]; bsplinesz = bsplines[3]
		orderx = order(bsplinesx); ordery = order(bsplinesy); orderz = order(bsplinesz)
		derivsx = derivs[1]; derivsy = derivs[2]; derivsz = derivs[3]

		# Knots 't' defining the 'n' B-splines
		tx = bsplinesx.B.t; ty = bsplinesy.B.t; tz = bsplinesz.B.t
		Nx = bsplinesx.B.N; Ny = bsplinesy.B.N; Nz = bsplinesz.B.N

	    (x_quad,y_quad,z_quad) = quadpoints
	    (x_weights,y_weights,z_weights) = quadweights
		nx_quad = length(x_quad); ny_quad = length(y_quad); nz_quad = length(z_quad)

		# Indices corresponding to final knots in x1, y1, x, y, and z
    	m1last = last(eachindex(tx)); m2last = last(eachindex(ty)); m3last = last(eachindex(tz))
		# Constraints on B-splines to satisfy boundary conditions;
		# returns a zero-tuple when no boundary conditions are imposed
    	constraintsx = BSplineKit.Recombinations.num_constraints(bsplinesx)
    	constraintsy = BSplineKit.Recombinations.num_constraints(bsplinesy)
    	constraintsz = BSplineKit.Recombinations.num_constraints(bsplinesz)
    	i1off = first(constraintsx); i2off = first(constraintsy); i3off = first(constraintsz)

		# For each constraint on each boundary, remove one B-spline
		Nx = Nx - sum(constraintsx); Ny = Ny - sum(constraintsy); Nz = Nz - sum(constraintsz)

    	# We loop over all knot segments Ω[n] = (ts[n], ts[n + 1]).
    	# For all B-splines with support in this segment, we integrate the product
    	# B[i] * f over this segment, adding the result to the output.
		Bx_weighted = zeros((orderx,orderx)); By_weighted = zeros((ordery,ordery)); Bz_weighted = zeros((orderz,orderz))
		integrand = zeros(nx_quad,ny_quad,nz_quad)
	    temp = zeros((orderx,ordery,orderz))
	    output = zeros((Nx,Ny,Nz))
    	@inbounds for m3 in eachindex(tz)
			m3 == m3last && break
			(tz_m3, tz_m3p1) = (tz[m3], tz[m3+1])
			tz_m3p1 == tz_m3 && continue  # interval of length = 0
			i3last = m3 - i3off
			i3inds = (i3last-orderz+1):i3last

			zs = 0.5*( (tz_m3p1-tz_m3)*z_quad .+ (tz_m3p1+tz_m3) )
			wzs = 0.5*(tz_m3p1-tz_m3)*z_weights
			for q in eachindex(zs)
				Bz_weighted[q,:] .= wzs[q].*evaluate_all.(bsplinesz,zs[q],derivsz;ileft=i3last)[2][end:-1:1]
			end

    		for m2 in eachindex(ty)
				m2 == m2last && break
				(ty_m2, ty_m2p1) = (ty[m2], ty[m2+1])
				ty_m2p1 == ty_m2 && continue  # interval of length = 0
				i2last = m2 - i2off
				i2inds = (i2last-ordery+1):i2last

				ys = 0.5*( (ty_m2p1-ty_m2)*y_quad .+ (ty_m2p1+ty_m2) )
				wys = 0.5*(ty_m2p1-ty_m2)*y_weights
				for q in eachindex(ys)
					By_weighted[q,:] .= wys[q].*evaluate_all.(bsplinesy,ys[q],derivsy;ileft=i2last)[2][end:-1:1]
				end

    			for m1 in eachindex(tx)
					m1 == m1last && break
					(tx_m1, tx_m1p1) = (tx[m1], tx[m1+1])
					tx_m1p1 == tx_m1 && continue  # interval of length = 0
					i1last = m1 - i1off
					i1inds = (i1last-orderx+1):i1last

					xs = 0.5*( (tx_m1p1-tx_m1)*x_quad .+ (tx_m1p1+tx_m1) )
					wxs = 0.5*(tx_m1p1-tx_m1)*x_weights
					for q in eachindex(xs)
						Bx_weighted[q,:] .= wxs[q].*evaluate_all.(bsplinesx,xs[q],derivsx;ileft=i1last)[2][end:-1:1]
					end

					integrand .= integfunc(xs,ys,zs)
					TensorOperations.@tensor temp[k1,k2,k3] = integrand[l1,l2,l3] * Bx_weighted[l1,k1] * By_weighted[l2,k2] * Bz_weighted[l3,k3]
					output[i1inds,i2inds,i3inds] += temp
				end
			end
    	end

    	return output
	end

	function integrate_bsplines_gaussquad(integfunc::Function,bsplines::NTuple{5,RecombinedBSplineBasis},quadpoints::NTuple{5,Vector{Float64}},quadweights::NTuple{5,Vector{Float64}})
		# Based on the 'galerkin_projection!()' function in the BSplineKit package

		bsplinesx1 = bsplines[1]; bsplinesy1 = bsplines[2];
		bsplinesx2 = bsplines[3]; bsplinesy2 = bsplines[4]; bsplinesz2 = bsplines[5]

		# Knots 't' defining the 'n' B-splines
		tx1 = bsplinesx1.B.t; ty1 = bsplinesy1.B.t
		tx2 = bsplinesx2.B.t; ty2 = bsplinesy2.B.t; tz2 = bsplinesz2.B.t
		Nx1 = bsplinesx1.B.N; Ny1 = bsplinesy1.B.N
		Nx2 = bsplinesx2.B.N; Ny2 = bsplinesy2.B.N; Nz2 = bsplinesz2.B.N

	    (x1_quad,y1_quad,x2_quad,y2_quad,z2_quad) = quadpoints
	    (x1_weights,y1_weights,x2_weights,y2_weights,z2_weights) = quadweights
		nx1_quad = length(x1_quad); ny1_quad = length(y1_quad)
		nx2_quad = length(x2_quad); ny2_quad = length(y2_quad); nz2_quad = length(z2_quad)

		# Indices corresponding to final knots in x1, y1, x2, y2, and z2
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
		ioffs = (i1off,i2off,i3off,i4off,i5off)

		# For each constraint on each boundary, remove one B-spline
		Nx1 = Nx1 - sum(constraintsx1); Ny1 = Ny1 - sum(constraintsy1)
		Nx2 = Nx2 - sum(constraintsx2); Ny2 = Ny2 - sum(constraintsy2); Nz2 = Nz2 - sum(constraintsz2)

    	# We loop over all knot segments Ω[n] = (ts[n], ts[n + 1]).
    	# For all B-splines with support in this segment, we integrate the product
    	# B[i] * f over this segment, adding the result to the output.
		integrand = zeros(nx1_quad,ny1_quad,nx2_quad,ny2_quad,nz2_quad)
	    output = zeros((Nx1,Ny1,Nx2,Ny2,Nz2))
    	@inbounds for m5 in eachindex(tz2)
			m5 == m5last && break
			(tz2_m5, tz2_m5p1) = (tz2[m5], tz2[m5+1])
			tz2_m5p1 == tz2_m5 && continue  # interval of length = 0
			z2s = 0.5*( (tz2_m5p1-tz2_m5)*z2_quad .+ (tz2_m5p1+tz2_m5) )
			wz2s = 0.5*(tz2_m5p1-tz2_m5)*z2_weights
    		for m4 in eachindex(ty2)
				m4 == m4last && break
				(ty2_m4, ty2_m4p1) = (ty2[m4], ty2[m4+1])
				ty2_m4p1 == ty2_m4 && continue  # interval of length = 0
				y2s = 0.5*( (ty2_m4p1-ty2_m4)*y2_quad .+ (ty2_m4p1+ty2_m4) )
				wy2s = 0.5*(ty2_m4p1-ty2_m4)*y2_weights
    			for m3 in eachindex(tx1)
					m3 == m3last && break
					(tx2_m3, tx2_m3p1) = (tx2[m3], tx2[m3+1])
					tx2_m3p1 == tx2_m3 && continue  # interval of length = 0
					x2s = 0.5*( (tx2_m3p1-tx2_m3)*x2_quad .+ (tx2_m3p1+tx2_m3) )
					wx2s = 0.5*(tx2_m3p1-tx2_m3)*x2_weights
    				for m2 in eachindex(ty1)
						m2 == m2last && break
						(ty1_m2, ty1_m2p1) = (ty1[m2], ty1[m2+1])
						ty1_m2p1 == ty1_m2 && continue  # interval of length = 0
						y1s = 0.5*( (ty1_m2p1-ty1_m2)*y1_quad .+ (ty1_m2p1+ty1_m2) )
						wy1s = 0.5*(ty1_m2p1-ty1_m2)*y1_weights

    					for m1 in eachindex(tx1)
							m1 == m1last && break
							(tx1_m1, tx1_m1p1) = (tx1[m1], tx1[m1+1])
							tx1_m1p1 == tx1_m1 && continue  # interval of length = 0
							x1s = 0.5*( (tx1_m1p1-tx1_m1)*x1_quad .+ (tx1_m1p1+tx1_m1) )
							wx1s = 0.5*(tx1_m1p1-tx1_m1)*x1_weights

							ms = (m1,m2,m3,m4,m5)
							quadpoints_unnorm = (x1s,y1s,x2s,y2s,z2s)
							quadweights_unnorm = (wx1s,wy1s,wx2s,wy2s,wz2s)
							integrand .= integfunc(x1s,y1s,x2s,y2s,z2s)
							_integrate_bsplines_gaussquad!(output,integrand,bsplines,quadpoints_unnorm,quadweights_unnorm,ms,ioffs)
						end
					end
				end
			end
    	end

    	return output
	end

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
							TensorOperations.@tensor temp[k1,k2,k3,k4,k5] = integrand[l1,l2,l3,l4,l5] * Bx1_weighted[l1,k1] * By1_weighted[l2,k2] * Bx2_weighted[l3,k3] * By2_weighted[l4,k4] * Bz2_weighted[l5,k5]
							output[i1inds,i2inds,i3inds,i4inds,i5inds] += temp
						end
					end
				end
			end
    	end

    	return output
	end

	function integrate_bsplines_gaussquad2(integfunc::Function,bsplines::NTuple{5,RecombinedBSplineBasis},quadpoints::NTuple{5,Vector{Float64}},quadweights::NTuple{5,Vector{Float64}})

		derivsx1 = Derivative(0); derivsy1 = Derivative(0);
		derivsx2 = Derivative(0); derivsy2 = Derivative(0); derivsz2 = Derivative(0)
		derivs = (derivsx1,derivsy1,derivsx2,derivsy2,derivsz2)

		output = integrate_bsplines_gaussquad2(integfunc,bsplines,quadpoints,quadweights,derivs)
    	return output
	end

	function apply_poisson1_spttm_bconds(X::Array{Float64,3},GalerkinMatrices::GalerkinMatrices3D)
	    Mx = GalerkinMatrices.Mcomp1_00
	    My = GalerkinMatrices.Mcomp2_00
	    Mz = GalerkinMatrices.Mcomp3_00
	    S1x = GalerkinMatrices.Mcomp1_11
	    S1y = GalerkinMatrices.Mcomp2_11
	    S1z = GalerkinMatrices.Mcomp3_11

		Y = apply_poisson1_spttm(X,Mx,My,Mz,S1x,S1y,S1z)
	    return Y
	end

	function apply_poisson1_spttm_nobconds(X::Array{Float64,3},GalerkinMatrices::GalerkinMatrices3D)
		Nx = size(GalerkinMatrices.Mcomp1_00)[1]
		Ny = size(GalerkinMatrices.Mcomp2_00)[1]
		Nz = size(GalerkinMatrices.Mcomp3_00)[1]
	    Mx = view(GalerkinMatrices.Mcomp1_00, 2:Nx-1, 2:Nx-1)
	    My = view(GalerkinMatrices.Mcomp2_00, 2:Ny-1, 2:Ny-1)
	    Mz = view(GalerkinMatrices.Mcomp3_00, 2:Nz-1, 2:Nz-1)
	    S1x = view(GalerkinMatrices.Mcomp1_11, 2:Nx-1, 2:Nx-1)
	    S1y = view(GalerkinMatrices.Mcomp2_11, 2:Ny-1, 2:Ny-1)
	    S1z = view(GalerkinMatrices.Mcomp3_11, 2:Nz-1, 2:Nz-1)

	    Y = apply_poisson1_spttm(X,Mx,My,Mz,S1x,S1y,S1z)
	    return Y
	end

	function apply_poisson1_spttm(X::Array{Float64,3},Mx::AbstractArray{Float64},My::AbstractArray{Float64},Mz::AbstractArray{Float64},
								  S1x::AbstractArray{Float64},S1y::AbstractArray{Float64},S1z::AbstractArray{Float64},)

	    Y = mySplines.spttm(X,S1x,My,Mz) .+ mySplines.spttm(X,Mx,S1y,Mz) .+ mySplines.spttm(X,Mx,My,S1z)
	    return Y
	end

	function apply_poisson1_tenop_bconds(X::Array{Float64,3},GalerkinMatrices::GalerkinMatrices3D)
	    Mx = GalerkinMatrices.Mcomp1_00
	    My = GalerkinMatrices.Mcomp2_00
	    Mz = GalerkinMatrices.Mcomp3_00
	    S1x = GalerkinMatrices.Mcomp1_11
	    S1y = GalerkinMatrices.Mcomp2_11
	    S1z = GalerkinMatrices.Mcomp3_11

		Y = apply_poisson1_tenop(X,Mx,My,Mz,S1x,S1y,S1z)
	    return Y
	end

	function apply_poisson1_tenop_nobconds(X::Array{Float64,3},GalerkinMatrices::GalerkinMatrices3D)
		Nx = size(GalerkinMatrices.Mcomp1_00)[1]
		Ny = size(GalerkinMatrices.Mcomp2_00)[1]
		Nz = size(GalerkinMatrices.Mcomp3_00)[1]
	    Mx = view(GalerkinMatrices.Mcomp1_00, 2:Nx-1, 2:Nx-1)
	    My = view(GalerkinMatrices.Mcomp2_00, 2:Ny-1, 2:Ny-1)
	    Mz = view(GalerkinMatrices.Mcomp3_00, 2:Nz-1, 2:Nz-1)
	    S1x = view(GalerkinMatrices.Mcomp1_11, 2:Nx-1, 2:Nx-1)
	    S1y = view(GalerkinMatrices.Mcomp2_11, 2:Ny-1, 2:Ny-1)
	    S1z = view(GalerkinMatrices.Mcomp3_11, 2:Nz-1, 2:Nz-1)

		Y = apply_poisson1_tenop(X,Mx,My,Mz,S1x,S1y,S1z)
	    return Y
	end

	function apply_poisson1_tenop(X::Array{Float64,3},Mx::AbstractMatrix{Float64},My::AbstractMatrix{Float64},Mz::AbstractMatrix{Float64},
								  S1x::AbstractMatrix{Float64},S1y::AbstractMatrix{Float64},S1z::AbstractMatrix{Float64})
		TensorOperations.@tensor begin	
			Y[n1,n2,n3] := (X[m1,m2,m3] * S1x[n1,m1] * My[n2,m2] * Mz[n3,m3]) +
			               (X[m1,m2,m3] * Mx[n1,m1] * S1y[n2,m2] * Mz[n3,m3]) +
			               (X[m1,m2,m3] * Mx[n1,m1] * My[n2,m2] * S1z[n3,m3])
		end
	    return Y
	end

	function apply_poisson1_tenopopt_bconds(X::Array{Float64,3},GalerkinMatrices::GalerkinMatrices3D)
	    Mx = GalerkinMatrices.Mcomp1_00
	    My = GalerkinMatrices.Mcomp2_00
	    Mz = GalerkinMatrices.Mcomp3_00
	    S1x = GalerkinMatrices.Mcomp1_11
	    S1y = GalerkinMatrices.Mcomp2_11
	    S1z = GalerkinMatrices.Mcomp3_11

		Y = apply_poisson1_tenopopt(X,Mx,My,Mz,S1x,S1y,S1z)
	    return Y
	end

	function apply_poisson1_tenopopt_nobconds(X::Array{Float64,3},GalerkinMatrices::GalerkinMatrices3D)
		Nx = size(GalerkinMatrices.Mcomp1_00)[1]
		Ny = size(GalerkinMatrices.Mcomp2_00)[1]
		Nz = size(GalerkinMatrices.Mcomp3_00)[1]
	    Mx = view(GalerkinMatrices.Mcomp1_00, 2:Nx-1, 2:Nx-1)
	    My = view(GalerkinMatrices.Mcomp2_00, 2:Ny-1, 2:Ny-1)
	    Mz = view(GalerkinMatrices.Mcomp3_00, 2:Nz-1, 2:Nz-1)
	    S1x = view(GalerkinMatrices.Mcomp1_11, 2:Nx-1, 2:Nx-1)
	    S1y = view(GalerkinMatrices.Mcomp2_11, 2:Ny-1, 2:Ny-1)
	    S1z = view(GalerkinMatrices.Mcomp3_11, 2:Nz-1, 2:Nz-1)

		Y = apply_poisson1_tenopopt(X,Mx,My,Mz,S1x,S1y,S1z)
	    return Y
	end

	function apply_poisson1_tenopopt(X::Array{Float64,3},Mx::AbstractMatrix{Float64},My::AbstractMatrix{Float64},Mz::AbstractMatrix{Float64},
									 S1x::AbstractMatrix{Float64},S1y::AbstractMatrix{Float64},S1z::AbstractMatrix{Float64})
		TensorOperations.@tensoropt begin	
			Y[n1,n2,n3] := (X[m1,m2,m3] * S1x[n1,m1] * My[n2,m2] * Mz[n3,m3]) +
			               (X[m1,m2,m3] * Mx[n1,m1] * S1y[n2,m2] * Mz[n3,m3]) +
			               (X[m1,m2,m3] * Mx[n1,m1] * My[n2,m2] * S1z[n3,m3])
		end
	    return Y
	end

	function apply_poisson2(X::Array{Float64,3},GalerkinMatrices::GalerkinMatrices3D)
	    (N1,N2,N3) = size(X)
	    dimens = [N1,N2,N3]
	    Lx = GalerkinMatrices.Lcomp1_00
	    Ly = GalerkinMatrices.Lcomp2_00
	    Lz = GalerkinMatrices.Lcomp3_00
	    Sx = GalerkinMatrices.Mcomp1_11
	    Sy = GalerkinMatrices.Mcomp2_11
	    Sz = GalerkinMatrices.Mcomp3_11

	    Y = zeros((N1,N2,N3))
	    rowind = [1]; colinds = [2,3]
	    Y = Y .+ matten( Lx\(Sx*(Lx'\tenmat(X,row=rowind,col=colinds))), rowind,colinds,dimens)
	    rowind = [2]; colinds = [1,3]
	    Y = Y .+ matten(Ly\(Sy*(Ly'\tenmat(X,row=rowind,col=colinds))), rowind,colinds,dimens)
	    rowind = [3]; colinds = [1,2]
	    Y = Y .+ matten(Lz\(Sz*(Lz'\tenmat(X,row=rowind,col=colinds))), rowind,colinds,dimens)

	    return Y
	end

	# CG for 3D arrays
	function conjugate_gradient(x0::AbstractArray{Float64,3},b::AbstractArray{Float64,3},GalerkinMatrices::GalerkinMatrices3D;apply_operator=apply_poisson1_tenop_nobconds::Function,tol=1e-9::Float64,maxiters=500::Int64)
	    (N1,N2,N3) = size(x0)
	    xi = zeros((N1,N2,N3))
		conjugate_gradient!(xi,x0,b,GalerkinMatrices;apply_operator=apply_operator,tol=tol,maxiters=maxiters)
		return xi
	end

	function conjugate_gradient!(xi::AbstractArray{Float64,3},x0::AbstractArray{Float64,3},b::AbstractArray{Float64,3},GalerkinMatrices::GalerkinMatrices3D;apply_operator=apply_poisson1_tenop_nobconds::Function,tol=1e-9::Float64,maxiters=500::Int64)
	    (N1,N2,N3) = size(x0)
	    NDom = N1*N2*N3
	    iters = 0
		Ax0 = apply_operator(x0,GalerkinMatrices)
		ri = reshape(b .- Ax0,(NDom,))
		di = zeros((NDom,))
		betai = 0.0
		i = 0
		while i < maxiters
			di = ri .+ betai*di
			di_reshp = reshape(di,(N1,N2,N3))
			Adi = reshape(apply_operator(di_reshp,GalerkinMatrices),(NDom,))
			riri = dot(ri,ri)
			alphai = riri/dot(di,Adi)
			xi .= xi .+ alphai*di_reshp
			ri = ri .- alphai*Adi
			ri_reshp = reshape(ri,(N1,N2,N3))
			Ari = reshape(apply_operator(ri_reshp,GalerkinMatrices),(NDom,))
			error = sqrt(dot(ri,Ari))
			if error < tol
				#println("Converged after $(i) iterations")
				break
			end
			betai = dot(ri,ri)/riri
			i = i + 1
		end
		iters = i
		if iters == maxiters
			println("Error: CG failed to converge within $(maxiters) iterations!")
		end
	end

	# CG for 4D arrays
	function conjugate_gradient(x0::AbstractArray{Float64,4},b::AbstractArray{Float64,4},GalerkinMatrices::GalerkinMatrices3D;apply_operator=apply_poisson1_tenop_nobconds::Function,tol=1e-9::Float64,maxiters=500::Int64)
	    (N1,N2,N3,r) = size(x0)
	    xi = zeros((N1,N2,N3,r))
	    conjugate_gradient!(xi,x0,b,GalerkinMatrices;apply_operator=apply_operator,tol=tol,maxiters=maxiters)
		return xi
	end

	function conjugate_gradient!(xi::AbstractArray{Float64,4},x0::AbstractArray{Float64,4},b::AbstractArray{Float64,4},GalerkinMatrices::GalerkinMatrices3D;apply_operator=apply_poisson1_tenop_nobconds::Function,tol=1e-9::Float64,maxiters=500::Int64)
	    (N1,N2,N3,r) = size(x0)
	    NDom = N1*N2*N3
	    iters = zeros(Int64,(r))
	    for k = 1:r
	        Ax0 = apply_operator(x0[:,:,:,k],GalerkinMatrices)
	        ri = reshape(b[:,:,:,k] .- Ax0,(NDom,))
	        di = zeros((NDom,))
	        betai = 0.0
	        i = 0
	        while i < maxiters
	            di = ri .+ betai*di
	            di_reshp = reshape(di,(N1,N2,N3))
	            Adi = reshape(apply_operator(di_reshp,GalerkinMatrices),(NDom,))
	            riri = dot(ri,ri)
	            alphai = riri/dot(di,Adi)
	            xi[:,:,:,k] .= xi[:,:,:,k] .+ alphai*di_reshp
	            ri = ri .- alphai*Adi
	            ri_reshp = reshape(ri,(N1,N2,N3))
	            Ari = reshape(apply_operator(ri_reshp,GalerkinMatrices),(NDom,))
	            error = sqrt(dot(ri,Ari))
	            if error < tol
	                #println("Converged after $(i) iterations")
	                break
	            end
	            betai = dot(ri,ri)/riri
	            i = i + 1
	        end
	        iters[k] = i
	        if i == maxiters
	            println("Error: CG failed to converge within $(maxiters) iterations!")
	        end
	    end
	end

end