module Fourier
	using ..FFTW
	using ..Structs
	using ..LinearAlgebra

	FourierCoefsGrad1D = Vector{ComplexF64}

	struct FourierCoefsGrad3D
	    fcoefs_deriv_comp1::Vector{ComplexF64}
	    fcoefs_deriv_comp2::Vector{ComplexF64}
	    fcoefs_deriv_comp3::Vector{ComplexF64}
	end

	struct FourierCoefsHess3D
	    fcoefs_hess_comp11::Vector{ComplexF64}
	    fcoefs_hess_comp12::Matrix{ComplexF64}
	    fcoefs_hess_comp13::Matrix{ComplexF64}
	    fcoefs_hess_comp22::Vector{ComplexF64}
	    fcoefs_hess_comp23::Matrix{ComplexF64}
	    fcoefs_hess_comp33::Vector{ComplexF64}
	end

	struct FourierCoefsPoiss1D
	    kSqInv::Vector{Float64}
	    fcoefs_poisson::Vector{ComplexF64}
	end

	struct FourierCoefsPoiss3D
	    kSqInv::Array{Float64,3}
	    fcoefs_poisson_comp1::Array{ComplexF64,3}
	    fcoefs_poisson_comp2::Array{ComplexF64,3}
	    fcoefs_poisson_comp3::Array{ComplexF64,3}
	end

	FourierCoefsGrad = Union{FourierCoefsGrad1D,FourierCoefsGrad3D}

    function init_fouriercoefs(Domain::Structs.xDomain)
		FourierCoefsGradient = init_gradient(Domain)
		FourierCoefsHessian = init_hessian(Domain)
        FourierCoefsPoisson = init_poisson(Domain)

        return (FourierCoefsGradient,FourierCoefsHessian,FourierCoefsPoisson)
    end

	function _init_gradient(N::Int64,L::Float64)
    	# The fourier coefficient corresponding to mode k = N/2
		# should be real, but computing this coefficient for
		# the gradient by multiplying rho_hat with i*k results
		# in a pure imaginary coefficient. We thus set this to 0,
		# so that the product between i*k and rho_hat gives 0,
		# i.e: a real number.
        fcoefs_deriv = (2*pi/L).*[0; 1:N/2-1; 0; -N/2+1:-1].*1im
		return fcoefs_deriv
	end

	function init_gradient(Domain::Structs.xDomain1D)
		N = Domain.N
		L = Domain.L
		fcoefs_deriv = _init_gradient(N,L)
		return fcoefs_deriv
	end

	function init_gradient(Domain::Structs.xDomain3D)
        N1 = Domain.Ncomp1; N2 = Domain.Ncomp2; N3 = Domain.Ncomp3
        L1 = Domain.Lcomp1; L2 = Domain.Lcomp2; L3 = Domain.Lcomp3
		fcoefs_deriv_comp1 = _init_gradient(N1,L1)
		fcoefs_deriv_comp2 = _init_gradient(N2,L2)
		fcoefs_deriv_comp3 = _init_gradient(N3,L3)

        FourierCoefsGradient = FourierCoefsGrad3D(fcoefs_deriv_comp1,fcoefs_deriv_comp2,fcoefs_deriv_comp3)
		return FourierCoefsGradient
	end

	function _init_hessian(N::Int64,L::Float64)
        fcoefs_deriv = (2*pi/L).*[0; 1:N/2-1; -N/2:-1]
		return fcoefs_deriv
	end

	function init_hessian(Domain::Structs.xDomain1D)
        N = Domain.N
        L = Domain.L
        fcoefs_deriv = _init_hessian(N,L)
		fcoefs_hess = -fcoefs_deriv.*fcoefs_deriv
		return fcoefs_hess
	end

	function init_hessian(Domain::Structs.xDomain3D)
        N1 = Domain.Ncomp1; N2 = Domain.Ncomp2; N3 = Domain.Ncomp3
        L1 = Domain.Lcomp1; L2 = Domain.Lcomp2; L3 = Domain.Lcomp3

        fcoefs_deriv_comp1 = _init_hessian(N1,L1)
        fcoefs_deriv_comp2 = _init_hessian(N2,L2)
        fcoefs_deriv_comp3 = _init_hessian(N3,L3)

		fcoefs_hess_comp11 = -fcoefs_deriv_comp1.*fcoefs_deriv_comp1
		fcoefs_hess_comp12 = -fcoefs_deriv_comp1*transpose(fcoefs_deriv_comp2)
		fcoefs_hess_comp13 = -fcoefs_deriv_comp1*transpose(fcoefs_deriv_comp3)
		fcoefs_hess_comp22 = -fcoefs_deriv_comp2.*fcoefs_deriv_comp2
		fcoefs_hess_comp23 = -fcoefs_deriv_comp2*transpose(fcoefs_deriv_comp3)
		fcoefs_hess_comp33 = -fcoefs_deriv_comp3.*fcoefs_deriv_comp3

		FourierCoefsHessian = FourierCoefsHess3D(fcoefs_hess_comp11,fcoefs_hess_comp12,fcoefs_hess_comp13,fcoefs_hess_comp22,fcoefs_hess_comp23,fcoefs_hess_comp33) 
		return FourierCoefsHessian
	end

    function _init_poisson(N::Int64,L::Float64)
    	k = (2*pi/L).*[0:N/2-1; -N/2:-1]
    	return k
    end

    function init_poisson(Domain::Structs.xDomain1D)
		N = Domain.N
		L = Domain.L

		k = _init_poisson(N,L)
    	# The mode k = 0 of phi_hat is assumed to be zero,
		# so we set phi_hat(1) to 0. We also set kSq_inv(1)
		# arbitrarily to 0 to avoid division by zero.
		kSqInv = (1)./(k.^2)
    	kSqInv[1] = 0;

		# These coefficients will be multiplied with rho_hat,
		# giving Fourier coefficients for the electric field
		fcoefs_poisson = k.*kSqInv*(-1im)

    	# The fourier coefficients corresponding to modes k = 0,-N/2
		# should be real, but computing these coefficients for the electric
		# field by multiplying rho_hat with i*k/|k|^2 results in pure imaginary
    	# coefficients. We thus set these to 0, so that the product
    	# between i*k/|k|^2 and rho_hat gives 0, i.e: a real number.
    	fcoefs_poisson[1] = 0
    	fcoefs_poisson[Int64(N/2)+1] = 0
    	
        FourierCoefsPoisson = FourierCoefsPoiss1D(kSqInv,fcoefs_poisson)
    	return FourierCoefsPoisson
    end

    function init_poisson(Domain::Structs.xDomain3D)
		N1 = Domain.Ncomp1; N2 = Domain.Ncomp2; N3 = Domain.Ncomp3
        L1 = Domain.Lcomp1; L2 = Domain.Lcomp2; L3 = Domain.Lcomp3
    
		k1 = reshape(_init_poisson(N1,L1),(N1,1,1))
		k2 = reshape(_init_poisson(N2,L2),(1,N2,1))
		k3 = reshape(_init_poisson(N3,L3),(1,1,N3))
    	# The mode k1 = k2 = k3 = 0 of phi_hat is assumed
    	# to be zero, so we set phi_hat(1,1,1) to 0.
    	# We also set kSq_inv(1,1,1) arbitrarily to 0 to
		# avoid division by zero.
		kSqInv = (1)./(k1.^2 .+ k2.^2 .+ k3.^2)
    	kSqInv[1,1,1] = 0;

		# These coefficients will be multiplied with rho_hat,
		# giving Fourier coefficients for the electric field
		fcoefs_poisson_comp1 = k1.*kSqInv*(-1im)
		fcoefs_poisson_comp2 = k2.*kSqInv*(-1im)
		fcoefs_poisson_comp3 = k3.*kSqInv*(-1im)

    	# The fourier coefficients corresponding to modes
    	# (k1,k2,k3) = (0,0,0), (0,-N2/2,0), (-N1/2,0,0), (-N1/2,-N2/2,0),
		# (0,0,-N3/2), (0,-N2/2,-N3/2), (-N1/2,0,-N3/2), and (-N1/2,-N2/2,-N3/2)
    	# should be real, but computing these coefficients for the electric field by
    	# multiplying rho_hat with i*k/|k|^2 results in pure imaginary
    	# coefficients. We thus set these to 0, so that the product
    	# between i*k/|k|^2 and rho_hat gives 0, i.e: a real number.
    	fcoefs_poisson_comp1[1,1,1] = 0
    	fcoefs_poisson_comp1[1,Int64(N2/2)+1,1] = 0
    	fcoefs_poisson_comp1[Int64(N1/2)+1,1,1] = 0
    	fcoefs_poisson_comp1[Int64(N1/2)+1,Int64(N2/2)+1,1] = 0
    	fcoefs_poisson_comp1[1,1,Int64(N3/2)+1] = 0
    	fcoefs_poisson_comp1[1,Int64(N2/2)+1,Int64(N3/2)+1] = 0
    	fcoefs_poisson_comp1[Int64(N1/2)+1,1,Int64(N3/2)+1] = 0
    	fcoefs_poisson_comp1[Int64(N1/2)+1,Int64(N2/2)+1,Int64(N3/2)+1] = 0
    	
    	fcoefs_poisson_comp2[1,1,1] = 0
    	fcoefs_poisson_comp2[1,Int64(N2/2)+1,1] = 0
    	fcoefs_poisson_comp2[Int64(N1/2)+1,1,1] = 0
    	fcoefs_poisson_comp2[Int64(N1/2)+1,Int64(N2/2)+1,1] = 0
    	fcoefs_poisson_comp2[1,1,Int64(N3/2)+1] = 0
    	fcoefs_poisson_comp2[1,Int64(N2/2)+1,Int64(N3/2)+1] = 0
    	fcoefs_poisson_comp2[Int64(N1/2)+1,1,Int64(N3/2)+1] = 0
    	fcoefs_poisson_comp2[Int64(N1/2)+1,Int64(N2/2)+1,Int64(N3/2)+1] = 0

    	fcoefs_poisson_comp3[1,1,1] = 0
    	fcoefs_poisson_comp3[1,Int64(N2/2)+1,1] = 0
    	fcoefs_poisson_comp3[Int64(N1/2)+1,1,1] = 0
    	fcoefs_poisson_comp3[Int64(N1/2)+1,Int64(N2/2)+1,1] = 0
    	fcoefs_poisson_comp3[1,1,Int64(N3/2)+1] = 0
    	fcoefs_poisson_comp3[1,Int64(N2/2)+1,Int64(N3/2)+1] = 0
    	fcoefs_poisson_comp3[Int64(N1/2)+1,1,Int64(N3/2)+1] = 0
    	fcoefs_poisson_comp3[Int64(N1/2)+1,Int64(N2/2)+1,Int64(N3/2)+1] = 0

        FourierCoefsPoisson = FourierCoefsPoiss3D(kSqInv,fcoefs_poisson_comp1,fcoefs_poisson_comp2,fcoefs_poisson_comp3)
    	return FourierCoefsPoisson
    end

    function compute_grad(U::Matrix{Float64},fcoefs_deriv::Vector{ComplexF64})
    	fftdim = 1
    	gradU = real(ifft(fcoefs_deriv.*fft(U,fftdim),fftdim))
    	return gradU
    end

    function compute_grad(U::Array{Float64,4},FourierCoefsGrad::Fourier.FourierCoefsGrad3D)

    	(N1,N2,N3,r) = size(U)
    	gradU = zeros((3,N1,N2,N3,r))

    	fftdim1 = 1
    	fcoefs_deriv_comp1 = FourierCoefsGrad.fcoefs_deriv_comp1
    	gradU[1,:,:,:,:] = real(ifft(fcoefs_deriv_comp1.*fft(U,fftdim1),fftdim1))

    	fftdim2 = 2
    	fcoefs_deriv_comp2 = FourierCoefsGrad.fcoefs_deriv_comp2
    	gradU[2,:,:,:,:] = real(ifft(reshape(fcoefs_deriv_comp2,(1,N2,1)).*fft(U,fftdim2),fftdim2))

    	fftdim3 = 3
    	fcoefs_deriv_comp3 = FourierCoefsGrad.fcoefs_deriv_comp3
    	gradU[3,:,:,:,:] = real(ifft(reshape(fcoefs_deriv_comp3,(1,1,N3)).*fft(U,fftdim3),fftdim3))
    	
    	return gradU
    end

	function compute_hess(U::Matrix{Float64},fcoefs_hess::Vector{Float64})
		fftdim = 1
		hessU = real(ifft(fcoefs_hess.*fft(U,fftdim),fftdim))
		return hessU
	end

	function compute_hess(U::Array{Float64,4},FourierCoefsHess::Fourier.FourierCoefsHess3D)

		(N1,N2,N3,r) = size(U)
		hessU = zeros((3,3,N1,N2,N3,r))

		fcoefs_hess_comp11 = reshape(FourierCoefsHess.fcoefs_hess_comp11,(N1,1,1))
		fcoefs_hess_comp12 = reshape(FourierCoefsHess.fcoefs_hess_comp12,(N1,N2,1))
		fcoefs_hess_comp13 = reshape(FourierCoefsHess.fcoefs_hess_comp13,(N1,1,N3))
		fcoefs_hess_comp22 = reshape(FourierCoefsHess.fcoefs_hess_comp22,(1,N2,1))
		fcoefs_hess_comp23 = reshape(FourierCoefsHess.fcoefs_hess_comp23,(1,N2,N3))
		fcoefs_hess_comp33 = reshape(FourierCoefsHess.fcoefs_hess_comp33,(1,1,N3))

		fftdim11 = (1); fftdim12 = (1,2); fftdim13 = (1,3); fftdim22 = (2); fftdim23 = (2,3); fftdim33 = (3)
		hessU[1,1,:,:,:,:] .= real(ifft(fcoefs_hess_comp11.*fft(U,fftdim11),fftdim11))
		hessU[1,2,:,:,:,:] .= real(ifft(fcoefs_hess_comp12.*fft(U,fftdim12),fftdim12))
		hessU[1,3,:,:,:,:] .= real(ifft(fcoefs_hess_comp13.*fft(U,fftdim13),fftdim13))
		hessU[2,2,:,:,:,:] .= real(ifft(fcoefs_hess_comp22.*fft(U,fftdim22),fftdim22))
		hessU[2,3,:,:,:,:] .= real(ifft(fcoefs_hess_comp23.*fft(U,fftdim23),fftdim23))
		hessU[3,3,:,:,:,:] .= real(ifft(fcoefs_hess_comp33.*fft(U,fftdim33),fftdim33))
		hessU[2,1,:,:,:,:] .= hessU[1,2,:,:,:,:]
		hessU[3,1,:,:,:,:] .= hessU[1,3,:,:,:,:]
		hessU[3,2,:,:,:,:] .= hessU[2,3,:,:,:,:]
			
		return hessU
	end

    function solve_poisson(rho::Matrix{Float64},FourierCoefsPoisson::FourierCoefsPoiss1D)

    	fcoefs_poisson = FourierCoefsPoisson.fcoefs_poisson
    	fftdim = (1)
		rhohat = fft(rho,fftdim)
    	E = real(ifft(fcoefs_poisson.*rhohat,fftdim))

    	return E
    end

    function solve_poisson(rho::Array{Float64,4},FourierCoefsPoisson::FourierCoefsPoiss3D)

    	(N1,N2,N3,r) = size(rho)
    	E = zeros((3,N1,N2,N3,r))

    	fcoefs_poisson_comp1 = FourierCoefsPoisson.fcoefs_poisson_comp1
    	fcoefs_poisson_comp2 = FourierCoefsPoisson.fcoefs_poisson_comp2
    	fcoefs_poisson_comp3 = FourierCoefsPoisson.fcoefs_poisson_comp3
    	fftdim = (1,2,3)
		rhohat = fft(rho,fftdim)
    	E[1,:,:,:,:] = real(ifft(fcoefs_poisson_comp1.*rhohat,fftdim))
    	E[2,:,:,:,:] = real(ifft(fcoefs_poisson_comp2.*rhohat,fftdim))
    	E[3,:,:,:,:] = real(ifft(fcoefs_poisson_comp3.*rhohat,fftdim))
    	
    	return E
    end

	function solve_poisson_phi(rho::Matrix{Float64},FourierCoefsPoisson::FourierCoefsPoiss1D)

		kSqInv = FourierCoefsPoisson.kSqInv
		fftdim = (1)
	    rhohat = fft(rho,fftdim)
	    phihat = kSqInv.*rhohat
	    phi = real(ifft(phihat,fftdim))

	    return phi
	end

	function solve_poisson_phi(rho::Array{Float64,4},FourierCoefsPoisson::FourierCoefsPoiss3D)

		kSqInv = FourierCoefsPoisson.kSqInv
		fftdim = (1,2,3)
	    rhohat = fft(rho,fftdim)
	    phihat = kSqInv.*rhohat
	    phi = real(ifft(phihat,fftdim))

	    return phi
	end
end