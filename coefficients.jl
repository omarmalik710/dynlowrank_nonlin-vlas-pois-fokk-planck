module Coefficients
    using ..Structs
	using ..mySplines
	using ..Fourier
	using ..InnerProducts
	using ..TensorOperations

	function compute_rho(fMu::Structs.fSVD1D,SplinesDLRintegs_v::mySplines.DynamicalLowRankIntegrals1D)

		SMu = fMu.S; XMu = fMu.X; VMucoefs = fMu.Vcoefs
		b0 = SplinesDLRintegs_v.b0

		rhoMu = XMu*SMu*(b0*VMucoefs)' # shape (N,1)
		return rhoMu
	end

	function compute_rho_tenop(fMu::Structs.fSVD3D,SplinesDLRintegs_v::mySplines.DynamicalLowRankIntegrals3D)

		SMu = fMu.S; XMu = fMu.X; VMucoefs = fMu.Vcoefs
		b0vx = SplinesDLRintegs_v.b0comp1
		b0vy = SplinesDLRintegs_v.b0comp2
		b0vz = SplinesDLRintegs_v.b0comp3

		TensorOperations.@tensor begin
			e3Mu[m1,m2,m3,i2] := VMucoefs[n1,n2,n3,i2] * b0vx[m1,n1] * b0vy[m2,n2] * b0vz[m3,n3] # shape (1,1,1,rv)
		end
		e3Mu = dropdims(e3Mu,dims=(1,2)) # shape (1,rv)

		TensorOperations.@tensor begin
			rhoMu[n1,n2,n3,m] := XMu[n1,n2,n3,i1] * (SMu[i1,i2]*e3Mu[m,i2]) # shape (Nx,Ny,Nz,1)
		end

		return rhoMu
	end

	function compute_f0(fMu::Structs.fSVD1D,fNu::Structs.fSVD1D,SplinesDLRintegs_vMu::mySplines.DynamicalLowRankIntegrals1D,
						SplinesDLRintegs_vNu::mySplines.DynamicalLowRankIntegrals1D,FourierCoefsPoisson::Fourier.FourierCoefsPoiss1D;advection="off"::String)

		Nx = fMu.Nx; kapMu = fMu.kap; kapNu = fNu.kap

		advection = lowercase(advection)
		if advection == "off"
			rhoMu = Coefficients.compute_rho(fMu,SplinesDLRintegs_vMu)
			rhoNu = Coefficients.compute_rho(fNu,SplinesDLRintegs_vNu)
			rho = kapMu*rhoMu .+ kapNu*rhoNu
			f0 = Fourier.solve_poisson(rho,FourierCoefsPoisson)
		elseif advection == "ones"
			f0 = ones((Nx,1))
		elseif advection == "zeros"
			f0 = zeros((Nx,1))
		else
			error("[ERROR] Invalid flag: advection = $(advection). \nAccepted values are 'off', 'ones', or zeros'.")
		end

		return f0		
	end

	function compute_f0(fMu::Structs.fSVD1D,SplinesDLRintegs_vMu::mySplines.DynamicalLowRankIntegrals1D,
						FourierCoefsPoisson::Fourier.FourierCoefsPoiss1D;advection="off"::String)

		Nx = fMu.Nx; kapMu = fMu.kap; kapNu = -kapMu

		advection = lowercase(advection)
		if advection == "off"
			rhoMu = Coefficients.compute_rho(fMu,SplinesDLRintegs_vMu)
			rhoNu = ones((Nx,1))
			rho = kapMu*rhoMu .+ kapNu*rhoNu
			f0 = Fourier.solve_poisson(rho,FourierCoefsPoisson)
		elseif advection == "ones"
			f0 = ones((Nx,1))
		elseif advection == "zeros"
			f0 = zeros((Nx,1))
		else
			error("[ERROR] Invalid flag: advection = $(advection). \nAccepted values are 'off', 'ones', or zeros'.")
		end

		return f0		
	end

	function compute_f0_tenop(fMu::Structs.fSVD3D,SplinesDLRintegs_vMu::mySplines.DynamicalLowRankIntegrals3D,
							  FourierCoefsPoisson::Fourier.FourierCoefsPoiss3D;advection=("off","off","off")::NTuple{3,String})

		Nx = fMu.Nx; Ny = fMu.Ny; Nz = fMu.Nz
		kapMu = fMu.kap; kapNu = -kapMu

		advection = lowercase.(advection)
		oneszeros_check(string::String) = (string == "ones") || (string == "zeros")
		if advection == ("off","off","off")
			rhoMu = Coefficients.compute_rho_tenop(fMu,SplinesDLRintegs_vMu)
			rhoNu = ones((Nx,Ny,Nz,1))
			println("size(rhoMu) = ",size(rhoMu))
			println("size(rhoNu) = ",size(rhoNu))
			rho = kapMu*rhoMu .+ kapNu*rhoNu
			f0 = Fourier.solve_poisson(rho,FourierCoefsPoisson)
		elseif all(oneszeros_check,advection) == true
			f0 = zeros((3,Nx,Ny,Nz,1))
			for q = [1,2,3]
				if advection[q] == "ones"
					f0[q,:,:,:,:] .= 1.0
				end
			end
		else
			error("[ERROR] Invalid flag: advection = $(advection). \nAccepted values are 3-tuples of the form:\n
			1. ('off','off','off)\n
			2. 3-tuples consisting of either 'ones' and/or 'zeros' as entries")
		end

		return f0		
	end

	function compute_f1(XMu::Matrix{Float64},fChi::Structs.fSVD1D,SplinesDLRintegs_v::mySplines.DynamicalLowRankIntegrals1D,FourierCoefsPoisson::Fourier.FourierCoefsPoiss1D)

		f0Chi = compute_f0(fChi,SplinesDLRintegs_v,FourierCoefsPoisson) # shape (N,1)
		f1Mu_Chi = InnerProducts.compute_d3(XMu,XMu,f0Chi) # shape (rx,rx,1)

		return f1Mu_Chi
	end

	function compute_f1(XMu::Matrix{Float64},f0Chi::Matrix{Float64})

		f1Mu_Chi = InnerProducts.compute_d3(XMu,XMu,f0Chi) # shape (rx,rx,1)
		return f1Mu_Chi
	end

	function compute_f1_tenop(XMu::Array{Float64,4},fChi::Structs.fSVD3D,SplinesDLRintegs_v::mySplines.DynamicalLowRankIntegrals3D,FourierCoefsPoisson::Fourier.FourierCoefsPoiss3D)

		f0Chi = compute_f0_tenop(fChi,SplinesDLRintegs_v,FourierCoefsPoisson) # shape (3,Nx,Ny,Nz,1)
		f1Mu_Chi = InnerProducts.compute_d3_tenop(XMu,XMu,f0Chi) # shape (3,rx,rx,1)

		return f1Mu_Chi
	end

	function compute_f1_tenop(XMu::Array{Float64,4},f0Chi::Array{Float64,5})

		f1Mu_Chi = InnerProducts.compute_d3_tenop(XMu,XMu,f0Chi) # shape (3,rx,rx,1)

		return f1Mu_Chi
	end

end