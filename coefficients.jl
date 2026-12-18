module Coefficients
    using ..Structs
	using ..mySplines
	using ..Fourier
	using ..InnerProducts
	using ..TensorOperations

	# Integral ∫f dv = Σ_{i1,i2} X_{i1} S_{i1,i2} ∫V_{i2} dv in 1D, size (Nx,1), see compute_rho_tenop
	function compute_rho(f::Structs.fSVD1D,SplinesDLRintegs_v::mySplines.DynamicalLowRankIntegrals1D)

		S = f.S; X = f.X; Vcoefs = f.Vcoefs
		intB = SplinesDLRintegs_v.intB

		rho = X*S*(intB*Vcoefs)' # shape (N,1)
		return rho
	end

	# Integral ∫f dv = Σ_{i1,i2} X_{i1} S_{i1,i2} ∫V_{i2} dv on the grid in x, size (Nx,Ny,Nz,1) (sec:discrete_x). The integrals
	# intV = ∫V_{i2} dv are computed from the 1D integrals of the B-splines (eq:rho_vintegral)
	function compute_rho_tenop(f::Structs.fSVD3D,SplinesDLRintegs_v::mySplines.DynamicalLowRankIntegrals3D)

		S = f.S; X = f.X; Vcoefs = f.Vcoefs
		intBvx = SplinesDLRintegs_v.intBcomp1
		intBvy = SplinesDLRintegs_v.intBcomp2
		intBvz = SplinesDLRintegs_v.intBcomp3

		TensorOperations.@tensor begin
			intV[q1,q2,q3,i2] := Vcoefs[l1,l2,l3,i2] * intBvx[q1,l1] * intBvy[q2,l2] * intBvz[q3,l3] # shape (1,1,1,r)
		end
		intV = dropdims(intV,dims=(1,2)) # shape (1,r)

		TensorOperations.@tensor begin
			rho[m1,m2,m3,q] := X[m1,m2,m3,i1] * (S[i1,i2]*intV[q,i2]) # shape (Nx,Ny,Nz,1)
		end

		return rho
	end

	# Electric field E in 1D, size (Nx,1), see compute_E_tenop
	function compute_E(f::Structs.fSVD1D,SplinesDLRintegs_v::mySplines.DynamicalLowRankIntegrals1D,
						FourierCoefsPoisson::Fourier.FourierCoefsPoiss1D;advection="off"::String)

		Nx = f.Nx; kappa = f.kap; kappa_background = -kappa

		advection = lowercase(advection)
		if advection == "off"
			rho_f = Coefficients.compute_rho(f,SplinesDLRintegs_v)
			rho_background = ones((Nx,1))
			rho = kappa*rho_f .+ kappa_background*rho_background
			E = Fourier.solve_poisson(rho,FourierCoefsPoisson)
		elseif advection == "ones"
			E = ones((Nx,1))
		elseif advection == "zeros"
			E = zeros((Nx,1))
		else
			error("[ERROR] Invalid flag: advection = $(advection). \nAccepted values are 'off', 'ones', or zeros'.")
		end

		return E		
	end

	# Electric field E = -∇_x u of f, size (3,Nx,Ny,Nz,1), where u solves the Poisson equation -Δ_x u = κ ∫f dv - κ
	# (eq:vlaspoisfokkplanck_normalized, where κ = -1). The last term is the constant background of opposite charge.
	# For the advection tests, E can be replaced in each direction by 1 ("ones") or 0 ("zeros"); the default "off" gives the
	# electric field of the VPFP equation
	function compute_E_tenop(f::Structs.fSVD3D,SplinesDLRintegs_v::mySplines.DynamicalLowRankIntegrals3D,
							  FourierCoefsPoisson::Fourier.FourierCoefsPoiss3D;advection=("off","off","off")::NTuple{3,String})

		Nx = f.Nx; Ny = f.Ny; Nz = f.Nz
		kappa = f.kap; kappa_background = -kappa

		advection = lowercase.(advection)
		oneszeros_check(string::String) = (string == "ones") || (string == "zeros")
		if advection == ("off","off","off")
			rho_f = Coefficients.compute_rho_tenop(f,SplinesDLRintegs_v)
			rho_background = ones((Nx,Ny,Nz,1))
			rho = kappa*rho_f .+ kappa_background*rho_background
			E = Fourier.solve_poisson(rho,FourierCoefsPoisson)
		elseif all(oneszeros_check,advection) == true
			E = zeros((3,Nx,Ny,Nz,1))
			for q = [1,2,3]
				if advection[q] == "ones"
					E[q,:,:,:,:] .= 1.0
				end
			end
		else
			error("[ERROR] Invalid flag: advection = $(advection). \nAccepted values are 3-tuples of the form:\n
			1. ('off','off','off)\n
			2. 3-tuples consisting of either 'ones' and/or 'zeros' as entries")
		end

		return E		
	end

	# Collision term in the K-step, g1_{i2'} = Σ_{i2,j2} K_{i2} K_{j2} <V_{i2'},C[V_{i2},V_{j2}]> with K_{i2} = Σ_{i1} X_{i1} S_{i1,i2}
	# (eq:K-equations), size (Nx,Ny,Nz,r). (X1,S1) belong to the first argument of C, (X2,S2) to the Rosenbluth potentials
	function compute_g1_tenop(X1::Array{Float64,4},X2::Array{Float64,4},e5::Array{Float64,3},S1::Matrix{Float64},S2::Matrix{Float64})
		(N1,N2,N3,r) = size(X1)
		g1 = zeros(N1,N2,N3,r)

		TensorOperations.@tensor SSe5[ip2,i1,j1] := (e5[ip2,i2,j2]*S1[i1,i2]) * S2[j1,j2]
		for i1 = 1:r
			TensorOperations.@tensor result[m1,m2,m3,ip2] := (X1[:,:,:,i1].*X2)[m1,m2,m3,j1] * SSe5[:,i1,:][ip2,j1]
			g1 = g1 + result  # shape (Nx,Ny,Nz,r)
		end

		return g1
	end

	# Collision term in the L-step, g2_{i1'} = Σ_{i1,j1} <X_{i1'},X_{i1} X_{j1}> C[L_{i1},L_{j1}] with L_{i1} = Σ_{i2} S_{i1,i2} V_{i2}
	# (eq:L-equations), projected onto the B-splines as in eq:L-equations2, size (Nvx,Nvy,Nvz,r). C is bilinear, so that C[L,L]
	# is computed from CVV = C[V,V], which contains the minus sign in front of the collision term in eq:L-equations2
	function compute_g2_tenop(CVV::Array{Float64,5},e6::Array{Float64,3},S1::Matrix{Float64},S2::Matrix{Float64})

		TensorOperations.@tensor begin
			g2[lp1,lp2,lp3,ip1] := ( (e6[ip1,i1,j1]*S1[i1,i2]) * S2[j1,j2] ) *
								   CVV[lp1,lp2,lp3,i2,j2] # shape (Nvx,Nvy,Nvz,r)
		end

		return g2
	end

	# Collision term in the S-step (eq:S-equations), size (r,r):
	# g3_{i1',i2'} = Σ_{i1,i2,j1,j2} S_{i1,i2} S_{j1,j2} <X_{i1'},X_{i1} X_{j1}> <V_{i2'},C[V_{i2},V_{j2}]>
	function compute_g3_tenop(S1::Matrix{Float64},S2::Matrix{Float64},e6::Array{Float64,3},e5::Array{Float64,3})

		TensorOperations.@tensor begin
			g3[ip1,ip2] := ( (e6[ip1,i1,j1]*S1[i1,i2]) * S2[j1,j2] ) *
						   e5[ip2,i2,j2] # shape (r,r)
		end

		return g3
	end
end
