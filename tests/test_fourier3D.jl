using ..Test
using ..LinearAlgebra
using ..FFTW
using ..Structs
using ..Initialize
using ..Fourier
using ..InnerProducts

# 3D counterpart of runtests_fourier1D: gradient, solution of Poisson's equation and the inner products e3 = <X,grad(X)>,
# e4 = <X,E X> and e6 = <X,X X>
runtests_fourier3D(;tolerance=1e-10::Float64) = @testset verbose = true "[3D] TESTS FOR FOURIER BASIS" begin

    @testset "Derivatives and Poisson" begin

        a = 0.5; alpha = 0.1
        x_min = 0.0; x_max = 2*pi/a
        y_min = 0.0; y_max = 2*pi/a
        z_min = 0.0; z_max = 2*pi/a
        N = 64
        Nx = N
        Ny = N
        Nz = N

        xdomain = Initialize.init_domain_period(x_min,x_max,Nx,y_min,y_max,Ny,z_min,z_max,Nz)
        x = xdomain.comp1 # size (Nx,)
        y = xdomain.comp2 # size (Ny,)
        z = xdomain.comp3 # size (Nz,)
        x = reshape(x,(size(x)...,1,1,1)) # size (Nx,1,1,1)
        y = reshape(y,(1,size(y)...,1,1)) # size (1,Ny,1,1)
        z = reshape(z,(1,1,size(z)...,1)) # size (1,1,Nz,1)
        dx = xdomain.dcomp1
        dy = xdomain.dcomp2
        dz = xdomain.dcomp3
        oneslikex = ones(size(x))
        oneslikey = ones(size(y))
        oneslikez = ones(size(z))

        gradrho_true = zeros((3,Nx,Ny,Nz,1))
        neg_gradf_true = zeros((3,Nx,Ny,Nz,1))
        rho = alpha*(cos.(a.*x) .+ cos.(a.*y) .+ cos.(a.*z))
        gradrho_true[1,:,:,:,:] = -(alpha*a)*sin.(a.*x).*oneslikey.*oneslikez
        gradrho_true[2,:,:,:,:] = -(alpha*a)*oneslikex.*sin.(a.*y).*oneslikez
        gradrho_true[3,:,:,:,:] = -(alpha*a)*oneslikex.*oneslikey.*sin.(a.*z)
        neg_gradf_true[1,:,:,:,:] = (alpha/a)*sin.(a.*x).*oneslikey.*oneslikez
        neg_gradf_true[2,:,:,:,:] = (alpha/a)*oneslikex.*sin.(a.*y).*oneslikez
        neg_gradf_true[3,:,:,:,:] = (alpha/a)*oneslikex.*oneslikey.*sin.(a.*z)

        (FourierCoefsGradient_x,_,FourierCoefsPoisson_x) = Fourier.init_fouriercoefs(xdomain)
        gradrho = Fourier.compute_grad(rho,FourierCoefsGradient_x)
        neg_gradf = Fourier.solve_poisson(rho,FourierCoefsPoisson_x)

        error_gradrho = norm(gradrho_true.-gradrho)*sqrt(dx*dy*dz/3)/(norm(gradrho_true)*sqrt(dx*dy*dz/3))
        error_neg_gradf = norm(neg_gradf_true.-neg_gradf)*sqrt(dx*dy*dz/3)/(norm(neg_gradf_true)*sqrt(dx*dy*dz/3))
        @test error_gradrho <= tolerance
        @test error_neg_gradf <= tolerance
        #println("error_gradrho = ",error_gradrho)
        #println("error_neg_gradf = ",error_neg_gradf)

    end

    @testset "Integrals with sines and cosines" begin

        # Test inner product functions on input functions
        # and/or their derivatives, which are chosen such
        # that the output matrices are NOT zero matrices
            
        a = 0.5; alpha = 0.01
        k = 3;
        x_min = 0.0; x_max = 2*pi/a
        y_min = 0.0; y_max = 2*pi/a
        z_min = 0.0; z_max = 2*pi/a
        N = 64
        Nx = N
        Ny = N
        Nz = N
        r = 10
            
        xdomain = Initialize.init_domain_period(x_min,x_max,Nx,y_min,y_max,Ny,z_min,z_max,Nz)
        x = xdomain.comp1 # size (Nx,)
        y = xdomain.comp2 # size (Ny,)
        z = xdomain.comp3 # size (Nz,)
        x = reshape(x,(size(x)...,1,1,1)) # size (Nx,1,1,1)
        y = reshape(y,(1,size(y)...,1,1)) # size (1,Ny,1,1)
        z = reshape(z,(1,1,size(z)...,1)) # size (1,1,Nz,1)
        dx = xdomain.dcomp1
        dy = xdomain.dcomp2
        dz = xdomain.dcomp3
        oneslikex = ones(size(x))
        oneslikey = ones(size(y))
        oneslikez = ones(size(z))
        (FourierCoefsGradient_x,_,_) = Fourier.init_fouriercoefs(xdomain)
            
        gradrho_true = zeros((3,Nx,Ny,Nz,1))
        neg_gradf_true = zeros((3,Nx,Ny,Nz,1))
        E = zeros(3,Nx,Ny,Nz,1)
        E[1,:,:,:,:] = alpha*sin.(k*a*x).*cos.(k*a*y).*cos.(k*a*z)
        E[2,:,:,:,:] = alpha*cos.(k*a*x).*sin.(k*a*y).*cos.(k*a*z)
        E[3,:,:,:,:] = alpha*cos.(k*a*x).*cos.(k*a*y).*sin.(k*a*z)
            
        fs = zeros((Nx,Ny,Nz,r))
        gs = zeros((Nx,Ny,Nz,r))
        dfs = zeros((Nx,Ny,Nz,r))
        e3fd2f_true = zeros((3,r,r))
        e4fdfE_true = zeros((3,r,r))
        e6ggg_true = zeros((r,r,r))
        for i = 1:r
            fs[:,:,:,i] = sin.(i*a*x).*sin.(i*a*y).*sin.(i*a*z)
            gs[:,:,:,i] = cos.(i*a*x).*cos.(i*a*y).*cos.(i*a*z)
            dfs[:,:,:,i] = i*a*(cos.(i*a*x).*sin.(i*a*y).*sin.(i*a*z).+
                                sin.(i*a*x).*cos.(i*a*y).*sin.(i*a*z).+
                                sin.(i*a*x).*sin.(i*a*y).*cos.(i*a*z))
            e3fd2f_true[:,i,i] .= -(i^2)*pi^3 / a
            # Construct true value of e4(f,f,E), obtained using Mathematica
            for j = 1:r
                tempsum1 = 0.0
                tempsum2 = 0.0
                if k == i + j
                    tempsum1 = tempsum1 + 1
                    tempsum2 = tempsum2 - 1
                end
                if k == -i + j
                    tempsum1 = tempsum1 - 1
                    tempsum2 = tempsum2 + 1
                end
                if k == i - j
                    tempsum1 = tempsum1 + 1
                    tempsum2 = tempsum2 + 1
                end
                if k == -i - j
                    tempsum1 = tempsum1 - 1
                    tempsum2 = tempsum2 - 1
                end
                tempsum1 = 0.25*2*pi*j*tempsum1
                tempsum2 = 0.25*2*pi*tempsum2/a
                e4fdfE_true[1,i,j] = alpha*tempsum1*tempsum2*tempsum2
                e4fdfE_true[2,i,j] = alpha*tempsum2*tempsum1*tempsum2
                e4fdfE_true[3,i,j] = alpha*tempsum2*tempsum2*tempsum1
            end
        
            for k = 1:r
                for j = 1:r
                    for i = 1:r
                        tempsum = 0.0
                        if k == i + j
                            tempsum = tempsum + 1
                        end
                        if k == -i + j
                            tempsum = tempsum + 1
                        end
                        if k == i - j
                            tempsum = tempsum + 1
                        end
                        if k == -i - j
                            tempsum = tempsum + 1
                        end
                        tempsum = 0.25*2*pi*tempsum/a
                        e6ggg_true[i,j,k] = tempsum^3
                    end
                end
            end
        end
        
        e3fdf = InnerProducts.compute_e3_tenop(fs,fs,FourierCoefsGradient_x)*dx*dy*dz
        e3fd2f = InnerProducts.compute_e3_tenop(fs,dfs,FourierCoefsGradient_x)*dx*dy*dz
        e4fdfE = InnerProducts.compute_e4_tenop(fs,dfs,E)*dx*dy*dz
        e6ggg = InnerProducts.compute_e6_tenop(gs,gs,gs)*dx*dy*dz
        error_e3fdf = norm(e3fdf)/sqrt(3*r*r)
        error_e3fd2f = norm(e3fd2f_true.-e3fd2f)/norm(e3fd2f_true)
        error_e4fdfE = norm(e4fdfE_true.-e4fdfE)/norm(e4fdfE_true)
        error_e6ggg = norm(e6ggg_true.-e6ggg)/norm(e6ggg_true)
        @test error_e3fdf <= tolerance
        @test error_e3fd2f <= tolerance
        @test error_e4fdfE <= tolerance
        @test error_e6ggg <= tolerance
        #println("error_e3fdf = ",error_e3fdf)
        #println("error_e3fd2f = ",error_e3fd2f)
        #println("error_e4fdfE = ",error_e4fdfE)
        #println("error_e6ggg = ",error_e6ggg)
    end
end