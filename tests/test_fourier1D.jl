using ..Test
using ..LinearAlgebra
using ..FFTW
using ..Structs
using ..Initialize
using ..Fourier
using ..InnerProducts

# Compares the gradient, the solution of Poisson's equation and the inner products e3 = <X,dX/dx> and e4 = <X,E X>
# in the Fourier basis with exact values
runtests_fourier1D(;tolerance=1e-10::Float64) = @testset verbose = true "[1D] TESTS FOR FOURIER BASIS" begin

    @testset "Derivatives and Poisson" begin

        a = 0.5; alpha = 0.1
        x_min = 0.0; x_max = 2*pi/a
        Nx = 1024

        xdomain = Initialize.init_domain_period(x_min,x_max,Nx)
        x = xdomain.x # size (Nx,)
        x = reshape(x,(size(x)...,1)) # size (Nx,1)
        dx = xdomain.dx

        rho = alpha*cos.(a.*x)
        gradrho_true = -(alpha*a)*sin.(a.*x)
        neg_gradf_true = (alpha/a)*sin.(a.*x)

        (FourierCoefsGradient_x,_,FourierCoefsPoisson_x) = Fourier.init_fouriercoefs(xdomain)
        gradrho = Fourier.compute_grad(rho,FourierCoefsGradient_x)
        neg_gradf = Fourier.solve_poisson(rho,FourierCoefsPoisson_x)

        error_gradrho = norm(gradrho_true.-gradrho)*sqrt(dx)/(norm(gradrho_true)*sqrt(dx))
        error_neg_gradf = norm(neg_gradf_true.-neg_gradf)*sqrt(dx)/(norm(neg_gradf_true)*sqrt(dx))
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
        Nx = 128
        r = 5

        xdomain = Initialize.init_domain_period(x_min,x_max,Nx)
        x = xdomain.x # size (Nx,)
        x = reshape(x,(size(x)...,1)) # size (Nx,1)
        dx = xdomain.dx
        (FourierCoefsGradient_x,_,_) = Fourier.init_fouriercoefs(xdomain)
        Ex = alpha*sin.(k*a*x)

        fxs = zeros((Nx,r))
        dfxs = zeros((Nx,r))
        e3fd2f_true = zeros((r,r))
        e4fdfE_true = zeros((r,r))
        for i = 1:r
            fxs[:,i] = sin.(i*a*x)
            dfxs[:,i] = i*a*cos.(i*a*x)
            e3fd2f_true[i,i] = -a*(i^2)*pi
            # Construct true value of e4(f,f,E), obtained using Mathematica
            for j = 1:r
                tempsum = 0.0
                if k == i + j
                    tempsum = tempsum + 1
                end
                if k == -i + j
                    tempsum = tempsum - 1
                end
                if k == i - j
                    tempsum = tempsum + 1
                end
                if k == -i - j
                    tempsum = tempsum - 1
                end
                e4fdfE_true[i,j] = alpha*j*0.25*x_max*a*tempsum
            end
        end

        e3fdf = InnerProducts.compute_e3(fxs,fxs,FourierCoefsGradient_x)*dx
        e3fd2f = InnerProducts.compute_e3(fxs,dfxs,FourierCoefsGradient_x)*dx
        e4fdfE = InnerProducts.compute_e4(fxs,dfxs,Ex)*dx
        error_e3fdf = norm(e3fdf)/sqrt(r*r)
        error_e3fd2f = norm(e3fd2f_true.-e3fd2f)/norm(e3fd2f_true)
        error_e4fdfE = norm(e4fdfE_true.-e4fdfE)/norm(e4fdfE_true)
        @test error_e3fdf <= tolerance
        @test error_e3fd2f <= tolerance
        @test error_e4fdfE <= tolerance
        #println("error_e3fdf = ",error_e3fdf)
        #println("error_e3fd2f = ",error_e3fd2f)
        #println("error_e4fdfE = ",error_e4fdfE)

    end
end