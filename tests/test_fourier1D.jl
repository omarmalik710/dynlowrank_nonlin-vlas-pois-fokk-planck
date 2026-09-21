using ..Test
using ..LinearAlgebra
using ..FFTW
using ..Structs
using ..Initialize
using ..Fourier
using ..Derivatives
using ..InnerProducts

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
        gradrho = Derivatives.compute_grad(rho,FourierCoefsGradient_x)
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
        c2fd2f_true = zeros((r,r))
        d3fdfE_true = zeros((r,r))
        for i = 1:r
            fxs[:,i] = sin.(i*a*x)
            dfxs[:,i] = i*a*cos.(i*a*x)
            c2fd2f_true[i,i] = -a*(i^2)*pi
            # Construct true value of d3(f,f,E), obtained using Mathematica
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
                d3fdfE_true[i,j] = alpha*j*0.25*x_max*a*tempsum
            end
        end

        c2fdf = InnerProducts.compute_c2(fxs,fxs,FourierCoefsGradient_x)*dx
        c2fd2f = InnerProducts.compute_c2(fxs,dfxs,FourierCoefsGradient_x)*dx
        d3fdfE = InnerProducts.compute_d3(fxs,dfxs,Ex)*dx
        error_c2fdf = norm(c2fdf)/sqrt(r*r)
        error_c2fd2f = norm(c2fd2f_true.-c2fd2f)/norm(c2fd2f_true)
        error_d3fdfE = norm(d3fdfE_true.-d3fdfE)/norm(d3fdfE_true)
        @test error_c2fdf <= tolerance
        @test error_c2fd2f <= tolerance
        @test error_d3fdfE <= tolerance
        #println("error_c2fdf = ",error_c2fdf)
        #println("error_c2fd2f = ",error_c2fd2f)
        #println("error_d3fdfE = ",error_d3fdfE)

    end
end