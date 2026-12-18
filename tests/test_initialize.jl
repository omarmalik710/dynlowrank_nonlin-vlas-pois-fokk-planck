module InitializeTests
    using ..LinearAlgebra
    using ..TensorToolbox
    using ..BSplineKit
    using ..SparseArrays
    using ..Test
    using ..mySplines
    using ..Structs
    using ..Initialize

    # Tests the sizes and lengths of the periodic grids in x (1D and 3D)
    runtests_periodicdomain() = @testset verbose = true "INITIALIZE PERIODIC DOMAIN (FOURIER BASIS)" begin
        # Test the base function _init_domain_period();
        # init_domain_period() calls this function
        @testset "_init_domain_period()" begin
            a = 0.5; x_min = 0.0; x_max = 2*pi/a
            Nxs = [32,34,63,64,126,128]
            @testset "Nx = $(Nxs[n])" for n = eachindex(Nxs)
                Nx = Nxs[n]
                (x,dx,L) = Initialize._init_domain_period(x_min,x_max,Nx)
                @test L ≈ (x[end]+dx) - x[1]
                @test length(x) == Nx
                @test all(i->((x[i]-x[i-1]) ≈ dx), 2:Nx)  
            end
        end

        # Test the 1D method of init_domain_period()
        @testset "init_domain_period(), 1D" begin
            a = 0.5; x_min = 0.0; x_max = 2*pi/a; Nx = 64 
            domain = Initialize.init_domain_period(x_min,x_max,Nx)
            x = domain.x; dx = domain.dx; L = domain.L
            @test L ≈ (x[end]+dx) - x[1]
            @test length(x) == Nx
            @test all(i->((x[i]-x[i-1]) ≈ dx), 2:Nx)  
        end

        # Test the 3D method of init_domain_period()
        @testset "init_domain_period(), 3D" begin
            a = 0.5; x_min = 0.0; x_max = 2*pi/a; Nx = 64
            b = 0.05; y_min = 0.0; y_max = 2*pi/b; Ny = 32
            c = 0.1; z_min = 0.0; z_max = 2*pi/c; Nz = 128
            domain = Initialize.init_domain_period(x_min,x_max,Nx,y_min,y_max,Ny,z_min,z_max,Nz)

            # Tests for x-compenent (component 1)
            x = domain.comp1; dx = domain.dcomp1; Lx = domain.Lcomp1
            @test Lx ≈ (x[end]+dx) - x[1]
            @test length(x) == Nx
            @test all(i->((x[i]-x[i-1]) ≈ dx), 2:Nx)  
            @test Nx == domain.Ncomp1

            # Tests for y-compenent (component 2)
            y = domain.comp2; dy = domain.dcomp2; Ly = domain.Lcomp2
            @test Ly ≈ (y[end]+dy) - y[1]
            @test length(y) == Ny
            @test all(i->((y[i]-y[i-1]) ≈ dy), 2:Ny)  
            @test Ny == domain.Ncomp2

            # Tests for z-compenent (component 3)
            z = domain.comp3; dz = domain.dcomp3; Lz = domain.Lcomp3
            @test Lz ≈ (z[end]+dz) - z[1]
            @test length(z) == Nz
            @test all(i->((z[i]-z[i-1]) ≈ dz), 2:Nz)  
            @test Nz == domain.Ncomp3

            # Tests for full domain
            dxDom = domain.dDom
            @test dxDom ≈ dx*dy*dz
            @test Nx*Ny*Nz == domain.NDom
        end
    end

    # Tests the knots, the B-spline bases and the grids in v (1D and 3D)
    runtests_nonperiodicdomain() = @testset verbose = true "INITIALIZE NON-PERIODIC DOMAIN (B-SPLINES BASIS)" begin
        # Test the base function init_bsplines_knots();
        # init_bsplines() calls this function
        @testset "_init_bsplines_knots()" begin
            v_min = -6.0; v_max = 6.0
            Nvs_knots = [32,34,63,64,126,128]
            @testset "Nv_knot = $(Nvs_knots[n])" for n = eachindex(Nvs_knots)
                Nv_knots = Nvs_knots[n]
                (v_knots,dv_knots,L) = Initialize._init_bsplines_knots(v_min,v_max,Nv_knots)
                @test L ≈ v_knots[end] - v_knots[1]
                @test length(v_knots) == Nv_knots
                @test all(i->((v_knots[i]-v_knots[i-1]) ≈ dv_knots), 2:Nv_knots)  
            end
        end

        # Test the 1D method of init_bsplines()
        @testset "init_bsplines(), 1D" begin
            v_min = -6.0; v_max = 6.0; Nv_knots = 64
            splineorder = 5; boundconds = Nothing()
            BSplines = Initialize.init_bsplines(v_min,v_max,Nv_knots,splineorder,boundconds)
            @test typeof(BSplines) <: mySplines.BSplines1D
            @test typeof(BSplines.bsplines) <: BSplineKit.RecombinedBSplineBasis
        end

        # Test the 3D method of init_bsplines()
        @testset "init_bsplines(), 3D" begin
            vx_min = -6.0; vx_max = 6.0; Nvx_knots = 64; splineordervx = 5
            vy_min = -6.0; vy_max = 6.0; Nvy_knots = 128; splineordervy = 4
            vz_min = -6.0; vz_max = 6.0; Nvz_knots = 32; splineordervz = 6
            boundcondsvx = Nothing(); boundcondsvy = Nothing(); boundcondsvz = Nothing()
            BSplines = Initialize.init_bsplines(vx_min,vx_max,Nvx_knots,splineordervx,
                                                vy_min,vy_max,Nvy_knots,splineordervy,
                                                vz_min,vz_max,Nvz_knots,splineordervz,
                                                boundcondsvx,boundcondsvy,boundcondsvz)

            @test typeof(BSplines) <: mySplines.BSplines3D
            @test typeof(BSplines.bsplines_comp1) <: BSplineKit.RecombinedBSplineBasis
            @test typeof(BSplines.bsplines_comp2) <: BSplineKit.RecombinedBSplineBasis
            @test typeof(BSplines.bsplines_comp3) <: BSplineKit.RecombinedBSplineBasis
        end

        # Test the base function _init_domain_nonperiod();
        # init_domain_nonperiod() calls this function
        @testset "_init_domain_nonperiod()" begin
            v_min = -6.0; v_max = 6.0
            splineorder = 6; boundconds = Nothing()
            Nvs_knots = [32,34,63,64,126,128]
            @testset "Nv_knot = $(Nvs_knots[n])" for n = eachindex(Nvs_knots)
                Nv_knots = Nvs_knots[n]
                BSplines = Initialize.init_bsplines(v_min,v_max,Nv_knots,splineorder,boundconds)
                (v,dv,L,N) = Initialize._init_domain_nonperiod(v_min,v_max,BSplines.bsplines)
                @test v_min <= v[1]
                @test v_max >= v[end]
                @test L >= v[end] - v[1]
                @test length(v) == N
                @test typeof(dv) == Vector{Float64}
                @test length(dv) == N-1
            end
        end

        # Test the 1D method of init_domain_nonperiod()
        @testset "init_domain_nonperiod(), 1D" begin
            v_min = -6.0; v_max = 6.0
            splineorder = 4; boundconds = Nothing()
            Nv_knots = 128
            BSplines = Initialize.init_bsplines(v_min,v_max,Nv_knots,splineorder,boundconds)
            domain = Initialize.init_domain_nonperiod(v_min,v_max,BSplines)
            v = domain.v; dv = domain.dv; L = domain.L; N = domain.N
            @test v_min <= v[1]
            @test v_max >= v[end]
            @test L >= v[end] - v[1]
            @test length(v) == N
            @test typeof(dv) == Vector{Float64}
            @test length(dv) == N-1
        end

        # Test the 3D method of init_domain_nonperiod()
        @testset "init_domain_nonperiod(), 3D" begin
            vx_min = -6.0; vx_max = 6.0; Nvx_knots = 114; splineordervx = 5
            vy_min = -6.0; vy_max = 6.0; Nvy_knots = 88; splineordervy = 4
            vz_min = -6.0; vz_max = 6.0; Nvz_knots = 50; splineordervz = 3
            boundcondsvx = Nothing(); boundcondsvy = Nothing(); boundcondsvz = Nothing()
            BSplines = Initialize.init_bsplines(vx_min,vx_max,Nvx_knots,splineordervx,
                                                vy_min,vy_max,Nvy_knots,splineordervy,
                                                vz_min,vz_max,Nvz_knots,splineordervz,
                                                boundcondsvx,boundcondsvy,boundcondsvz)
            domain = Initialize.init_domain_nonperiod(vx_min,vx_max,vy_min,vy_max,vz_min,vz_max,BSplines)
    
            # Tests for x-compenent (component 1)
            vx = domain.comp1; dvx = domain.dcomp1; Lvx = domain.Lcomp1; Nvx = domain.Ncomp1
            @test vx_min <= vx[1]
            @test vx_max >= vx[end]
            @test Lvx >= vx[end] - vx[1]
            @test length(vx) == Nvx
            @test typeof(dvx) == Vector{Float64}
            @test length(dvx) == Nvx-1
    
            # Tests for y-compenent (component 2)
            vy = domain.comp2; dvy = domain.dcomp2; Lvy = domain.Lcomp2; Nvy = domain.Ncomp2
            @test vy_min <= vy[1]
            @test vy_max >= vy[end]
            @test Lvy >= vy[end] - vy[1]
            @test length(vy) == Nvy
            @test typeof(dvy) == Vector{Float64}
            @test length(dvy) == Nvy-1
    
            # Tests for z-compenent (component 3)
            vz = domain.comp3; dvz = domain.dcomp3; Lvz = domain.Lcomp3; Nvz = domain.Ncomp3
            @test vz_min <= vz[1]
            @test vz_max >= vz[end]
            @test Lvz >= vz[end] - vz[1]
            @test length(vz) == Nvz
            @test typeof(dvz) == Vector{Float64}
            @test length(dvz) == Nvz-1
    
            # Tests for full domain
            @test Nvx*Nvy*Nvz == domain.NDom
        end
    end
end