module BoundaryTensorsTests
    using ..Test
    using ..LinearAlgebra
    using ..SpecialPolynomials
    using ..BSplineKit
    using ..Structs
    using ..Initialize
    using ..mySplines
    using ..InnerProducts
    using ..JLD
    using ..InhomoDirichlet

    runtests_boundtensors3D(splineorder::Int64,v_max::Float64,Nv_knots::Int64;tolerance=1e-12::Float64) = @testset verbose = true "[3D] TESTS FOR SYMMETRY OF BOUNDARY TENSORS, 'splineorder' = $(splineorder), 'v_max' = $(v_max), 'Nv_knots' = $(Nv_knots)" begin

        @testset "Gradient of phi" begin
            v_min = -v_max
            vx_min = v_min; vx_max = v_max
            vy_min = v_min; vy_max = v_max
            vz_min = v_min; vz_max = v_max

            Nvx_knots = Nv_knots
            Nvy_knots = Nv_knots
            Nvz_knots = Nv_knots
            splineorder_vx = splineorder
            splineorder_vy = splineorder
            splineorder_vz = splineorder

            savepath = "saveddata/boundarytensors_oldgaussquadpts"

            boundcondsvx = Nothing()
            boundcondsvy = Nothing()
            boundcondsvz = Nothing()
            BSplines_v = Initialize.init_bsplines(v_min,v_max,Nvx_knots,splineorder_vx,
                                                  v_min,v_max,Nvy_knots,splineorder_vy,
                                                  v_min,v_max,Nvz_knots,splineorder_vz,
                                                  boundcondsvx,boundcondsvy,boundcondsvz)

            bsplinesvx = BSplines_v.bsplines_comp1
            bsplinesvy = BSplines_v.bsplines_comp2
            bsplinesvz = BSplines_v.bsplines_comp3
            vdomain = Initialize.init_domain_nonperiod(v_min,v_max,v_min,v_max,
                                                       v_min,v_max,BSplines_v)

            vx = vdomain.comp1
            vy = vdomain.comp2
            vz = vdomain.comp3
            Nvx = vdomain.Ncomp1
            Nvy = vdomain.Ncomp2
            Nvz = vdomain.Ncomp3

            savepath_extra = "order$(splineorder)_vmax$(v_max)_N$(Nvx)N$(Nvy)N$(Nvz)"
            boundtensors_loadpath = "saveddata/boundarytensors_oldgaussquadpts"
            BoundaryTensorsGradPhi = InhomoDirichlet.load_boundarytensors_gradphi(BSplines_v,boundtensors_loadpath,splineorder,v_max)

            ### Symmetry tests for gradient of phi ###

            # Tgradphi1_xy{0,N}[k1,k2,l1,l2,l3] == Tgradphi2_xy{0,N}[k2,k1,l2,l1,l3] == Tgradphi3_{0,N}yz[k2,k1,l3,l2,l1]
            Tgradphi1 = BoundaryTensorsGradPhi.Tgradphi1_xy0
            Tgradphi2 = BoundaryTensorsGradPhi.Tgradphi2_xy0
            Tgradphi3 = BoundaryTensorsGradPhi.Tgradphi3_0yz
            symerror_gradphi1_xy0_xyswap = maximum(abs.(Tgradphi1 .- permutedims(Tgradphi2,[2,1,4,3,5])))
            symerror_gradphi1_xy0_xzswap = maximum(abs.(Tgradphi1 .- permutedims(Tgradphi3,[2,1,5,4,3])))
            @test symerror_gradphi1_xy0_xyswap < tolerance
            @test symerror_gradphi1_xy0_xzswap < tolerance
            Tgradphi1 .= BoundaryTensorsGradPhi.Tgradphi1_xyN
            Tgradphi2 .= BoundaryTensorsGradPhi.Tgradphi2_xyN
            Tgradphi3 .= BoundaryTensorsGradPhi.Tgradphi3_Nyz
            symerror_gradphi1_xyN_xyswap = maximum(abs.(Tgradphi1 .- permutedims(Tgradphi2,[2,1,4,3,5])))
            symerror_gradphi1_xyN_xzswap = maximum(abs.(Tgradphi1 .- permutedims(Tgradphi3,[2,1,5,4,3])))
            @test symerror_gradphi1_xyN_xyswap < tolerance
            @test symerror_gradphi1_xyN_xzswap < tolerance

            # Tgradphi1_x{0,N}z[k1,k3,l1,l2,l3] == Tgradphi2_{0,N}yz[k1,k3,l2,l1,l3] == Tgradphi3_x{0,N}z[k3,k1,l3,l2,l1]
            Tgradphi1 .= BoundaryTensorsGradPhi.Tgradphi1_x0z
            Tgradphi2 .= BoundaryTensorsGradPhi.Tgradphi2_0yz
            Tgradphi3 .= BoundaryTensorsGradPhi.Tgradphi3_x0z
            symerror_gradphi1_x0z_xyswap = maximum(abs.(Tgradphi1 .- permutedims(Tgradphi2,[1,2,4,3,5])))
            symerror_gradphi1_x0z_xzswap = maximum(abs.(Tgradphi1 .- permutedims(Tgradphi3,[2,1,5,4,3])))
            @test symerror_gradphi1_x0z_xyswap < tolerance
            @test symerror_gradphi1_x0z_xzswap < tolerance
            Tgradphi1 .= BoundaryTensorsGradPhi.Tgradphi1_xNz
            Tgradphi2 .= BoundaryTensorsGradPhi.Tgradphi2_Nyz
            Tgradphi3 .= BoundaryTensorsGradPhi.Tgradphi3_xNz
            symerror_gradphi1_xNz_xyswap = maximum(abs.(Tgradphi1 .- permutedims(Tgradphi2,[1,2,4,3,5])))
            symerror_gradphi1_xNz_xzswap = maximum(abs.(Tgradphi1 .- permutedims(Tgradphi3,[2,1,5,4,3])))
            @test symerror_gradphi1_xNz_xyswap < tolerance
            @test symerror_gradphi1_xNz_xzswap < tolerance

            # Tgradphi1_{0,N}yz[k2,k3,l1,l2,l3] == Tgradphi2_x{0,N}z[k2,k3,l2,l1,l3] == Tgradphi3_xy{0,N}[k3,k2,l3,l2,l1]
            Tgradphi1 .= BoundaryTensorsGradPhi.Tgradphi1_0yz
            Tgradphi2 .= BoundaryTensorsGradPhi.Tgradphi2_x0z
            Tgradphi3 .= BoundaryTensorsGradPhi.Tgradphi3_xy0
            symerror_gradphi1_0yz_xyswap = maximum(abs.(Tgradphi1 .- permutedims(Tgradphi2,[1,2,4,3,5])))
            symerror_gradphi1_0yz_xzswap = maximum(abs.(Tgradphi1 .- permutedims(Tgradphi3,[2,1,5,4,3])))
            @test symerror_gradphi1_0yz_xyswap < tolerance
            @test symerror_gradphi1_0yz_xzswap < tolerance
            Tgradphi1 .= BoundaryTensorsGradPhi.Tgradphi1_Nyz
            Tgradphi2 .= BoundaryTensorsGradPhi.Tgradphi2_xNz
            Tgradphi3 .= BoundaryTensorsGradPhi.Tgradphi3_xyN
            symerror_gradphi1_Nyz_xyswap = maximum(abs.(Tgradphi1 .- permutedims(Tgradphi2,[1,2,4,3,5])))
            symerror_gradphi1_Nyz_xzswap = maximum(abs.(Tgradphi1 .- permutedims(Tgradphi3,[2,1,5,4,3])))
            @test symerror_gradphi1_Nyz_xyswap < tolerance
            @test symerror_gradphi1_Nyz_xzswap < tolerance
        end

        @testset "Hessian of psi" begin
            v_min = -v_max
            vx_min = v_min; vx_max = v_max
            vy_min = v_min; vy_max = v_max
            vz_min = v_min; vz_max = v_max

            Nvx_knots = Nv_knots
            Nvy_knots = Nv_knots
            Nvz_knots = Nv_knots
            splineorder_vx = splineorder
            splineorder_vy = splineorder
            splineorder_vz = splineorder

            savepath = "saveddata/boundarytensors_oldgaussquadpts"

            boundcondsvx = Nothing()
            boundcondsvy = Nothing()
            boundcondsvz = Nothing()
            BSplines_v = Initialize.init_bsplines(v_min,v_max,Nvx_knots,splineorder_vx,
                                                  v_min,v_max,Nvy_knots,splineorder_vy,
                                                  v_min,v_max,Nvz_knots,splineorder_vz,
                                                  boundcondsvx,boundcondsvy,boundcondsvz)

            bsplinesvx = BSplines_v.bsplines_comp1
            bsplinesvy = BSplines_v.bsplines_comp2
            bsplinesvz = BSplines_v.bsplines_comp3
            vdomain = Initialize.init_domain_nonperiod(v_min,v_max,v_min,v_max,
                                                       v_min,v_max,BSplines_v)

            vx = vdomain.comp1
            vy = vdomain.comp2
            vz = vdomain.comp3
            Nvx = vdomain.Ncomp1
            Nvy = vdomain.Ncomp2
            Nvz = vdomain.Ncomp3

            savepath_extra = "order$(splineorder)_vmax$(v_max)_N$(Nvx)N$(Nvy)N$(Nvz)"
            boundtensors_loadpath = "saveddata/boundarytensors_oldgaussquadpts"
            BoundaryTensorsHessPsi = InhomoDirichlet.load_boundarytensors_hesspsi(BSplines_v,boundtensors_loadpath,splineorder,v_max)

            ### Symmetry tests for hessian of psi ###

            # Thesspsi11_xy{0,N}[k1,k2,l1,l2,l3] == Thesspsi22_xy{0,N}[k2,k1,l2,l1,l3] == Thesspsi33_{0,N}yz[k2,k1,l3,l2,l1]
            Thesspsi1 = BoundaryTensorsHessPsi.Thesspsi11_xy0
            Thesspsi2 = BoundaryTensorsHessPsi.Thesspsi22_xy0
            Thesspsi3 = BoundaryTensorsHessPsi.Thesspsi33_0yz
            symerror_hesspsi11_xy0_xyswap = maximum(abs.(Thesspsi1 .- permutedims(Thesspsi2,[2,1,4,3,5])))
            symerror_hesspsi11_xy0_xzswap = maximum(abs.(Thesspsi1 .- permutedims(Thesspsi3,[2,1,5,4,3])))
            @test symerror_hesspsi11_xy0_xyswap < tolerance
            @test symerror_hesspsi11_xy0_xzswap < tolerance
            Thesspsi1 .= BoundaryTensorsHessPsi.Thesspsi11_xyN
            Thesspsi2 .= BoundaryTensorsHessPsi.Thesspsi22_xyN
            Thesspsi3 .= BoundaryTensorsHessPsi.Thesspsi33_Nyz
            symerror_hesspsi11_xyN_xyswap = maximum(abs.(Thesspsi1 .- permutedims(Thesspsi2,[2,1,4,3,5])))
            symerror_hesspsi11_xyN_xzswap = maximum(abs.(Thesspsi1 .- permutedims(Thesspsi3,[2,1,5,4,3])))
            @test symerror_hesspsi11_xyN_xyswap < tolerance
            @test symerror_hesspsi11_xyN_xzswap < tolerance

            # Thesspsi11_x{0,N}z[k1,k3,l1,l2,l3] == Thesspsi22_{0,N}yz[k1,k3,l2,l1,l3] == Thesspsi33_x{0,N}z[k3,k1,l3,l2,l1]
            Thesspsi1 .= BoundaryTensorsHessPsi.Thesspsi11_x0z
            Thesspsi2 .= BoundaryTensorsHessPsi.Thesspsi22_0yz
            Thesspsi3 .= BoundaryTensorsHessPsi.Thesspsi33_x0z
            symerror_hesspsi11_x0z_xyswap = maximum(abs.(Thesspsi1 .- permutedims(Thesspsi2,[1,2,4,3,5])))
            symerror_hesspsi11_x0z_xzswap = maximum(abs.(Thesspsi1 .- permutedims(Thesspsi3,[2,1,5,4,3])))
            @test symerror_hesspsi11_x0z_xyswap < tolerance
            @test symerror_hesspsi11_x0z_xzswap < tolerance
            Thesspsi1 .= BoundaryTensorsHessPsi.Thesspsi11_xNz
            Thesspsi2 .= BoundaryTensorsHessPsi.Thesspsi22_Nyz
            Thesspsi3 .= BoundaryTensorsHessPsi.Thesspsi33_xNz
            symerror_hesspsi11_xNz_xyswap = maximum(abs.(Thesspsi1 .- permutedims(Thesspsi2,[1,2,4,3,5])))
            symerror_hesspsi11_xNz_xzswap = maximum(abs.(Thesspsi1 .- permutedims(Thesspsi3,[2,1,5,4,3])))
            @test symerror_hesspsi11_xNz_xyswap < tolerance
            @test symerror_hesspsi11_xNz_xzswap < tolerance

            # Thesspsi11_{0,N}yz[k2,k3,l1,l2,l3] == Thesspsi22_x{0,N}z[k2,k3,l2,l1,l3] == Thesspsi33_xy{0,N}[k3,k2,l3,l2,l1]
            Thesspsi1 .= BoundaryTensorsHessPsi.Thesspsi11_0yz
            Thesspsi2 .= BoundaryTensorsHessPsi.Thesspsi22_x0z
            Thesspsi3 .= BoundaryTensorsHessPsi.Thesspsi33_xy0
            symerror_hesspsi11_0yz_xyswap = maximum(abs.(Thesspsi1 .- permutedims(Thesspsi2,[1,2,4,3,5])))
            symerror_hesspsi11_0yz_xzswap = maximum(abs.(Thesspsi1 .- permutedims(Thesspsi3,[2,1,5,4,3])))
            @test symerror_hesspsi11_0yz_xyswap < tolerance
            @test symerror_hesspsi11_0yz_xzswap < tolerance
            Thesspsi1 .= BoundaryTensorsHessPsi.Thesspsi11_Nyz
            Thesspsi2 .= BoundaryTensorsHessPsi.Thesspsi22_xNz
            Thesspsi3 .= BoundaryTensorsHessPsi.Thesspsi33_xyN
            symerror_hesspsi11_Nyz_xyswap = maximum(abs.(Thesspsi1 .- permutedims(Thesspsi2,[1,2,4,3,5])))
            symerror_hesspsi11_Nyz_xzswap = maximum(abs.(Thesspsi1 .- permutedims(Thesspsi3,[2,1,5,4,3])))
            @test symerror_hesspsi11_Nyz_xyswap < tolerance
            @test symerror_hesspsi11_Nyz_xzswap < tolerance

            # Thesspsi12_xy{0,N}[k1,k2,l1,l2,l3] == Thesspsi21_xy{0,N}[k2,k1,l2,l1,l3] == Thesspsi32_{0,N}yz[k2,k1,l3,l2,l1]
            Thesspsi1 .= BoundaryTensorsHessPsi.Thesspsi12_xy0
            Thesspsi2 .= BoundaryTensorsHessPsi.Thesspsi21_xy0
            Thesspsi3 .= BoundaryTensorsHessPsi.Thesspsi32_0yz
            symerror_hesspsi12_xy0_xyswap = maximum(abs.(Thesspsi1 .- permutedims(Thesspsi2,[2,1,4,3,5])))
            symerror_hesspsi12_xy0_xzswap = maximum(abs.(Thesspsi1 .- permutedims(Thesspsi3,[2,1,5,4,3])))
            @test symerror_hesspsi12_xy0_xyswap < tolerance
            @test symerror_hesspsi12_xy0_xzswap < tolerance
            Thesspsi1 .= BoundaryTensorsHessPsi.Thesspsi12_xyN
            Thesspsi2 .= BoundaryTensorsHessPsi.Thesspsi21_xyN
            Thesspsi3 .= BoundaryTensorsHessPsi.Thesspsi32_Nyz
            symerror_hesspsi12_xyN_xyswap = maximum(abs.(Thesspsi1 .- permutedims(Thesspsi2,[2,1,4,3,5])))
            symerror_hesspsi12_xyN_xzswap = maximum(abs.(Thesspsi1 .- permutedims(Thesspsi3,[2,1,5,4,3])))
            @test symerror_hesspsi12_xyN_xyswap < tolerance
            @test symerror_hesspsi12_xyN_xzswap < tolerance

            # Thesspsi12_x{0,N}z[k1,k3,l1,l2,l3] == Thesspsi21_{0,N}yz[k1,k3,l2,l1,l3] == Thesspsi32_x{0,N}z[k3,k1,l3,l2,l1]
            Thesspsi1 .= BoundaryTensorsHessPsi.Thesspsi12_x0z
            Thesspsi2 .= BoundaryTensorsHessPsi.Thesspsi21_0yz
            Thesspsi3 .= BoundaryTensorsHessPsi.Thesspsi32_x0z
            symerror_hesspsi12_x0z_xyswap = maximum(abs.(Thesspsi1 .- permutedims(Thesspsi2,[1,2,4,3,5])))
            symerror_hesspsi12_x0z_xzswap = maximum(abs.(Thesspsi1 .- permutedims(Thesspsi3,[2,1,5,4,3])))
            @test symerror_hesspsi12_x0z_xyswap < tolerance
            @test symerror_hesspsi12_x0z_xzswap < tolerance
            Thesspsi1 .= BoundaryTensorsHessPsi.Thesspsi12_xNz
            Thesspsi2 .= BoundaryTensorsHessPsi.Thesspsi21_Nyz
            Thesspsi3 .= BoundaryTensorsHessPsi.Thesspsi32_xNz
            symerror_hesspsi12_xNz_xyswap = maximum(abs.(Thesspsi1 .- permutedims(Thesspsi2,[1,2,4,3,5])))
            symerror_hesspsi12_xNz_xzswap = maximum(abs.(Thesspsi1 .- permutedims(Thesspsi3,[2,1,5,4,3])))
            @test symerror_hesspsi12_xNz_xyswap < tolerance
            @test symerror_hesspsi12_xNz_xzswap < tolerance

            # Thesspsi12_{0,N}yz[k2,k3,l1,l2,l3] == Thesspsi21_x{0,N}z[k2,k3,l2,l1,l3] == Thesspsi32_xy{0,N}[k3,k2,l3,l2,l1]
            Thesspsi1 .= BoundaryTensorsHessPsi.Thesspsi12_0yz
            Thesspsi2 .= BoundaryTensorsHessPsi.Thesspsi21_x0z
            Thesspsi3 .= BoundaryTensorsHessPsi.Thesspsi32_xy0
            symerror_hesspsi12_0yz_xyswap = maximum(abs.(Thesspsi1 .- permutedims(Thesspsi2,[1,2,4,3,5])))
            symerror_hesspsi12_0yz_xzswap = maximum(abs.(Thesspsi1 .- permutedims(Thesspsi3,[2,1,5,4,3])))
            @test symerror_hesspsi12_0yz_xyswap < tolerance
            @test symerror_hesspsi12_0yz_xzswap < tolerance
            Thesspsi1 .= BoundaryTensorsHessPsi.Thesspsi12_Nyz
            Thesspsi2 .= BoundaryTensorsHessPsi.Thesspsi21_xNz
            Thesspsi3 .= BoundaryTensorsHessPsi.Thesspsi32_xyN
            symerror_hesspsi12_Nyz_xyswap = maximum(abs.(Thesspsi1 .- permutedims(Thesspsi2,[1,2,4,3,5])))
            symerror_hesspsi12_Nyz_xzswap = maximum(abs.(Thesspsi1 .- permutedims(Thesspsi3,[2,1,5,4,3])))
            @test symerror_hesspsi12_Nyz_xyswap < tolerance
            @test symerror_hesspsi12_Nyz_xzswap < tolerance

            # Thesspsi13_xy{0,N}[k1,k2,l1,l2,l3] == Thesspsi23_xy{0,N}[k2,k1,l2,l1,l3] == Thesspsi31_{0,N}yz[k2,k1,l3,l2,l1]
            Thesspsi1 .= BoundaryTensorsHessPsi.Thesspsi13_xy0
            Thesspsi2 .= BoundaryTensorsHessPsi.Thesspsi23_xy0
            Thesspsi3 .= BoundaryTensorsHessPsi.Thesspsi31_0yz
            symerror_hesspsi13_xy0_xyswap = maximum(abs.(Thesspsi1 .- permutedims(Thesspsi2,[2,1,4,3,5])))
            symerror_hesspsi13_xy0_xzswap = maximum(abs.(Thesspsi1 .- permutedims(Thesspsi3,[2,1,5,4,3])))
            @test symerror_hesspsi13_xy0_xyswap < tolerance
            @test symerror_hesspsi13_xy0_xzswap < tolerance
            Thesspsi1 .= BoundaryTensorsHessPsi.Thesspsi13_xyN
            Thesspsi2 .= BoundaryTensorsHessPsi.Thesspsi23_xyN
            Thesspsi3 .= BoundaryTensorsHessPsi.Thesspsi31_Nyz
            symerror_hesspsi13_xyN_xyswap = maximum(abs.(Thesspsi1 .- permutedims(Thesspsi2,[2,1,4,3,5])))
            symerror_hesspsi13_xyN_xzswap = maximum(abs.(Thesspsi1 .- permutedims(Thesspsi3,[2,1,5,4,3])))
            @test symerror_hesspsi13_xyN_xyswap < tolerance
            @test symerror_hesspsi13_xyN_xzswap < tolerance

            # Thesspsi13_x{0,N}z[k1,k3,l1,l2,l3] == Thesspsi23_{0,N}yz[k1,k3,l2,l1,l3] == Thesspsi31_x{0,N}z[k3,k1,l3,l2,l1]
            Thesspsi1 .= BoundaryTensorsHessPsi.Thesspsi13_x0z
            Thesspsi2 .= BoundaryTensorsHessPsi.Thesspsi23_0yz
            Thesspsi3 .= BoundaryTensorsHessPsi.Thesspsi31_x0z
            symerror_hesspsi13_x0z_xyswap = maximum(abs.(Thesspsi1 .- permutedims(Thesspsi2,[1,2,4,3,5])))
            symerror_hesspsi13_x0z_xzswap = maximum(abs.(Thesspsi1 .- permutedims(Thesspsi3,[2,1,5,4,3])))
            @test symerror_hesspsi13_x0z_xyswap < tolerance
            @test symerror_hesspsi13_x0z_xzswap < tolerance
            Thesspsi1 .= BoundaryTensorsHessPsi.Thesspsi13_xNz
            Thesspsi2 .= BoundaryTensorsHessPsi.Thesspsi23_Nyz
            Thesspsi3 .= BoundaryTensorsHessPsi.Thesspsi31_xNz
            symerror_hesspsi13_xNz_xyswap = maximum(abs.(Thesspsi1 .- permutedims(Thesspsi2,[1,2,4,3,5])))
            symerror_hesspsi13_xNz_xzswap = maximum(abs.(Thesspsi1 .- permutedims(Thesspsi3,[2,1,5,4,3])))
            @test symerror_hesspsi13_xNz_xyswap < tolerance
            @test symerror_hesspsi13_xNz_xzswap < tolerance

            # Thesspsi13_{0,N}yz[k2,k3,l1,l2,l3] == Thesspsi23_x{0,N}z[k2,k3,l2,l1,l3] == Thesspsi31_xy{0,N}[k3,k2,l3,l2,l1]
            Thesspsi1 .= BoundaryTensorsHessPsi.Thesspsi13_0yz
            Thesspsi2 .= BoundaryTensorsHessPsi.Thesspsi23_x0z
            Thesspsi3 .= BoundaryTensorsHessPsi.Thesspsi31_xy0
            symerror_hesspsi13_0yz_xyswap = maximum(abs.(Thesspsi1 .- permutedims(Thesspsi2,[1,2,4,3,5])))
            symerror_hesspsi13_0yz_xzswap = maximum(abs.(Thesspsi1 .- permutedims(Thesspsi3,[2,1,5,4,3])))
            @test symerror_hesspsi13_0yz_xyswap < tolerance
            @test symerror_hesspsi13_0yz_xzswap < tolerance
            Thesspsi1 .= BoundaryTensorsHessPsi.Thesspsi13_Nyz
            Thesspsi2 .= BoundaryTensorsHessPsi.Thesspsi23_xNz
            Thesspsi3 .= BoundaryTensorsHessPsi.Thesspsi31_xyN
            symerror_hesspsi13_Nyz_xyswap = maximum(abs.(Thesspsi1 .- permutedims(Thesspsi2,[1,2,4,3,5])))
            symerror_hesspsi13_Nyz_xzswap = maximum(abs.(Thesspsi1 .- permutedims(Thesspsi3,[2,1,5,4,3])))
            @test symerror_hesspsi13_Nyz_xyswap < tolerance
            @test symerror_hesspsi13_Nyz_xzswap < tolerance
        end

    end
end