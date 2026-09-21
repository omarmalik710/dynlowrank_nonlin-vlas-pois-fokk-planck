module InhomoDirichlet
    using ..LinearAlgebra
    using ..BSplineKit
    using ..mySplines
    using ..Structs
    using ..Trapz
    using ..TensorToolbox
    using ..TensorOperations
    using ..JLD

    struct BoundaryTensors3D_Rosbluth_Symm
        T_xy0::Array{Float64,5}
        T_xyN::Array{Float64,5}
    end

    struct BoundaryTensors3D_Rosbluth_NoSymm
        T_xy0::Array{Float64,5}
        T_xyN::Array{Float64,5}
        T_x0z::Array{Float64,5}
        T_xNz::Array{Float64,5}
        T_0yz::Array{Float64,5}
        T_Nyz::Array{Float64,5}
    end

    struct BoundaryTensors3D_GradPhi_Symm
        Tgradphi1_xy0::Array{Float64,5}
        Tgradphi1_xyN::Array{Float64,5}
        Tgradphi1_x0z::Array{Float64,5}
        Tgradphi1_xNz::Array{Float64,5}
        Tgradphi1_0yz::Array{Float64,5}
        Tgradphi1_Nyz::Array{Float64,5}
    end

    struct BoundaryTensors3D_GradPhi_NoSymm
        Tgradphi1_xy0::Array{Float64,5}
        Tgradphi1_xyN::Array{Float64,5}
        Tgradphi1_x0z::Array{Float64,5}
        Tgradphi1_xNz::Array{Float64,5}
        Tgradphi1_0yz::Array{Float64,5}
        Tgradphi1_Nyz::Array{Float64,5}
        Tgradphi2_xy0::Array{Float64,5}
        Tgradphi2_xyN::Array{Float64,5}
        Tgradphi2_x0z::Array{Float64,5}
        Tgradphi2_xNz::Array{Float64,5}
        Tgradphi2_0yz::Array{Float64,5}
        Tgradphi2_Nyz::Array{Float64,5}
        Tgradphi3_xy0::Array{Float64,5}
        Tgradphi3_xyN::Array{Float64,5}
        Tgradphi3_x0z::Array{Float64,5}
        Tgradphi3_xNz::Array{Float64,5}
        Tgradphi3_0yz::Array{Float64,5}
        Tgradphi3_Nyz::Array{Float64,5}
    end

    struct BoundaryTensors3D_HessPsi_Symm
        Thesspsi11_xy0::Array{Float64,5}
        Thesspsi11_xyN::Array{Float64,5}
        Thesspsi11_x0z::Array{Float64,5}
        Thesspsi11_xNz::Array{Float64,5}
        Thesspsi11_0yz::Array{Float64,5}
        Thesspsi11_Nyz::Array{Float64,5}
        Thesspsi12_xy0::Array{Float64,5}
        Thesspsi12_xyN::Array{Float64,5}
        Thesspsi12_x0z::Array{Float64,5}
        Thesspsi12_xNz::Array{Float64,5}
        Thesspsi12_0yz::Array{Float64,5}
        Thesspsi12_Nyz::Array{Float64,5}
        Thesspsi13_xy0::Array{Float64,5}
        Thesspsi13_xyN::Array{Float64,5}
        Thesspsi13_x0z::Array{Float64,5}
        Thesspsi13_xNz::Array{Float64,5}
        Thesspsi13_0yz::Array{Float64,5}
        Thesspsi13_Nyz::Array{Float64,5}
    end

    struct BoundaryTensors3D_HessPsi_NoSymm
        Thesspsi11_xy0::Array{Float64,5}; Thesspsi21_xy0::Array{Float64,5}; Thesspsi31_xy0::Array{Float64,5};
        Thesspsi11_xyN::Array{Float64,5}; Thesspsi21_xyN::Array{Float64,5}; Thesspsi31_xyN::Array{Float64,5};
        Thesspsi11_x0z::Array{Float64,5}; Thesspsi21_x0z::Array{Float64,5}; Thesspsi31_x0z::Array{Float64,5};
        Thesspsi11_xNz::Array{Float64,5}; Thesspsi21_xNz::Array{Float64,5}; Thesspsi31_xNz::Array{Float64,5};
        Thesspsi11_0yz::Array{Float64,5}; Thesspsi21_0yz::Array{Float64,5}; Thesspsi31_0yz::Array{Float64,5};
        Thesspsi11_Nyz::Array{Float64,5}; Thesspsi21_Nyz::Array{Float64,5}; Thesspsi31_Nyz::Array{Float64,5};
        Thesspsi12_xy0::Array{Float64,5}; Thesspsi22_xy0::Array{Float64,5}; Thesspsi32_xy0::Array{Float64,5};
        Thesspsi12_xyN::Array{Float64,5}; Thesspsi22_xyN::Array{Float64,5}; Thesspsi32_xyN::Array{Float64,5};
        Thesspsi12_x0z::Array{Float64,5}; Thesspsi22_x0z::Array{Float64,5}; Thesspsi32_x0z::Array{Float64,5};
        Thesspsi12_xNz::Array{Float64,5}; Thesspsi22_xNz::Array{Float64,5}; Thesspsi32_xNz::Array{Float64,5};
        Thesspsi12_0yz::Array{Float64,5}; Thesspsi22_0yz::Array{Float64,5}; Thesspsi32_0yz::Array{Float64,5};
        Thesspsi12_Nyz::Array{Float64,5}; Thesspsi22_Nyz::Array{Float64,5}; Thesspsi32_Nyz::Array{Float64,5};
        Thesspsi13_xy0::Array{Float64,5}; Thesspsi23_xy0::Array{Float64,5}; Thesspsi33_xy0::Array{Float64,5};
        Thesspsi13_xyN::Array{Float64,5}; Thesspsi23_xyN::Array{Float64,5}; Thesspsi33_xyN::Array{Float64,5};
        Thesspsi13_x0z::Array{Float64,5}; Thesspsi23_x0z::Array{Float64,5}; Thesspsi33_x0z::Array{Float64,5};
        Thesspsi13_xNz::Array{Float64,5}; Thesspsi23_xNz::Array{Float64,5}; Thesspsi33_xNz::Array{Float64,5};
        Thesspsi13_0yz::Array{Float64,5}; Thesspsi23_0yz::Array{Float64,5}; Thesspsi33_0yz::Array{Float64,5};
        Thesspsi13_Nyz::Array{Float64,5}; Thesspsi23_Nyz::Array{Float64,5}; Thesspsi33_Nyz::Array{Float64,5}
    end

    BoundaryTensors3D_Rosbluth = Union{BoundaryTensors3D_Rosbluth_Symm,BoundaryTensors3D_Rosbluth_NoSymm,Nothing}
    BoundaryTensors3D_GradPhi = Union{BoundaryTensors3D_GradPhi_Symm,BoundaryTensors3D_GradPhi_NoSymm,Nothing}
    BoundaryTensors3D_HessPsi = Union{BoundaryTensors3D_HessPsi_Symm,BoundaryTensors3D_HessPsi_NoSymm,Nothing}
    BoundaryTensors3D_RosbluthDerivs = Union{BoundaryTensors3D_GradPhi,BoundaryTensors3D_HessPsi}
    BoundaryTensors3D = Union{BoundaryTensors3D_Rosbluth,BoundaryTensors3D_RosbluthDerivs}

    function load_boundarytensors_rosbluth_symm(BSplines::mySplines.BSplines3D,loadpath::String,order::Int64,v_max::Float64)
        bsplines1 = BSplines.bsplines_comp1
        bsplines2 = BSplines.bsplines_comp2
        bsplines3 = BSplines.bsplines_comp3
        N1 = bsplines1.B.N
        N2 = bsplines2.B.N
        N3 = bsplines3.B.N

        Tphi_xy0 = load("$(loadpath)/Tphi_xy0_order$(order)_vmax$(v_max)_N$(N1)N$(N2)N$(N3).jld")["data"]
        Tphi_xyN = load("$(loadpath)/Tphi_xyN_order$(order)_vmax$(v_max)_N$(N1)N$(N2)N$(N3).jld")["data"]
        BoundTensorsPhi = BoundaryTensors3D_Rosbluth_Symm(Tphi_xy0,Tphi_xyN)

        Tpsi_xy0 = load("$(loadpath)/Tpsi_xy0_order$(order)_vmax$(v_max)_N$(N1)N$(N2)N$(N3).jld")["data"]
        Tpsi_xyN = load("$(loadpath)/Tpsi_xyN_order$(order)_vmax$(v_max)_N$(N1)N$(N2)N$(N3).jld")["data"]
        BoundTensorsPsi = BoundaryTensors3D_Rosbluth_Symm(Tpsi_xy0,Tpsi_xyN)

        return (BoundTensorsPhi,BoundTensorsPsi)
    end

    function load_boundarytensors_rosbluth(BSplines::mySplines.BSplines3D,loadpath::String,order::Int64,v_max::Float64)
        bsplines1 = BSplines.bsplines_comp1
        bsplines2 = BSplines.bsplines_comp2
        bsplines3 = BSplines.bsplines_comp3
        N1 = bsplines1.B.N
        N2 = bsplines2.B.N
        N3 = bsplines3.B.N

        Tphi_xy0 = load("$(loadpath)/Tphi_xy0_order$(order)_vmax$(v_max)_N$(N1)N$(N2)N$(N3).jld")["data"]
        Tphi_xyN = load("$(loadpath)/Tphi_xyN_order$(order)_vmax$(v_max)_N$(N1)N$(N2)N$(N3).jld")["data"]
        Tphi_x0z = load("$(loadpath)/Tphi_x0z_order$(order)_vmax$(v_max)_N$(N1)N$(N2)N$(N3).jld")["data"]
        Tphi_xNz = load("$(loadpath)/Tphi_xNz_order$(order)_vmax$(v_max)_N$(N1)N$(N2)N$(N3).jld")["data"]
        Tphi_0yz = load("$(loadpath)/Tphi_0yz_order$(order)_vmax$(v_max)_N$(N1)N$(N2)N$(N3).jld")["data"]
        Tphi_Nyz = load("$(loadpath)/Tphi_Nyz_order$(order)_vmax$(v_max)_N$(N1)N$(N2)N$(N3).jld")["data"]
        BoundTensorsPhi = BoundaryTensors3D_Rosbluth_NoSymm(Tphi_xy0,Tphi_xyN,Tphi_x0z,Tphi_xNz,Tphi_0yz,Tphi_Nyz)

        Tpsi_xy0 = load("$(loadpath)/Tpsi_xy0_order$(order)_vmax$(v_max)_N$(N1)N$(N2)N$(N3).jld")["data"]
        Tpsi_xyN = load("$(loadpath)/Tpsi_xyN_order$(order)_vmax$(v_max)_N$(N1)N$(N2)N$(N3).jld")["data"]
        Tpsi_x0z = load("$(loadpath)/Tpsi_x0z_order$(order)_vmax$(v_max)_N$(N1)N$(N2)N$(N3).jld")["data"]
        Tpsi_xNz = load("$(loadpath)/Tpsi_xNz_order$(order)_vmax$(v_max)_N$(N1)N$(N2)N$(N3).jld")["data"]
        Tpsi_0yz = load("$(loadpath)/Tpsi_0yz_order$(order)_vmax$(v_max)_N$(N1)N$(N2)N$(N3).jld")["data"]
        Tpsi_Nyz = load("$(loadpath)/Tpsi_Nyz_order$(order)_vmax$(v_max)_N$(N1)N$(N2)N$(N3).jld")["data"]
        BoundTensorsPsi = BoundaryTensors3D_Rosbluth_NoSymm(Tpsi_xy0,Tpsi_xyN,Tpsi_x0z,Tpsi_xNz,Tpsi_0yz,Tpsi_Nyz)

        return (BoundTensorsPhi,BoundTensorsPsi)
    end

    function load_boundarytensors_gradphi_symm(BSplines::mySplines.BSplines3D,loadpath::String,order::Int64,v_max::Float64)
        bsplines1 = BSplines.bsplines_comp1
        bsplines2 = BSplines.bsplines_comp2
        bsplines3 = BSplines.bsplines_comp3
        N1 = bsplines1.B.N
        N2 = bsplines2.B.N
        N3 = bsplines3.B.N

        Tgradphi1_xy0 = load("$(loadpath)/Tgradphi1_xy0_order$(order)_vmax$(v_max)_N$(N1)N$(N2)N$(N3).jld")["data"]
        Tgradphi1_xyN = load("$(loadpath)/Tgradphi1_xyN_order$(order)_vmax$(v_max)_N$(N1)N$(N2)N$(N3).jld")["data"]
        Tgradphi1_x0z = load("$(loadpath)/Tgradphi1_x0z_order$(order)_vmax$(v_max)_N$(N1)N$(N2)N$(N3).jld")["data"]
        Tgradphi1_xNz = load("$(loadpath)/Tgradphi1_xNz_order$(order)_vmax$(v_max)_N$(N1)N$(N2)N$(N3).jld")["data"]
        Tgradphi1_0yz = load("$(loadpath)/Tgradphi1_0yz_order$(order)_vmax$(v_max)_N$(N1)N$(N2)N$(N3).jld")["data"]
        Tgradphi1_Nyz = load("$(loadpath)/Tgradphi1_Nyz_order$(order)_vmax$(v_max)_N$(N1)N$(N2)N$(N3).jld")["data"]

        BoundTensorsGradPhi = BoundaryTensors3D_GradPhi_Symm(Tgradphi1_xy0,Tgradphi1_xyN,Tgradphi1_x0z,Tgradphi1_xNz,Tgradphi1_0yz,Tgradphi1_Nyz)
        return BoundTensorsGradPhi
    end

    function load_boundarytensors_gradphi(BSplines::mySplines.BSplines3D,loadpath::String,order::Int64,v_max::Float64)
        bsplines1 = BSplines.bsplines_comp1
        bsplines2 = BSplines.bsplines_comp2
        bsplines3 = BSplines.bsplines_comp3
        N1 = bsplines1.B.N
        N2 = bsplines2.B.N
        N3 = bsplines3.B.N

        Tgradphi1_xy0 = load("$(loadpath)/Tgradphi1_xy0_order$(order)_vmax$(v_max)_N$(N1)N$(N2)N$(N3).jld")["data"]
        Tgradphi1_xyN = load("$(loadpath)/Tgradphi1_xyN_order$(order)_vmax$(v_max)_N$(N1)N$(N2)N$(N3).jld")["data"]
        Tgradphi1_x0z = load("$(loadpath)/Tgradphi1_x0z_order$(order)_vmax$(v_max)_N$(N1)N$(N2)N$(N3).jld")["data"]
        Tgradphi1_xNz = load("$(loadpath)/Tgradphi1_xNz_order$(order)_vmax$(v_max)_N$(N1)N$(N2)N$(N3).jld")["data"]
        Tgradphi1_0yz = load("$(loadpath)/Tgradphi1_0yz_order$(order)_vmax$(v_max)_N$(N1)N$(N2)N$(N3).jld")["data"]
        Tgradphi1_Nyz = load("$(loadpath)/Tgradphi1_Nyz_order$(order)_vmax$(v_max)_N$(N1)N$(N2)N$(N3).jld")["data"]

        Tgradphi2_xy0 = load("$(loadpath)/Tgradphi2_xy0_order$(order)_vmax$(v_max)_N$(N1)N$(N2)N$(N3).jld")["data"]
        Tgradphi2_xyN = load("$(loadpath)/Tgradphi2_xyN_order$(order)_vmax$(v_max)_N$(N1)N$(N2)N$(N3).jld")["data"]
        Tgradphi2_x0z = load("$(loadpath)/Tgradphi2_x0z_order$(order)_vmax$(v_max)_N$(N1)N$(N2)N$(N3).jld")["data"]
        Tgradphi2_xNz = load("$(loadpath)/Tgradphi2_xNz_order$(order)_vmax$(v_max)_N$(N1)N$(N2)N$(N3).jld")["data"]
        Tgradphi2_0yz = load("$(loadpath)/Tgradphi2_0yz_order$(order)_vmax$(v_max)_N$(N1)N$(N2)N$(N3).jld")["data"]
        Tgradphi2_Nyz = load("$(loadpath)/Tgradphi2_Nyz_order$(order)_vmax$(v_max)_N$(N1)N$(N2)N$(N3).jld")["data"]

        Tgradphi3_xy0 = load("$(loadpath)/Tgradphi3_xy0_order$(order)_vmax$(v_max)_N$(N1)N$(N2)N$(N3).jld")["data"]
        Tgradphi3_xyN = load("$(loadpath)/Tgradphi3_xyN_order$(order)_vmax$(v_max)_N$(N1)N$(N2)N$(N3).jld")["data"]
        Tgradphi3_x0z = load("$(loadpath)/Tgradphi3_x0z_order$(order)_vmax$(v_max)_N$(N1)N$(N2)N$(N3).jld")["data"]
        Tgradphi3_xNz = load("$(loadpath)/Tgradphi3_xNz_order$(order)_vmax$(v_max)_N$(N1)N$(N2)N$(N3).jld")["data"]
        Tgradphi3_0yz = load("$(loadpath)/Tgradphi3_0yz_order$(order)_vmax$(v_max)_N$(N1)N$(N2)N$(N3).jld")["data"]
        Tgradphi3_Nyz = load("$(loadpath)/Tgradphi3_Nyz_order$(order)_vmax$(v_max)_N$(N1)N$(N2)N$(N3).jld")["data"]

        BoundTensorsGradPhi = BoundaryTensors3D_GradPhi_NoSymm(Tgradphi1_xy0,Tgradphi1_xyN,Tgradphi1_x0z,Tgradphi1_xNz,Tgradphi1_0yz,Tgradphi1_Nyz,
                                                               Tgradphi2_xy0,Tgradphi2_xyN,Tgradphi2_x0z,Tgradphi2_xNz,Tgradphi2_0yz,Tgradphi2_Nyz,
                                                               Tgradphi3_xy0,Tgradphi3_xyN,Tgradphi3_x0z,Tgradphi3_xNz,Tgradphi3_0yz,Tgradphi3_Nyz)
        return BoundTensorsGradPhi
    end

    function load_boundarytensors_hesspsi_symm(BSplines::mySplines.BSplines3D,loadpath::String,order::Int64,v_max::Float64)
        bsplines1 = BSplines.bsplines_comp1
        bsplines2 = BSplines.bsplines_comp2
        bsplines3 = BSplines.bsplines_comp3
        N1 = bsplines1.B.N
        N2 = bsplines2.B.N
        N3 = bsplines3.B.N

        # HessPsi_{1,j}, j = 1,2,3
        Thesspsi11_xy0 = load("$(loadpath)/Thesspsi11_xy0_order$(order)_vmax$(v_max)_N$(N1)N$(N2)N$(N3).jld")["data"]
        Thesspsi11_xyN = load("$(loadpath)/Thesspsi11_xyN_order$(order)_vmax$(v_max)_N$(N1)N$(N2)N$(N3).jld")["data"]
        Thesspsi11_x0z = load("$(loadpath)/Thesspsi11_x0z_order$(order)_vmax$(v_max)_N$(N1)N$(N2)N$(N3).jld")["data"]
        Thesspsi11_xNz = load("$(loadpath)/Thesspsi11_xNz_order$(order)_vmax$(v_max)_N$(N1)N$(N2)N$(N3).jld")["data"]
        Thesspsi11_0yz = load("$(loadpath)/Thesspsi11_0yz_order$(order)_vmax$(v_max)_N$(N1)N$(N2)N$(N3).jld")["data"]
        Thesspsi11_Nyz = load("$(loadpath)/Thesspsi11_Nyz_order$(order)_vmax$(v_max)_N$(N1)N$(N2)N$(N3).jld")["data"]

        Thesspsi12_xy0 = load("$(loadpath)/Thesspsi12_xy0_order$(order)_vmax$(v_max)_N$(N1)N$(N2)N$(N3).jld")["data"]
        Thesspsi12_xyN = load("$(loadpath)/Thesspsi12_xyN_order$(order)_vmax$(v_max)_N$(N1)N$(N2)N$(N3).jld")["data"]
        Thesspsi12_x0z = load("$(loadpath)/Thesspsi12_x0z_order$(order)_vmax$(v_max)_N$(N1)N$(N2)N$(N3).jld")["data"]
        Thesspsi12_xNz = load("$(loadpath)/Thesspsi12_xNz_order$(order)_vmax$(v_max)_N$(N1)N$(N2)N$(N3).jld")["data"]
        Thesspsi12_0yz = load("$(loadpath)/Thesspsi12_0yz_order$(order)_vmax$(v_max)_N$(N1)N$(N2)N$(N3).jld")["data"]
        Thesspsi12_Nyz = load("$(loadpath)/Thesspsi12_Nyz_order$(order)_vmax$(v_max)_N$(N1)N$(N2)N$(N3).jld")["data"]

        Thesspsi13_xy0 = load("$(loadpath)/Thesspsi13_xy0_order$(order)_vmax$(v_max)_N$(N1)N$(N2)N$(N3).jld")["data"]
        Thesspsi13_xyN = load("$(loadpath)/Thesspsi13_xyN_order$(order)_vmax$(v_max)_N$(N1)N$(N2)N$(N3).jld")["data"]
        Thesspsi13_x0z = load("$(loadpath)/Thesspsi13_x0z_order$(order)_vmax$(v_max)_N$(N1)N$(N2)N$(N3).jld")["data"]
        Thesspsi13_xNz = load("$(loadpath)/Thesspsi13_xNz_order$(order)_vmax$(v_max)_N$(N1)N$(N2)N$(N3).jld")["data"]
        Thesspsi13_0yz = load("$(loadpath)/Thesspsi13_0yz_order$(order)_vmax$(v_max)_N$(N1)N$(N2)N$(N3).jld")["data"]
        Thesspsi13_Nyz = load("$(loadpath)/Thesspsi13_Nyz_order$(order)_vmax$(v_max)_N$(N1)N$(N2)N$(N3).jld")["data"]

        BoundTensorsHessPsi = BoundaryTensors3D_HessPsi_Symm(Thesspsi11_xy0,Thesspsi11_xyN,Thesspsi11_x0z,Thesspsi11_xNz,Thesspsi11_0yz,Thesspsi11_Nyz,
                                                             Thesspsi12_xy0,Thesspsi12_xyN,Thesspsi12_x0z,Thesspsi12_xNz,Thesspsi12_0yz,Thesspsi12_Nyz,
                                                             Thesspsi13_xy0,Thesspsi13_xyN,Thesspsi13_x0z,Thesspsi13_xNz,Thesspsi13_0yz,Thesspsi13_Nyz)
        return BoundTensorsHessPsi
    end

    function load_boundarytensors_hesspsi(BSplines::mySplines.BSplines3D,loadpath::String,order::Int64,v_max::Float64)
        bsplines1 = BSplines.bsplines_comp1
        bsplines2 = BSplines.bsplines_comp2
        bsplines3 = BSplines.bsplines_comp3
        N1 = bsplines1.B.N
        N2 = bsplines2.B.N
        N3 = bsplines3.B.N

        # HessPsi_{1,j}, j = 1,2,3
        Thesspsi11_xy0 = load("$(loadpath)/Thesspsi11_xy0_order$(order)_vmax$(v_max)_N$(N1)N$(N2)N$(N3).jld")["data"]
        Thesspsi11_xyN = load("$(loadpath)/Thesspsi11_xyN_order$(order)_vmax$(v_max)_N$(N1)N$(N2)N$(N3).jld")["data"]
        Thesspsi11_x0z = load("$(loadpath)/Thesspsi11_x0z_order$(order)_vmax$(v_max)_N$(N1)N$(N2)N$(N3).jld")["data"]
        Thesspsi11_xNz = load("$(loadpath)/Thesspsi11_xNz_order$(order)_vmax$(v_max)_N$(N1)N$(N2)N$(N3).jld")["data"]
        Thesspsi11_0yz = load("$(loadpath)/Thesspsi11_0yz_order$(order)_vmax$(v_max)_N$(N1)N$(N2)N$(N3).jld")["data"]
        Thesspsi11_Nyz = load("$(loadpath)/Thesspsi11_Nyz_order$(order)_vmax$(v_max)_N$(N1)N$(N2)N$(N3).jld")["data"]

        Thesspsi12_xy0 = load("$(loadpath)/Thesspsi12_xy0_order$(order)_vmax$(v_max)_N$(N1)N$(N2)N$(N3).jld")["data"]
        Thesspsi12_xyN = load("$(loadpath)/Thesspsi12_xyN_order$(order)_vmax$(v_max)_N$(N1)N$(N2)N$(N3).jld")["data"]
        Thesspsi12_x0z = load("$(loadpath)/Thesspsi12_x0z_order$(order)_vmax$(v_max)_N$(N1)N$(N2)N$(N3).jld")["data"]
        Thesspsi12_xNz = load("$(loadpath)/Thesspsi12_xNz_order$(order)_vmax$(v_max)_N$(N1)N$(N2)N$(N3).jld")["data"]
        Thesspsi12_0yz = load("$(loadpath)/Thesspsi12_0yz_order$(order)_vmax$(v_max)_N$(N1)N$(N2)N$(N3).jld")["data"]
        Thesspsi12_Nyz = load("$(loadpath)/Thesspsi12_Nyz_order$(order)_vmax$(v_max)_N$(N1)N$(N2)N$(N3).jld")["data"]

        Thesspsi13_xy0 = load("$(loadpath)/Thesspsi13_xy0_order$(order)_vmax$(v_max)_N$(N1)N$(N2)N$(N3).jld")["data"]
        Thesspsi13_xyN = load("$(loadpath)/Thesspsi13_xyN_order$(order)_vmax$(v_max)_N$(N1)N$(N2)N$(N3).jld")["data"]
        Thesspsi13_x0z = load("$(loadpath)/Thesspsi13_x0z_order$(order)_vmax$(v_max)_N$(N1)N$(N2)N$(N3).jld")["data"]
        Thesspsi13_xNz = load("$(loadpath)/Thesspsi13_xNz_order$(order)_vmax$(v_max)_N$(N1)N$(N2)N$(N3).jld")["data"]
        Thesspsi13_0yz = load("$(loadpath)/Thesspsi13_0yz_order$(order)_vmax$(v_max)_N$(N1)N$(N2)N$(N3).jld")["data"]
        Thesspsi13_Nyz = load("$(loadpath)/Thesspsi13_Nyz_order$(order)_vmax$(v_max)_N$(N1)N$(N2)N$(N3).jld")["data"]

        # HessPsi_{2,j}, j = 1,2,3
        Thesspsi21_xy0 = load("$(loadpath)/Thesspsi21_xy0_order$(order)_vmax$(v_max)_N$(N1)N$(N2)N$(N3).jld")["data"]
        Thesspsi21_xyN = load("$(loadpath)/Thesspsi21_xyN_order$(order)_vmax$(v_max)_N$(N1)N$(N2)N$(N3).jld")["data"]
        Thesspsi21_x0z = load("$(loadpath)/Thesspsi21_x0z_order$(order)_vmax$(v_max)_N$(N1)N$(N2)N$(N3).jld")["data"]
        Thesspsi21_xNz = load("$(loadpath)/Thesspsi21_xNz_order$(order)_vmax$(v_max)_N$(N1)N$(N2)N$(N3).jld")["data"]
        Thesspsi21_0yz = load("$(loadpath)/Thesspsi21_0yz_order$(order)_vmax$(v_max)_N$(N1)N$(N2)N$(N3).jld")["data"]
        Thesspsi21_Nyz = load("$(loadpath)/Thesspsi21_Nyz_order$(order)_vmax$(v_max)_N$(N1)N$(N2)N$(N3).jld")["data"]

        Thesspsi22_xy0 = load("$(loadpath)/Thesspsi22_xy0_order$(order)_vmax$(v_max)_N$(N1)N$(N2)N$(N3).jld")["data"]
        Thesspsi22_xyN = load("$(loadpath)/Thesspsi22_xyN_order$(order)_vmax$(v_max)_N$(N1)N$(N2)N$(N3).jld")["data"]
        Thesspsi22_x0z = load("$(loadpath)/Thesspsi22_x0z_order$(order)_vmax$(v_max)_N$(N1)N$(N2)N$(N3).jld")["data"]
        Thesspsi22_xNz = load("$(loadpath)/Thesspsi22_xNz_order$(order)_vmax$(v_max)_N$(N1)N$(N2)N$(N3).jld")["data"]
        Thesspsi22_0yz = load("$(loadpath)/Thesspsi22_0yz_order$(order)_vmax$(v_max)_N$(N1)N$(N2)N$(N3).jld")["data"]
        Thesspsi22_Nyz = load("$(loadpath)/Thesspsi22_Nyz_order$(order)_vmax$(v_max)_N$(N1)N$(N2)N$(N3).jld")["data"]

        Thesspsi23_xy0 = load("$(loadpath)/Thesspsi23_xy0_order$(order)_vmax$(v_max)_N$(N1)N$(N2)N$(N3).jld")["data"]
        Thesspsi23_xyN = load("$(loadpath)/Thesspsi23_xyN_order$(order)_vmax$(v_max)_N$(N1)N$(N2)N$(N3).jld")["data"]
        Thesspsi23_x0z = load("$(loadpath)/Thesspsi23_x0z_order$(order)_vmax$(v_max)_N$(N1)N$(N2)N$(N3).jld")["data"]
        Thesspsi23_xNz = load("$(loadpath)/Thesspsi23_xNz_order$(order)_vmax$(v_max)_N$(N1)N$(N2)N$(N3).jld")["data"]
        Thesspsi23_0yz = load("$(loadpath)/Thesspsi23_0yz_order$(order)_vmax$(v_max)_N$(N1)N$(N2)N$(N3).jld")["data"]
        Thesspsi23_Nyz = load("$(loadpath)/Thesspsi23_Nyz_order$(order)_vmax$(v_max)_N$(N1)N$(N2)N$(N3).jld")["data"]

        # HessPsi_{3,j}, j = 1,2,3
        Thesspsi31_xy0 = load("$(loadpath)/Thesspsi31_xy0_order$(order)_vmax$(v_max)_N$(N1)N$(N2)N$(N3).jld")["data"]
        Thesspsi31_xyN = load("$(loadpath)/Thesspsi31_xyN_order$(order)_vmax$(v_max)_N$(N1)N$(N2)N$(N3).jld")["data"]
        Thesspsi31_x0z = load("$(loadpath)/Thesspsi31_x0z_order$(order)_vmax$(v_max)_N$(N1)N$(N2)N$(N3).jld")["data"]
        Thesspsi31_xNz = load("$(loadpath)/Thesspsi31_xNz_order$(order)_vmax$(v_max)_N$(N1)N$(N2)N$(N3).jld")["data"]
        Thesspsi31_0yz = load("$(loadpath)/Thesspsi31_0yz_order$(order)_vmax$(v_max)_N$(N1)N$(N2)N$(N3).jld")["data"]
        Thesspsi31_Nyz = load("$(loadpath)/Thesspsi31_Nyz_order$(order)_vmax$(v_max)_N$(N1)N$(N2)N$(N3).jld")["data"]

        Thesspsi32_xy0 = load("$(loadpath)/Thesspsi32_xy0_order$(order)_vmax$(v_max)_N$(N1)N$(N2)N$(N3).jld")["data"]
        Thesspsi32_xyN = load("$(loadpath)/Thesspsi32_xyN_order$(order)_vmax$(v_max)_N$(N1)N$(N2)N$(N3).jld")["data"]
        Thesspsi32_x0z = load("$(loadpath)/Thesspsi32_x0z_order$(order)_vmax$(v_max)_N$(N1)N$(N2)N$(N3).jld")["data"]
        Thesspsi32_xNz = load("$(loadpath)/Thesspsi32_xNz_order$(order)_vmax$(v_max)_N$(N1)N$(N2)N$(N3).jld")["data"]
        Thesspsi32_0yz = load("$(loadpath)/Thesspsi32_0yz_order$(order)_vmax$(v_max)_N$(N1)N$(N2)N$(N3).jld")["data"]
        Thesspsi32_Nyz = load("$(loadpath)/Thesspsi32_Nyz_order$(order)_vmax$(v_max)_N$(N1)N$(N2)N$(N3).jld")["data"]

        Thesspsi33_xy0 = load("$(loadpath)/Thesspsi33_xy0_order$(order)_vmax$(v_max)_N$(N1)N$(N2)N$(N3).jld")["data"]
        Thesspsi33_xyN = load("$(loadpath)/Thesspsi33_xyN_order$(order)_vmax$(v_max)_N$(N1)N$(N2)N$(N3).jld")["data"]
        Thesspsi33_x0z = load("$(loadpath)/Thesspsi33_x0z_order$(order)_vmax$(v_max)_N$(N1)N$(N2)N$(N3).jld")["data"]
        Thesspsi33_xNz = load("$(loadpath)/Thesspsi33_xNz_order$(order)_vmax$(v_max)_N$(N1)N$(N2)N$(N3).jld")["data"]
        Thesspsi33_0yz = load("$(loadpath)/Thesspsi33_0yz_order$(order)_vmax$(v_max)_N$(N1)N$(N2)N$(N3).jld")["data"]
        Thesspsi33_Nyz = load("$(loadpath)/Thesspsi33_Nyz_order$(order)_vmax$(v_max)_N$(N1)N$(N2)N$(N3).jld")["data"]

        BoundTensorsHessPsi = BoundaryTensors3D_HessPsi_NoSymm(Thesspsi11_xy0, Thesspsi21_xy0, Thesspsi31_xy0,
                                                               Thesspsi11_xyN, Thesspsi21_xyN, Thesspsi31_xyN,
                                                               Thesspsi11_x0z, Thesspsi21_x0z, Thesspsi31_x0z,
                                                               Thesspsi11_xNz, Thesspsi21_xNz, Thesspsi31_xNz,
                                                               Thesspsi11_0yz, Thesspsi21_0yz, Thesspsi31_0yz,
                                                               Thesspsi11_Nyz, Thesspsi21_Nyz, Thesspsi31_Nyz,
                                                               Thesspsi12_xy0, Thesspsi22_xy0, Thesspsi32_xy0,
                                                               Thesspsi12_xyN, Thesspsi22_xyN, Thesspsi32_xyN,
                                                               Thesspsi12_x0z, Thesspsi22_x0z, Thesspsi32_x0z,
                                                               Thesspsi12_xNz, Thesspsi22_xNz, Thesspsi32_xNz,
                                                               Thesspsi12_0yz, Thesspsi22_0yz, Thesspsi32_0yz,
                                                               Thesspsi12_Nyz, Thesspsi22_Nyz, Thesspsi32_Nyz,
                                                               Thesspsi13_xy0, Thesspsi23_xy0, Thesspsi33_xy0,
                                                               Thesspsi13_xyN, Thesspsi23_xyN, Thesspsi33_xyN,
                                                               Thesspsi13_x0z, Thesspsi23_x0z, Thesspsi33_x0z,
                                                               Thesspsi13_xNz, Thesspsi23_xNz, Thesspsi33_xNz,
                                                               Thesspsi13_0yz, Thesspsi23_0yz, Thesspsi33_0yz,
                                                               Thesspsi13_Nyz, Thesspsi23_Nyz, Thesspsi33_Nyz)
        return BoundTensorsHessPsi
    end

    function compute_boundcoefs!(outcoefs::AbstractArray{Float64,4},incoefs::AbstractArray{Float64,4},BoundTensors::InhomoDirichlet.BoundaryTensors3D_Rosbluth_NoSymm,GalerkinMatrices::mySplines.GalerkinMatrices3D,factor::Float64)

        T_xy0 = BoundTensors.T_xy0
        T_xyN = BoundTensors.T_xyN
        T_x0z = BoundTensors.T_x0z
        T_xNz = BoundTensors.T_xNz
        T_0yz = BoundTensors.T_0yz
        T_Nyz = BoundTensors.T_Nyz
        Mx = GalerkinMatrices.Mcomp1_00
        My = GalerkinMatrices.Mcomp2_00
        Mz = GalerkinMatrices.Mcomp3_00

        TensorOperations.@tensor begin
            b_xy0[n1,n2,i] := T_xy0[n1,n2,k1,k2,k3] * incoefs[k1,k2,k3,i]
            b_xyN[n1,n2,i] := T_xyN[n1,n2,k1,k2,k3] * incoefs[k1,k2,k3,i]
            b_x0z[n1,n2,i] := T_x0z[n1,n2,k1,k2,k3] * incoefs[k1,k2,k3,i]
            b_xNz[n1,n2,i] := T_xNz[n1,n2,k1,k2,k3] * incoefs[k1,k2,k3,i]
            b_0yz[n1,n2,i] := T_0yz[n1,n2,k1,k2,k3] * incoefs[k1,k2,k3,i]
            b_Nyz[n1,n2,i] := T_Nyz[n1,n2,k1,k2,k3] * incoefs[k1,k2,k3,i]
        end

        outcoefs_xy0 = factor*mySplines.sptdm(b_xy0,Mx,My)
        outcoefs_xyN = factor*mySplines.sptdm(b_xyN,Mx,My)
        outcoefs_x0z = factor*mySplines.sptdm(b_x0z,Mx,Mz)
        outcoefs_xNz = factor*mySplines.sptdm(b_xNz,Mx,Mz)
        outcoefs_0yz = factor*mySplines.sptdm(b_0yz,My,Mz)
        outcoefs_Nyz = factor*mySplines.sptdm(b_Nyz,My,Mz)

        boundcoefs = (outcoefs_xy0,outcoefs_xyN,outcoefs_x0z,outcoefs_xNz,outcoefs_0yz,outcoefs_Nyz) 
        assign_boundcoefs!(outcoefs,boundcoefs)
    end

    function compute_boundcoefs!(outcoefs::AbstractArray{Float64,4},incoefs::AbstractArray{Float64,4},BoundTensors::InhomoDirichlet.BoundaryTensors3D_Rosbluth_Symm,GalerkinMatrices::mySplines.GalerkinMatrices3D,factor::Float64)

        T_xy0 = BoundTensors.T_xy0
        T_xyN = BoundTensors.T_xyN
        T_x0z = PermutedDimsArray(T_xy0,[1,2,3,5,4])
        T_xNz = PermutedDimsArray(T_xyN,[1,2,3,5,4])
        T_0yz = PermutedDimsArray(T_xy0,[2,1,5,4,3])
        T_Nyz = PermutedDimsArray(T_xyN,[2,1,5,4,3])

        Mx = GalerkinMatrices.Mcomp1_00
        My = GalerkinMatrices.Mcomp2_00
        Mz = GalerkinMatrices.Mcomp3_00

        TensorOperations.@tensor begin
            b_xy0[n1,n2,i] := T_xy0[n1,n2,k1,k2,k3] * incoefs[k1,k2,k3,i]
            b_xyN[n1,n2,i] := T_xyN[n1,n2,k1,k2,k3] * incoefs[k1,k2,k3,i]
            b_x0z[n1,n2,i] := T_x0z[n1,n2,k1,k2,k3] * incoefs[k1,k2,k3,i]
            b_xNz[n1,n2,i] := T_xNz[n1,n2,k1,k2,k3] * incoefs[k1,k2,k3,i]
            b_0yz[n1,n2,i] := T_0yz[n1,n2,k1,k2,k3] * incoefs[k1,k2,k3,i]
            b_Nyz[n1,n2,i] := T_Nyz[n1,n2,k1,k2,k3] * incoefs[k1,k2,k3,i]
        end

        outcoefs_xy0 = factor*mySplines.sptdm(b_xy0,Mx,My)
        outcoefs_xyN = factor*mySplines.sptdm(b_xyN,Mx,My)
        outcoefs_x0z = factor*mySplines.sptdm(b_x0z,Mx,Mz)
        outcoefs_xNz = factor*mySplines.sptdm(b_xNz,Mx,Mz)
        outcoefs_0yz = factor*mySplines.sptdm(b_0yz,My,Mz)
        outcoefs_Nyz = factor*mySplines.sptdm(b_Nyz,My,Mz)

        boundcoefs = (outcoefs_xy0,outcoefs_xyN,outcoefs_x0z,outcoefs_xNz,outcoefs_0yz,outcoefs_Nyz)
        assign_boundcoefs!(outcoefs,boundcoefs)
    end

    function compute_boundcoefs!(GradOutCoefs::Structs.GradPhiCoefs,incoefs::AbstractArray{Float64,4},BoundTensorsGradPhi::InhomoDirichlet.BoundaryTensors3D_GradPhi_NoSymm,GalerkinMatrices::mySplines.GalerkinMatrices3D,factor::Float64)

        Tgradphi1_xy0 = BoundTensorsGradPhi.Tgradphi1_xy0;  Tgradphi2_xy0 = BoundTensorsGradPhi.Tgradphi2_xy0;  Tgradphi3_xy0 = BoundTensorsGradPhi.Tgradphi3_xy0;
        Tgradphi1_xyN = BoundTensorsGradPhi.Tgradphi1_xyN;  Tgradphi2_xyN = BoundTensorsGradPhi.Tgradphi2_xyN;  Tgradphi3_xyN = BoundTensorsGradPhi.Tgradphi3_xyN;
        Tgradphi1_x0z = BoundTensorsGradPhi.Tgradphi1_x0z;  Tgradphi2_x0z = BoundTensorsGradPhi.Tgradphi2_x0z;  Tgradphi3_x0z = BoundTensorsGradPhi.Tgradphi3_x0z;
        Tgradphi1_xNz = BoundTensorsGradPhi.Tgradphi1_xNz;  Tgradphi2_xNz = BoundTensorsGradPhi.Tgradphi2_xNz;  Tgradphi3_xNz = BoundTensorsGradPhi.Tgradphi3_xNz;
        Tgradphi1_0yz = BoundTensorsGradPhi.Tgradphi1_0yz;  Tgradphi2_0yz = BoundTensorsGradPhi.Tgradphi2_0yz;  Tgradphi3_0yz = BoundTensorsGradPhi.Tgradphi3_0yz;
        Tgradphi1_Nyz = BoundTensorsGradPhi.Tgradphi1_Nyz;  Tgradphi2_Nyz = BoundTensorsGradPhi.Tgradphi2_Nyz;  Tgradphi3_Nyz = BoundTensorsGradPhi.Tgradphi3_Nyz;

        Mx = GalerkinMatrices.Mcomp1_00
        My = GalerkinMatrices.Mcomp2_00
        Mz = GalerkinMatrices.Mcomp3_00

        TensorOperations.@tensor begin
            bgradphi1_xy0[n1,n2,i] := Tgradphi1_xy0[n1,n2,k1,k2,k3] * incoefs[k1,k2,k3,i]
            bgradphi1_xyN[n1,n2,i] := Tgradphi1_xyN[n1,n2,k1,k2,k3] * incoefs[k1,k2,k3,i]
            bgradphi1_x0z[n1,n2,i] := Tgradphi1_x0z[n1,n2,k1,k2,k3] * incoefs[k1,k2,k3,i]
            bgradphi1_xNz[n1,n2,i] := Tgradphi1_xNz[n1,n2,k1,k2,k3] * incoefs[k1,k2,k3,i]
            bgradphi1_0yz[n1,n2,i] := Tgradphi1_0yz[n1,n2,k1,k2,k3] * incoefs[k1,k2,k3,i]
            bgradphi1_Nyz[n1,n2,i] := Tgradphi1_Nyz[n1,n2,k1,k2,k3] * incoefs[k1,k2,k3,i]

            bgradphi2_xy0[n1,n2,i] := Tgradphi2_xy0[n1,n2,k1,k2,k3] * incoefs[k1,k2,k3,i]
            bgradphi2_xyN[n1,n2,i] := Tgradphi2_xyN[n1,n2,k1,k2,k3] * incoefs[k1,k2,k3,i]
            bgradphi2_x0z[n1,n2,i] := Tgradphi2_x0z[n1,n2,k1,k2,k3] * incoefs[k1,k2,k3,i]
            bgradphi2_xNz[n1,n2,i] := Tgradphi2_xNz[n1,n2,k1,k2,k3] * incoefs[k1,k2,k3,i]
            bgradphi2_0yz[n1,n2,i] := Tgradphi2_0yz[n1,n2,k1,k2,k3] * incoefs[k1,k2,k3,i]
            bgradphi2_Nyz[n1,n2,i] := Tgradphi2_Nyz[n1,n2,k1,k2,k3] * incoefs[k1,k2,k3,i]

            bgradphi3_xy0[n1,n2,i] := Tgradphi3_xy0[n1,n2,k1,k2,k3] * incoefs[k1,k2,k3,i]
            bgradphi3_xyN[n1,n2,i] := Tgradphi3_xyN[n1,n2,k1,k2,k3] * incoefs[k1,k2,k3,i]
            bgradphi3_x0z[n1,n2,i] := Tgradphi3_x0z[n1,n2,k1,k2,k3] * incoefs[k1,k2,k3,i]
            bgradphi3_xNz[n1,n2,i] := Tgradphi3_xNz[n1,n2,k1,k2,k3] * incoefs[k1,k2,k3,i]
            bgradphi3_0yz[n1,n2,i] := Tgradphi3_0yz[n1,n2,k1,k2,k3] * incoefs[k1,k2,k3,i]
            bgradphi3_Nyz[n1,n2,i] := Tgradphi3_Nyz[n1,n2,k1,k2,k3] * incoefs[k1,k2,k3,i]
        end

        out1coefs_xy0 = factor*mySplines.sptdm(bgradphi1_xy0,Mx,My)
        out1coefs_xyN = factor*mySplines.sptdm(bgradphi1_xyN,Mx,My)
        out1coefs_x0z = factor*mySplines.sptdm(bgradphi1_x0z,Mx,Mz)
        out1coefs_xNz = factor*mySplines.sptdm(bgradphi1_xNz,Mx,Mz)
        out1coefs_0yz = factor*mySplines.sptdm(bgradphi1_0yz,My,Mz)
        out1coefs_Nyz = factor*mySplines.sptdm(bgradphi1_Nyz,My,Mz)

        out2coefs_xy0 = factor*mySplines.sptdm(bgradphi2_xy0,Mx,My)
        out2coefs_xyN = factor*mySplines.sptdm(bgradphi2_xyN,Mx,My)
        out2coefs_x0z = factor*mySplines.sptdm(bgradphi2_x0z,Mx,Mz)
        out2coefs_xNz = factor*mySplines.sptdm(bgradphi2_xNz,Mx,Mz)
        out2coefs_0yz = factor*mySplines.sptdm(bgradphi2_0yz,My,Mz)
        out2coefs_Nyz = factor*mySplines.sptdm(bgradphi2_Nyz,My,Mz)

        out3coefs_xy0 = factor*mySplines.sptdm(bgradphi3_xy0,Mx,My)
        out3coefs_xyN = factor*mySplines.sptdm(bgradphi3_xyN,Mx,My)
        out3coefs_x0z = factor*mySplines.sptdm(bgradphi3_x0z,Mx,Mz)
        out3coefs_xNz = factor*mySplines.sptdm(bgradphi3_xNz,Mx,Mz)
        out3coefs_0yz = factor*mySplines.sptdm(bgradphi3_0yz,My,Mz)
        out3coefs_Nyz = factor*mySplines.sptdm(bgradphi3_Nyz,My,Mz)

        boundcoefs1 = (out1coefs_xy0,out1coefs_xyN,out1coefs_x0z,out1coefs_xNz,out1coefs_0yz,out1coefs_Nyz) 
        boundcoefs2 = (out2coefs_xy0,out2coefs_xyN,out2coefs_x0z,out2coefs_xNz,out2coefs_0yz,out2coefs_Nyz) 
        boundcoefs3 = (out3coefs_xy0,out3coefs_xyN,out3coefs_x0z,out3coefs_xNz,out3coefs_0yz,out3coefs_Nyz) 
        assign_boundcoefs!(GradOutCoefs.gradphi1coefs,boundcoefs1)
        assign_boundcoefs!(GradOutCoefs.gradphi2coefs,boundcoefs2)
        assign_boundcoefs!(GradOutCoefs.gradphi3coefs,boundcoefs3)
    end

    function compute_boundcoefs!(GradOutCoefs::Structs.GradPhiCoefs,incoefs::AbstractArray{Float64,4},BoundTensorsGradPhi::InhomoDirichlet.BoundaryTensors3D_GradPhi_Symm,GalerkinMatrices::mySplines.GalerkinMatrices3D,factor::Float64)

        Tgradphi1_xy0 = BoundTensorsGradPhi.Tgradphi1_xy0
        Tgradphi1_xyN = BoundTensorsGradPhi.Tgradphi1_xyN
        Tgradphi1_x0z = BoundTensorsGradPhi.Tgradphi1_x0z
        Tgradphi1_xNz = BoundTensorsGradPhi.Tgradphi1_xNz
        Tgradphi1_0yz = BoundTensorsGradPhi.Tgradphi1_0yz
        Tgradphi1_Nyz = BoundTensorsGradPhi.Tgradphi1_Nyz

        Tgradphi2_xy0 = PermutedDimsArray(Tgradphi1_xy0,[2,1,4,3,5])
        Tgradphi2_xyN = PermutedDimsArray(Tgradphi1_xyN,[2,1,4,3,5])
        Tgradphi2_x0z = PermutedDimsArray(Tgradphi1_0yz,[1,2,4,3,5])
        Tgradphi2_xNz = PermutedDimsArray(Tgradphi1_Nyz,[1,2,4,3,5])
        Tgradphi2_0yz = PermutedDimsArray(Tgradphi1_x0z,[1,2,4,3,5])
        Tgradphi2_Nyz = PermutedDimsArray(Tgradphi1_xNz,[1,2,4,3,5])

        Tgradphi3_xy0 = PermutedDimsArray(Tgradphi1_0yz,[2,1,5,4,3])
        Tgradphi3_xyN = PermutedDimsArray(Tgradphi1_Nyz,[2,1,5,4,3])
        Tgradphi3_x0z = PermutedDimsArray(Tgradphi1_x0z,[2,1,5,4,3])
        Tgradphi3_xNz = PermutedDimsArray(Tgradphi1_xNz,[2,1,5,4,3])
        Tgradphi3_0yz = PermutedDimsArray(Tgradphi1_xy0,[2,1,5,4,3])
        Tgradphi3_Nyz = PermutedDimsArray(Tgradphi1_xyN,[2,1,5,4,3])

        Mx = GalerkinMatrices.Mcomp1_00
        My = GalerkinMatrices.Mcomp2_00
        Mz = GalerkinMatrices.Mcomp3_00

        TensorOperations.@tensor begin
            bgradphi1_xy0[n1,n2,i] := Tgradphi1_xy0[n1,n2,k1,k2,k3] * incoefs[k1,k2,k3,i]
            bgradphi1_xyN[n1,n2,i] := Tgradphi1_xyN[n1,n2,k1,k2,k3] * incoefs[k1,k2,k3,i]
            bgradphi1_x0z[n1,n2,i] := Tgradphi1_x0z[n1,n2,k1,k2,k3] * incoefs[k1,k2,k3,i]
            bgradphi1_xNz[n1,n2,i] := Tgradphi1_xNz[n1,n2,k1,k2,k3] * incoefs[k1,k2,k3,i]
            bgradphi1_0yz[n1,n2,i] := Tgradphi1_0yz[n1,n2,k1,k2,k3] * incoefs[k1,k2,k3,i]
            bgradphi1_Nyz[n1,n2,i] := Tgradphi1_Nyz[n1,n2,k1,k2,k3] * incoefs[k1,k2,k3,i]

            bgradphi2_xy0[n1,n2,i] := Tgradphi2_xy0[n1,n2,k1,k2,k3] * incoefs[k1,k2,k3,i]
            bgradphi2_xyN[n1,n2,i] := Tgradphi2_xyN[n1,n2,k1,k2,k3] * incoefs[k1,k2,k3,i]
            bgradphi2_x0z[n1,n2,i] := Tgradphi2_x0z[n1,n2,k1,k2,k3] * incoefs[k1,k2,k3,i]
            bgradphi2_xNz[n1,n2,i] := Tgradphi2_xNz[n1,n2,k1,k2,k3] * incoefs[k1,k2,k3,i]
            bgradphi2_0yz[n1,n2,i] := Tgradphi2_0yz[n1,n2,k1,k2,k3] * incoefs[k1,k2,k3,i]
            bgradphi2_Nyz[n1,n2,i] := Tgradphi2_Nyz[n1,n2,k1,k2,k3] * incoefs[k1,k2,k3,i]

            bgradphi3_xy0[n1,n2,i] := Tgradphi3_xy0[n1,n2,k1,k2,k3] * incoefs[k1,k2,k3,i]
            bgradphi3_xyN[n1,n2,i] := Tgradphi3_xyN[n1,n2,k1,k2,k3] * incoefs[k1,k2,k3,i]
            bgradphi3_x0z[n1,n2,i] := Tgradphi3_x0z[n1,n2,k1,k2,k3] * incoefs[k1,k2,k3,i]
            bgradphi3_xNz[n1,n2,i] := Tgradphi3_xNz[n1,n2,k1,k2,k3] * incoefs[k1,k2,k3,i]
            bgradphi3_0yz[n1,n2,i] := Tgradphi3_0yz[n1,n2,k1,k2,k3] * incoefs[k1,k2,k3,i]
            bgradphi3_Nyz[n1,n2,i] := Tgradphi3_Nyz[n1,n2,k1,k2,k3] * incoefs[k1,k2,k3,i]
        end

        out1coefs_xy0 = factor*mySplines.sptdm(bgradphi1_xy0,Mx,My)
        out1coefs_xyN = factor*mySplines.sptdm(bgradphi1_xyN,Mx,My)
        out1coefs_x0z = factor*mySplines.sptdm(bgradphi1_x0z,Mx,Mz)
        out1coefs_xNz = factor*mySplines.sptdm(bgradphi1_xNz,Mx,Mz)
        out1coefs_0yz = factor*mySplines.sptdm(bgradphi1_0yz,My,Mz)
        out1coefs_Nyz = factor*mySplines.sptdm(bgradphi1_Nyz,My,Mz)

        out2coefs_xy0 = factor*mySplines.sptdm(bgradphi2_xy0,Mx,My)
        out2coefs_xyN = factor*mySplines.sptdm(bgradphi2_xyN,Mx,My)
        out2coefs_x0z = factor*mySplines.sptdm(bgradphi2_x0z,Mx,Mz)
        out2coefs_xNz = factor*mySplines.sptdm(bgradphi2_xNz,Mx,Mz)
        out2coefs_0yz = factor*mySplines.sptdm(bgradphi2_0yz,My,Mz)
        out2coefs_Nyz = factor*mySplines.sptdm(bgradphi2_Nyz,My,Mz)

        out3coefs_xy0 = factor*mySplines.sptdm(bgradphi3_xy0,Mx,My)
        out3coefs_xyN = factor*mySplines.sptdm(bgradphi3_xyN,Mx,My)
        out3coefs_x0z = factor*mySplines.sptdm(bgradphi3_x0z,Mx,Mz)
        out3coefs_xNz = factor*mySplines.sptdm(bgradphi3_xNz,Mx,Mz)
        out3coefs_0yz = factor*mySplines.sptdm(bgradphi3_0yz,My,Mz)
        out3coefs_Nyz = factor*mySplines.sptdm(bgradphi3_Nyz,My,Mz)

        boundcoefs1 = (out1coefs_xy0,out1coefs_xyN,out1coefs_x0z,out1coefs_xNz,out1coefs_0yz,out1coefs_Nyz) 
        boundcoefs2 = (out2coefs_xy0,out2coefs_xyN,out2coefs_x0z,out2coefs_xNz,out2coefs_0yz,out2coefs_Nyz) 
        boundcoefs3 = (out3coefs_xy0,out3coefs_xyN,out3coefs_x0z,out3coefs_xNz,out3coefs_0yz,out3coefs_Nyz) 
        assign_boundcoefs!(GradOutCoefs.gradphi1coefs,boundcoefs1)
        assign_boundcoefs!(GradOutCoefs.gradphi2coefs,boundcoefs2)
        assign_boundcoefs!(GradOutCoefs.gradphi3coefs,boundcoefs3)
    end

    function compute_boundcoefs!(HessOutCoefs::Structs.HessPsiCoefs_NoSymm,incoefs::AbstractArray{Float64,4},BoundTensorsHessPsi::InhomoDirichlet.BoundaryTensors3D_HessPsi_NoSymm,GalerkinMatrices::mySplines.GalerkinMatrices3D,factor::Float64)

        Thesspsi11_xy0 = BoundTensorsHessPsi.Thesspsi11_xy0;    Thesspsi12_xy0 = BoundTensorsHessPsi.Thesspsi12_xy0;    Thesspsi13_xy0 = BoundTensorsHessPsi.Thesspsi13_xy0;
        Thesspsi11_xyN = BoundTensorsHessPsi.Thesspsi11_xyN;    Thesspsi12_xyN = BoundTensorsHessPsi.Thesspsi12_xyN;    Thesspsi13_xyN = BoundTensorsHessPsi.Thesspsi13_xyN;
        Thesspsi11_x0z = BoundTensorsHessPsi.Thesspsi11_x0z;    Thesspsi12_x0z = BoundTensorsHessPsi.Thesspsi12_x0z;    Thesspsi13_x0z = BoundTensorsHessPsi.Thesspsi13_x0z;
        Thesspsi11_xNz = BoundTensorsHessPsi.Thesspsi11_xNz;    Thesspsi12_xNz = BoundTensorsHessPsi.Thesspsi12_xNz;    Thesspsi13_xNz = BoundTensorsHessPsi.Thesspsi13_xNz;
        Thesspsi11_0yz = BoundTensorsHessPsi.Thesspsi11_0yz;    Thesspsi12_0yz = BoundTensorsHessPsi.Thesspsi12_0yz;    Thesspsi13_0yz = BoundTensorsHessPsi.Thesspsi13_0yz;
        Thesspsi11_Nyz = BoundTensorsHessPsi.Thesspsi11_Nyz;    Thesspsi12_Nyz = BoundTensorsHessPsi.Thesspsi12_Nyz;    Thesspsi13_Nyz = BoundTensorsHessPsi.Thesspsi13_Nyz;

        Thesspsi21_xy0 = BoundTensorsHessPsi.Thesspsi21_xy0;    Thesspsi22_xy0 = BoundTensorsHessPsi.Thesspsi22_xy0;    Thesspsi23_xy0 = BoundTensorsHessPsi.Thesspsi23_xy0;
        Thesspsi21_xyN = BoundTensorsHessPsi.Thesspsi21_xyN;    Thesspsi22_xyN = BoundTensorsHessPsi.Thesspsi22_xyN;    Thesspsi23_xyN = BoundTensorsHessPsi.Thesspsi23_xyN;
        Thesspsi21_x0z = BoundTensorsHessPsi.Thesspsi21_x0z;    Thesspsi22_x0z = BoundTensorsHessPsi.Thesspsi22_x0z;    Thesspsi23_x0z = BoundTensorsHessPsi.Thesspsi23_x0z;
        Thesspsi21_xNz = BoundTensorsHessPsi.Thesspsi21_xNz;    Thesspsi22_xNz = BoundTensorsHessPsi.Thesspsi22_xNz;    Thesspsi23_xNz = BoundTensorsHessPsi.Thesspsi23_xNz;
        Thesspsi21_0yz = BoundTensorsHessPsi.Thesspsi21_0yz;    Thesspsi22_0yz = BoundTensorsHessPsi.Thesspsi22_0yz;    Thesspsi23_0yz = BoundTensorsHessPsi.Thesspsi23_0yz;
        Thesspsi21_Nyz = BoundTensorsHessPsi.Thesspsi21_Nyz;    Thesspsi22_Nyz = BoundTensorsHessPsi.Thesspsi22_Nyz;    Thesspsi23_Nyz = BoundTensorsHessPsi.Thesspsi23_Nyz;

        Thesspsi31_xy0 = BoundTensorsHessPsi.Thesspsi31_xy0;    Thesspsi32_xy0 = BoundTensorsHessPsi.Thesspsi32_xy0;    Thesspsi33_xy0 = BoundTensorsHessPsi.Thesspsi33_xy0;
        Thesspsi31_xyN = BoundTensorsHessPsi.Thesspsi31_xyN;    Thesspsi32_xyN = BoundTensorsHessPsi.Thesspsi32_xyN;    Thesspsi33_xyN = BoundTensorsHessPsi.Thesspsi33_xyN;
        Thesspsi31_x0z = BoundTensorsHessPsi.Thesspsi31_x0z;    Thesspsi32_x0z = BoundTensorsHessPsi.Thesspsi32_x0z;    Thesspsi33_x0z = BoundTensorsHessPsi.Thesspsi33_x0z;
        Thesspsi31_xNz = BoundTensorsHessPsi.Thesspsi31_xNz;    Thesspsi32_xNz = BoundTensorsHessPsi.Thesspsi32_xNz;    Thesspsi33_xNz = BoundTensorsHessPsi.Thesspsi33_xNz;
        Thesspsi31_0yz = BoundTensorsHessPsi.Thesspsi31_0yz;    Thesspsi32_0yz = BoundTensorsHessPsi.Thesspsi32_0yz;    Thesspsi33_0yz = BoundTensorsHessPsi.Thesspsi33_0yz;
        Thesspsi31_Nyz = BoundTensorsHessPsi.Thesspsi31_Nyz;    Thesspsi32_Nyz = BoundTensorsHessPsi.Thesspsi32_Nyz;    Thesspsi33_Nyz = BoundTensorsHessPsi.Thesspsi33_Nyz;

        Mx = GalerkinMatrices.Mcomp1_00
        My = GalerkinMatrices.Mcomp2_00
        Mz = GalerkinMatrices.Mcomp3_00

        TensorOperations.@tensor begin
            bhesspsi11_xy0[n1,n2,i] := Thesspsi11_xy0[n1,n2,k1,k2,k3] * incoefs[k1,k2,k3,i]
            bhesspsi11_xyN[n1,n2,i] := Thesspsi11_xyN[n1,n2,k1,k2,k3] * incoefs[k1,k2,k3,i]
            bhesspsi11_x0z[n1,n2,i] := Thesspsi11_x0z[n1,n2,k1,k2,k3] * incoefs[k1,k2,k3,i]
            bhesspsi11_xNz[n1,n2,i] := Thesspsi11_xNz[n1,n2,k1,k2,k3] * incoefs[k1,k2,k3,i]
            bhesspsi11_0yz[n1,n2,i] := Thesspsi11_0yz[n1,n2,k1,k2,k3] * incoefs[k1,k2,k3,i]
            bhesspsi11_Nyz[n1,n2,i] := Thesspsi11_Nyz[n1,n2,k1,k2,k3] * incoefs[k1,k2,k3,i]

            bhesspsi12_xy0[n1,n2,i] := Thesspsi12_xy0[n1,n2,k1,k2,k3] * incoefs[k1,k2,k3,i]
            bhesspsi12_xyN[n1,n2,i] := Thesspsi12_xyN[n1,n2,k1,k2,k3] * incoefs[k1,k2,k3,i]
            bhesspsi12_x0z[n1,n2,i] := Thesspsi12_x0z[n1,n2,k1,k2,k3] * incoefs[k1,k2,k3,i]
            bhesspsi12_xNz[n1,n2,i] := Thesspsi12_xNz[n1,n2,k1,k2,k3] * incoefs[k1,k2,k3,i]
            bhesspsi12_0yz[n1,n2,i] := Thesspsi12_0yz[n1,n2,k1,k2,k3] * incoefs[k1,k2,k3,i]
            bhesspsi12_Nyz[n1,n2,i] := Thesspsi12_Nyz[n1,n2,k1,k2,k3] * incoefs[k1,k2,k3,i]

            bhesspsi13_xy0[n1,n2,i] := Thesspsi13_xy0[n1,n2,k1,k2,k3] * incoefs[k1,k2,k3,i]
            bhesspsi13_xyN[n1,n2,i] := Thesspsi13_xyN[n1,n2,k1,k2,k3] * incoefs[k1,k2,k3,i]
            bhesspsi13_x0z[n1,n2,i] := Thesspsi13_x0z[n1,n2,k1,k2,k3] * incoefs[k1,k2,k3,i]
            bhesspsi13_xNz[n1,n2,i] := Thesspsi13_xNz[n1,n2,k1,k2,k3] * incoefs[k1,k2,k3,i]
            bhesspsi13_0yz[n1,n2,i] := Thesspsi13_0yz[n1,n2,k1,k2,k3] * incoefs[k1,k2,k3,i]
            bhesspsi13_Nyz[n1,n2,i] := Thesspsi13_Nyz[n1,n2,k1,k2,k3] * incoefs[k1,k2,k3,i]

            bhesspsi21_xy0[n1,n2,i] := Thesspsi21_xy0[n1,n2,k1,k2,k3] * incoefs[k1,k2,k3,i]
            bhesspsi21_xyN[n1,n2,i] := Thesspsi21_xyN[n1,n2,k1,k2,k3] * incoefs[k1,k2,k3,i]
            bhesspsi21_x0z[n1,n2,i] := Thesspsi21_x0z[n1,n2,k1,k2,k3] * incoefs[k1,k2,k3,i]
            bhesspsi21_xNz[n1,n2,i] := Thesspsi21_xNz[n1,n2,k1,k2,k3] * incoefs[k1,k2,k3,i]
            bhesspsi21_0yz[n1,n2,i] := Thesspsi21_0yz[n1,n2,k1,k2,k3] * incoefs[k1,k2,k3,i]
            bhesspsi21_Nyz[n1,n2,i] := Thesspsi21_Nyz[n1,n2,k1,k2,k3] * incoefs[k1,k2,k3,i]

            bhesspsi22_xy0[n1,n2,i] := Thesspsi22_xy0[n1,n2,k1,k2,k3] * incoefs[k1,k2,k3,i]
            bhesspsi22_xyN[n1,n2,i] := Thesspsi22_xyN[n1,n2,k1,k2,k3] * incoefs[k1,k2,k3,i]
            bhesspsi22_x0z[n1,n2,i] := Thesspsi22_x0z[n1,n2,k1,k2,k3] * incoefs[k1,k2,k3,i]
            bhesspsi22_xNz[n1,n2,i] := Thesspsi22_xNz[n1,n2,k1,k2,k3] * incoefs[k1,k2,k3,i]
            bhesspsi22_0yz[n1,n2,i] := Thesspsi22_0yz[n1,n2,k1,k2,k3] * incoefs[k1,k2,k3,i]
            bhesspsi22_Nyz[n1,n2,i] := Thesspsi22_Nyz[n1,n2,k1,k2,k3] * incoefs[k1,k2,k3,i]

            bhesspsi23_xy0[n1,n2,i] := Thesspsi23_xy0[n1,n2,k1,k2,k3] * incoefs[k1,k2,k3,i]
            bhesspsi23_xyN[n1,n2,i] := Thesspsi23_xyN[n1,n2,k1,k2,k3] * incoefs[k1,k2,k3,i]
            bhesspsi23_x0z[n1,n2,i] := Thesspsi23_x0z[n1,n2,k1,k2,k3] * incoefs[k1,k2,k3,i]
            bhesspsi23_xNz[n1,n2,i] := Thesspsi23_xNz[n1,n2,k1,k2,k3] * incoefs[k1,k2,k3,i]
            bhesspsi23_0yz[n1,n2,i] := Thesspsi23_0yz[n1,n2,k1,k2,k3] * incoefs[k1,k2,k3,i]
            bhesspsi23_Nyz[n1,n2,i] := Thesspsi23_Nyz[n1,n2,k1,k2,k3] * incoefs[k1,k2,k3,i]

            bhesspsi31_xy0[n1,n2,i] := Thesspsi31_xy0[n1,n2,k1,k2,k3] * incoefs[k1,k2,k3,i]
            bhesspsi31_xyN[n1,n2,i] := Thesspsi31_xyN[n1,n2,k1,k2,k3] * incoefs[k1,k2,k3,i]
            bhesspsi31_x0z[n1,n2,i] := Thesspsi31_x0z[n1,n2,k1,k2,k3] * incoefs[k1,k2,k3,i]
            bhesspsi31_xNz[n1,n2,i] := Thesspsi31_xNz[n1,n2,k1,k2,k3] * incoefs[k1,k2,k3,i]
            bhesspsi31_0yz[n1,n2,i] := Thesspsi31_0yz[n1,n2,k1,k2,k3] * incoefs[k1,k2,k3,i]
            bhesspsi31_Nyz[n1,n2,i] := Thesspsi31_Nyz[n1,n2,k1,k2,k3] * incoefs[k1,k2,k3,i]

            bhesspsi32_xy0[n1,n2,i] := Thesspsi32_xy0[n1,n2,k1,k2,k3] * incoefs[k1,k2,k3,i]
            bhesspsi32_xyN[n1,n2,i] := Thesspsi32_xyN[n1,n2,k1,k2,k3] * incoefs[k1,k2,k3,i]
            bhesspsi32_x0z[n1,n2,i] := Thesspsi32_x0z[n1,n2,k1,k2,k3] * incoefs[k1,k2,k3,i]
            bhesspsi32_xNz[n1,n2,i] := Thesspsi32_xNz[n1,n2,k1,k2,k3] * incoefs[k1,k2,k3,i]
            bhesspsi32_0yz[n1,n2,i] := Thesspsi32_0yz[n1,n2,k1,k2,k3] * incoefs[k1,k2,k3,i]
            bhesspsi32_Nyz[n1,n2,i] := Thesspsi32_Nyz[n1,n2,k1,k2,k3] * incoefs[k1,k2,k3,i]

            bhesspsi33_xy0[n1,n2,i] := Thesspsi33_xy0[n1,n2,k1,k2,k3] * incoefs[k1,k2,k3,i]
            bhesspsi33_xyN[n1,n2,i] := Thesspsi33_xyN[n1,n2,k1,k2,k3] * incoefs[k1,k2,k3,i]
            bhesspsi33_x0z[n1,n2,i] := Thesspsi33_x0z[n1,n2,k1,k2,k3] * incoefs[k1,k2,k3,i]
            bhesspsi33_xNz[n1,n2,i] := Thesspsi33_xNz[n1,n2,k1,k2,k3] * incoefs[k1,k2,k3,i]
            bhesspsi33_0yz[n1,n2,i] := Thesspsi33_0yz[n1,n2,k1,k2,k3] * incoefs[k1,k2,k3,i]
            bhesspsi33_Nyz[n1,n2,i] := Thesspsi33_Nyz[n1,n2,k1,k2,k3] * incoefs[k1,k2,k3,i]
        end

        out11coefs_xy0 = factor*mySplines.sptdm(bhesspsi11_xy0,Mx,My);  out12coefs_xy0 = factor*mySplines.sptdm(bhesspsi12_xy0,Mx,My);  out13coefs_xy0 = factor*mySplines.sptdm(bhesspsi13_xy0,Mx,My)
        out11coefs_xyN = factor*mySplines.sptdm(bhesspsi11_xyN,Mx,My);  out12coefs_xyN = factor*mySplines.sptdm(bhesspsi12_xyN,Mx,My);  out13coefs_xyN = factor*mySplines.sptdm(bhesspsi13_xyN,Mx,My)
        out11coefs_x0z = factor*mySplines.sptdm(bhesspsi11_x0z,Mx,Mz);  out12coefs_x0z = factor*mySplines.sptdm(bhesspsi12_x0z,Mx,Mz);  out13coefs_x0z = factor*mySplines.sptdm(bhesspsi13_x0z,Mx,Mz)
        out11coefs_xNz = factor*mySplines.sptdm(bhesspsi11_xNz,Mx,Mz);  out12coefs_xNz = factor*mySplines.sptdm(bhesspsi12_xNz,Mx,Mz);  out13coefs_xNz = factor*mySplines.sptdm(bhesspsi13_xNz,Mx,Mz)
        out11coefs_0yz = factor*mySplines.sptdm(bhesspsi11_0yz,My,Mz);  out12coefs_0yz = factor*mySplines.sptdm(bhesspsi12_0yz,My,Mz);  out13coefs_0yz = factor*mySplines.sptdm(bhesspsi13_0yz,My,Mz)
        out11coefs_Nyz = factor*mySplines.sptdm(bhesspsi11_Nyz,My,Mz);  out12coefs_Nyz = factor*mySplines.sptdm(bhesspsi12_Nyz,My,Mz);  out13coefs_Nyz = factor*mySplines.sptdm(bhesspsi13_Nyz,My,Mz)

        out21coefs_xy0 = factor*mySplines.sptdm(bhesspsi21_xy0,Mx,My);  out22coefs_xy0 = factor*mySplines.sptdm(bhesspsi22_xy0,Mx,My);  out23coefs_xy0 = factor*mySplines.sptdm(bhesspsi23_xy0,Mx,My)
        out21coefs_xyN = factor*mySplines.sptdm(bhesspsi21_xyN,Mx,My);  out22coefs_xyN = factor*mySplines.sptdm(bhesspsi22_xyN,Mx,My);  out23coefs_xyN = factor*mySplines.sptdm(bhesspsi23_xyN,Mx,My)
        out21coefs_x0z = factor*mySplines.sptdm(bhesspsi21_x0z,Mx,Mz);  out22coefs_x0z = factor*mySplines.sptdm(bhesspsi22_x0z,Mx,Mz);  out23coefs_x0z = factor*mySplines.sptdm(bhesspsi23_x0z,Mx,Mz)
        out21coefs_xNz = factor*mySplines.sptdm(bhesspsi21_xNz,Mx,Mz);  out22coefs_xNz = factor*mySplines.sptdm(bhesspsi22_xNz,Mx,Mz);  out23coefs_xNz = factor*mySplines.sptdm(bhesspsi23_xNz,Mx,Mz)
        out21coefs_0yz = factor*mySplines.sptdm(bhesspsi21_0yz,My,Mz);  out22coefs_0yz = factor*mySplines.sptdm(bhesspsi22_0yz,My,Mz);  out23coefs_0yz = factor*mySplines.sptdm(bhesspsi23_0yz,My,Mz)
        out21coefs_Nyz = factor*mySplines.sptdm(bhesspsi21_Nyz,My,Mz);  out22coefs_Nyz = factor*mySplines.sptdm(bhesspsi22_Nyz,My,Mz);  out23coefs_Nyz = factor*mySplines.sptdm(bhesspsi23_Nyz,My,Mz)

        out31coefs_xy0 = factor*mySplines.sptdm(bhesspsi31_xy0,Mx,My);  out32coefs_xy0 = factor*mySplines.sptdm(bhesspsi32_xy0,Mx,My);  out33coefs_xy0 = factor*mySplines.sptdm(bhesspsi33_xy0,Mx,My)
        out31coefs_xyN = factor*mySplines.sptdm(bhesspsi31_xyN,Mx,My);  out32coefs_xyN = factor*mySplines.sptdm(bhesspsi32_xyN,Mx,My);  out33coefs_xyN = factor*mySplines.sptdm(bhesspsi33_xyN,Mx,My)
        out31coefs_x0z = factor*mySplines.sptdm(bhesspsi31_x0z,Mx,Mz);  out32coefs_x0z = factor*mySplines.sptdm(bhesspsi32_x0z,Mx,Mz);  out33coefs_x0z = factor*mySplines.sptdm(bhesspsi33_x0z,Mx,Mz)
        out31coefs_xNz = factor*mySplines.sptdm(bhesspsi31_xNz,Mx,Mz);  out32coefs_xNz = factor*mySplines.sptdm(bhesspsi32_xNz,Mx,Mz);  out33coefs_xNz = factor*mySplines.sptdm(bhesspsi33_xNz,Mx,Mz)
        out31coefs_0yz = factor*mySplines.sptdm(bhesspsi31_0yz,My,Mz);  out32coefs_0yz = factor*mySplines.sptdm(bhesspsi32_0yz,My,Mz);  out33coefs_0yz = factor*mySplines.sptdm(bhesspsi33_0yz,My,Mz)
        out31coefs_Nyz = factor*mySplines.sptdm(bhesspsi31_Nyz,My,Mz);  out32coefs_Nyz = factor*mySplines.sptdm(bhesspsi32_Nyz,My,Mz);  out33coefs_Nyz = factor*mySplines.sptdm(bhesspsi33_Nyz,My,Mz)

        boundcoefs11 = (out11coefs_xy0,out11coefs_xyN,out11coefs_x0z,out11coefs_xNz,out11coefs_0yz,out11coefs_Nyz)
        boundcoefs12 = (out12coefs_xy0,out12coefs_xyN,out12coefs_x0z,out12coefs_xNz,out12coefs_0yz,out12coefs_Nyz)
        boundcoefs13 = (out13coefs_xy0,out13coefs_xyN,out13coefs_x0z,out13coefs_xNz,out13coefs_0yz,out13coefs_Nyz)
        boundcoefs21 = (out21coefs_xy0,out21coefs_xyN,out21coefs_x0z,out21coefs_xNz,out21coefs_0yz,out21coefs_Nyz)
        boundcoefs22 = (out22coefs_xy0,out22coefs_xyN,out22coefs_x0z,out22coefs_xNz,out22coefs_0yz,out22coefs_Nyz)
        boundcoefs23 = (out23coefs_xy0,out23coefs_xyN,out23coefs_x0z,out23coefs_xNz,out23coefs_0yz,out23coefs_Nyz)
        boundcoefs31 = (out31coefs_xy0,out31coefs_xyN,out31coefs_x0z,out31coefs_xNz,out31coefs_0yz,out31coefs_Nyz)
        boundcoefs32 = (out32coefs_xy0,out32coefs_xyN,out32coefs_x0z,out32coefs_xNz,out32coefs_0yz,out32coefs_Nyz)
        boundcoefs33 = (out33coefs_xy0,out33coefs_xyN,out33coefs_x0z,out33coefs_xNz,out33coefs_0yz,out33coefs_Nyz)
        assign_boundcoefs!(HessOutCoefs.hesspsi11coefs,boundcoefs11)
        assign_boundcoefs!(HessOutCoefs.hesspsi12coefs,boundcoefs12)
        assign_boundcoefs!(HessOutCoefs.hesspsi13coefs,boundcoefs13)
        assign_boundcoefs!(HessOutCoefs.hesspsi21coefs,boundcoefs21)
        assign_boundcoefs!(HessOutCoefs.hesspsi22coefs,boundcoefs22)
        assign_boundcoefs!(HessOutCoefs.hesspsi23coefs,boundcoefs23)
        assign_boundcoefs!(HessOutCoefs.hesspsi31coefs,boundcoefs31)
        assign_boundcoefs!(HessOutCoefs.hesspsi32coefs,boundcoefs32)
        assign_boundcoefs!(HessOutCoefs.hesspsi33coefs,boundcoefs33)
    end

    function compute_boundcoefs!(HessOutCoefs::Structs.HessPsiCoefs_Symm,incoefs::AbstractArray{Float64,4},BoundTensorsHessPsi::InhomoDirichlet.BoundaryTensors3D_HessPsi_Symm,GalerkinMatrices::mySplines.GalerkinMatrices3D,factor::Float64)

        Thesspsi11_xy0 = BoundTensorsHessPsi.Thesspsi11_xy0;    Thesspsi12_xy0 = BoundTensorsHessPsi.Thesspsi12_xy0;    Thesspsi13_xy0 = BoundTensorsHessPsi.Thesspsi13_xy0;
        Thesspsi11_xyN = BoundTensorsHessPsi.Thesspsi11_xyN;    Thesspsi12_xyN = BoundTensorsHessPsi.Thesspsi12_xyN;    Thesspsi13_xyN = BoundTensorsHessPsi.Thesspsi13_xyN;
        Thesspsi11_x0z = BoundTensorsHessPsi.Thesspsi11_x0z;    Thesspsi12_x0z = BoundTensorsHessPsi.Thesspsi12_x0z;    Thesspsi13_x0z = BoundTensorsHessPsi.Thesspsi13_x0z;
        Thesspsi11_xNz = BoundTensorsHessPsi.Thesspsi11_xNz;    Thesspsi12_xNz = BoundTensorsHessPsi.Thesspsi12_xNz;    Thesspsi13_xNz = BoundTensorsHessPsi.Thesspsi13_xNz;
        Thesspsi11_0yz = BoundTensorsHessPsi.Thesspsi11_0yz;    Thesspsi12_0yz = BoundTensorsHessPsi.Thesspsi12_0yz;    Thesspsi13_0yz = BoundTensorsHessPsi.Thesspsi13_0yz;
        Thesspsi11_Nyz = BoundTensorsHessPsi.Thesspsi11_Nyz;    Thesspsi12_Nyz = BoundTensorsHessPsi.Thesspsi12_Nyz;    Thesspsi13_Nyz = BoundTensorsHessPsi.Thesspsi13_Nyz;

        Thesspsi22_xy0 = PermutedDimsArray(Thesspsi11_xy0,[2,1,4,3,5]);    Thesspsi23_xy0 = PermutedDimsArray(Thesspsi13_xy0,[2,1,4,3,5]);
        Thesspsi22_xyN = PermutedDimsArray(Thesspsi11_xyN,[2,1,4,3,5]);    Thesspsi23_xyN = PermutedDimsArray(Thesspsi13_xyN,[2,1,4,3,5]);
        Thesspsi22_x0z = PermutedDimsArray(Thesspsi11_0yz,[1,2,4,3,5]);    Thesspsi23_x0z = PermutedDimsArray(Thesspsi13_0yz,[1,2,4,3,5]);
        Thesspsi22_xNz = PermutedDimsArray(Thesspsi11_Nyz,[1,2,4,3,5]);    Thesspsi23_xNz = PermutedDimsArray(Thesspsi13_Nyz,[1,2,4,3,5]);
        Thesspsi22_0yz = PermutedDimsArray(Thesspsi11_x0z,[1,2,4,3,5]);    Thesspsi23_0yz = PermutedDimsArray(Thesspsi13_x0z,[1,2,4,3,5]);
        Thesspsi22_Nyz = PermutedDimsArray(Thesspsi11_xNz,[1,2,4,3,5]);    Thesspsi23_Nyz = PermutedDimsArray(Thesspsi13_xNz,[1,2,4,3,5]);

        Thesspsi33_xy0 = PermutedDimsArray(Thesspsi11_0yz,[2,1,5,4,3])
        Thesspsi33_xyN = PermutedDimsArray(Thesspsi11_Nyz,[2,1,5,4,3])
        Thesspsi33_x0z = PermutedDimsArray(Thesspsi11_x0z,[2,1,5,4,3])
        Thesspsi33_xNz = PermutedDimsArray(Thesspsi11_xNz,[2,1,5,4,3])
        Thesspsi33_0yz = PermutedDimsArray(Thesspsi11_xy0,[2,1,5,4,3])
        Thesspsi33_Nyz = PermutedDimsArray(Thesspsi11_xyN,[2,1,5,4,3])

        Mx = GalerkinMatrices.Mcomp1_00
        My = GalerkinMatrices.Mcomp2_00
        Mz = GalerkinMatrices.Mcomp3_00

        TensorOperations.@tensor begin
            bhesspsi11_xy0[n1,n2,i] := Thesspsi11_xy0[n1,n2,k1,k2,k3] * incoefs[k1,k2,k3,i]
            bhesspsi11_xyN[n1,n2,i] := Thesspsi11_xyN[n1,n2,k1,k2,k3] * incoefs[k1,k2,k3,i]
            bhesspsi11_x0z[n1,n2,i] := Thesspsi11_x0z[n1,n2,k1,k2,k3] * incoefs[k1,k2,k3,i]
            bhesspsi11_xNz[n1,n2,i] := Thesspsi11_xNz[n1,n2,k1,k2,k3] * incoefs[k1,k2,k3,i]
            bhesspsi11_0yz[n1,n2,i] := Thesspsi11_0yz[n1,n2,k1,k2,k3] * incoefs[k1,k2,k3,i]
            bhesspsi11_Nyz[n1,n2,i] := Thesspsi11_Nyz[n1,n2,k1,k2,k3] * incoefs[k1,k2,k3,i]

            bhesspsi12_xy0[n1,n2,i] := Thesspsi12_xy0[n1,n2,k1,k2,k3] * incoefs[k1,k2,k3,i]
            bhesspsi12_xyN[n1,n2,i] := Thesspsi12_xyN[n1,n2,k1,k2,k3] * incoefs[k1,k2,k3,i]
            bhesspsi12_x0z[n1,n2,i] := Thesspsi12_x0z[n1,n2,k1,k2,k3] * incoefs[k1,k2,k3,i]
            bhesspsi12_xNz[n1,n2,i] := Thesspsi12_xNz[n1,n2,k1,k2,k3] * incoefs[k1,k2,k3,i]
            bhesspsi12_0yz[n1,n2,i] := Thesspsi12_0yz[n1,n2,k1,k2,k3] * incoefs[k1,k2,k3,i]
            bhesspsi12_Nyz[n1,n2,i] := Thesspsi12_Nyz[n1,n2,k1,k2,k3] * incoefs[k1,k2,k3,i]

            bhesspsi13_xy0[n1,n2,i] := Thesspsi13_xy0[n1,n2,k1,k2,k3] * incoefs[k1,k2,k3,i]
            bhesspsi13_xyN[n1,n2,i] := Thesspsi13_xyN[n1,n2,k1,k2,k3] * incoefs[k1,k2,k3,i]
            bhesspsi13_x0z[n1,n2,i] := Thesspsi13_x0z[n1,n2,k1,k2,k3] * incoefs[k1,k2,k3,i]
            bhesspsi13_xNz[n1,n2,i] := Thesspsi13_xNz[n1,n2,k1,k2,k3] * incoefs[k1,k2,k3,i]
            bhesspsi13_0yz[n1,n2,i] := Thesspsi13_0yz[n1,n2,k1,k2,k3] * incoefs[k1,k2,k3,i]
            bhesspsi13_Nyz[n1,n2,i] := Thesspsi13_Nyz[n1,n2,k1,k2,k3] * incoefs[k1,k2,k3,i]

            bhesspsi22_xy0[n1,n2,i] := Thesspsi22_xy0[n1,n2,k1,k2,k3] * incoefs[k1,k2,k3,i]
            bhesspsi22_xyN[n1,n2,i] := Thesspsi22_xyN[n1,n2,k1,k2,k3] * incoefs[k1,k2,k3,i]
            bhesspsi22_x0z[n1,n2,i] := Thesspsi22_x0z[n1,n2,k1,k2,k3] * incoefs[k1,k2,k3,i]
            bhesspsi22_xNz[n1,n2,i] := Thesspsi22_xNz[n1,n2,k1,k2,k3] * incoefs[k1,k2,k3,i]
            bhesspsi22_0yz[n1,n2,i] := Thesspsi22_0yz[n1,n2,k1,k2,k3] * incoefs[k1,k2,k3,i]
            bhesspsi22_Nyz[n1,n2,i] := Thesspsi22_Nyz[n1,n2,k1,k2,k3] * incoefs[k1,k2,k3,i]

            bhesspsi23_xy0[n1,n2,i] := Thesspsi23_xy0[n1,n2,k1,k2,k3] * incoefs[k1,k2,k3,i]
            bhesspsi23_xyN[n1,n2,i] := Thesspsi23_xyN[n1,n2,k1,k2,k3] * incoefs[k1,k2,k3,i]
            bhesspsi23_x0z[n1,n2,i] := Thesspsi23_x0z[n1,n2,k1,k2,k3] * incoefs[k1,k2,k3,i]
            bhesspsi23_xNz[n1,n2,i] := Thesspsi23_xNz[n1,n2,k1,k2,k3] * incoefs[k1,k2,k3,i]
            bhesspsi23_0yz[n1,n2,i] := Thesspsi23_0yz[n1,n2,k1,k2,k3] * incoefs[k1,k2,k3,i]
            bhesspsi23_Nyz[n1,n2,i] := Thesspsi23_Nyz[n1,n2,k1,k2,k3] * incoefs[k1,k2,k3,i]

            bhesspsi33_xy0[n1,n2,i] := Thesspsi33_xy0[n1,n2,k1,k2,k3] * incoefs[k1,k2,k3,i]
            bhesspsi33_xyN[n1,n2,i] := Thesspsi33_xyN[n1,n2,k1,k2,k3] * incoefs[k1,k2,k3,i]
            bhesspsi33_x0z[n1,n2,i] := Thesspsi33_x0z[n1,n2,k1,k2,k3] * incoefs[k1,k2,k3,i]
            bhesspsi33_xNz[n1,n2,i] := Thesspsi33_xNz[n1,n2,k1,k2,k3] * incoefs[k1,k2,k3,i]
            bhesspsi33_0yz[n1,n2,i] := Thesspsi33_0yz[n1,n2,k1,k2,k3] * incoefs[k1,k2,k3,i]
            bhesspsi33_Nyz[n1,n2,i] := Thesspsi33_Nyz[n1,n2,k1,k2,k3] * incoefs[k1,k2,k3,i]
        end

        out11coefs_xy0 = factor*mySplines.sptdm(bhesspsi11_xy0,Mx,My);  out12coefs_xy0 = factor*mySplines.sptdm(bhesspsi12_xy0,Mx,My);  out13coefs_xy0 = factor*mySplines.sptdm(bhesspsi13_xy0,Mx,My)
        out11coefs_xyN = factor*mySplines.sptdm(bhesspsi11_xyN,Mx,My);  out12coefs_xyN = factor*mySplines.sptdm(bhesspsi12_xyN,Mx,My);  out13coefs_xyN = factor*mySplines.sptdm(bhesspsi13_xyN,Mx,My)
        out11coefs_x0z = factor*mySplines.sptdm(bhesspsi11_x0z,Mx,Mz);  out12coefs_x0z = factor*mySplines.sptdm(bhesspsi12_x0z,Mx,Mz);  out13coefs_x0z = factor*mySplines.sptdm(bhesspsi13_x0z,Mx,Mz)
        out11coefs_xNz = factor*mySplines.sptdm(bhesspsi11_xNz,Mx,Mz);  out12coefs_xNz = factor*mySplines.sptdm(bhesspsi12_xNz,Mx,Mz);  out13coefs_xNz = factor*mySplines.sptdm(bhesspsi13_xNz,Mx,Mz)
        out11coefs_0yz = factor*mySplines.sptdm(bhesspsi11_0yz,My,Mz);  out12coefs_0yz = factor*mySplines.sptdm(bhesspsi12_0yz,My,Mz);  out13coefs_0yz = factor*mySplines.sptdm(bhesspsi13_0yz,My,Mz)
        out11coefs_Nyz = factor*mySplines.sptdm(bhesspsi11_Nyz,My,Mz);  out12coefs_Nyz = factor*mySplines.sptdm(bhesspsi12_Nyz,My,Mz);  out13coefs_Nyz = factor*mySplines.sptdm(bhesspsi13_Nyz,My,Mz)

        out22coefs_xy0 = factor*mySplines.sptdm(bhesspsi22_xy0,Mx,My);  out23coefs_xy0 = factor*mySplines.sptdm(bhesspsi23_xy0,Mx,My)
        out22coefs_xyN = factor*mySplines.sptdm(bhesspsi22_xyN,Mx,My);  out23coefs_xyN = factor*mySplines.sptdm(bhesspsi23_xyN,Mx,My)
        out22coefs_x0z = factor*mySplines.sptdm(bhesspsi22_x0z,Mx,Mz);  out23coefs_x0z = factor*mySplines.sptdm(bhesspsi23_x0z,Mx,Mz)
        out22coefs_xNz = factor*mySplines.sptdm(bhesspsi22_xNz,Mx,Mz);  out23coefs_xNz = factor*mySplines.sptdm(bhesspsi23_xNz,Mx,Mz)
        out22coefs_0yz = factor*mySplines.sptdm(bhesspsi22_0yz,My,Mz);  out23coefs_0yz = factor*mySplines.sptdm(bhesspsi23_0yz,My,Mz)
        out22coefs_Nyz = factor*mySplines.sptdm(bhesspsi22_Nyz,My,Mz);  out23coefs_Nyz = factor*mySplines.sptdm(bhesspsi23_Nyz,My,Mz)

        out33coefs_xy0 = factor*mySplines.sptdm(bhesspsi33_xy0,Mx,My)
        out33coefs_xyN = factor*mySplines.sptdm(bhesspsi33_xyN,Mx,My)
        out33coefs_x0z = factor*mySplines.sptdm(bhesspsi33_x0z,Mx,Mz)
        out33coefs_xNz = factor*mySplines.sptdm(bhesspsi33_xNz,Mx,Mz)
        out33coefs_0yz = factor*mySplines.sptdm(bhesspsi33_0yz,My,Mz)
        out33coefs_Nyz = factor*mySplines.sptdm(bhesspsi33_Nyz,My,Mz)

        boundcoefs11 = (out11coefs_xy0,out11coefs_xyN,out11coefs_x0z,out11coefs_xNz,out11coefs_0yz,out11coefs_Nyz)
        boundcoefs12 = (out12coefs_xy0,out12coefs_xyN,out12coefs_x0z,out12coefs_xNz,out12coefs_0yz,out12coefs_Nyz)
        boundcoefs13 = (out13coefs_xy0,out13coefs_xyN,out13coefs_x0z,out13coefs_xNz,out13coefs_0yz,out13coefs_Nyz)
        boundcoefs22 = (out22coefs_xy0,out22coefs_xyN,out22coefs_x0z,out22coefs_xNz,out22coefs_0yz,out22coefs_Nyz)
        boundcoefs23 = (out23coefs_xy0,out23coefs_xyN,out23coefs_x0z,out23coefs_xNz,out23coefs_0yz,out23coefs_Nyz)
        boundcoefs33 = (out33coefs_xy0,out33coefs_xyN,out33coefs_x0z,out33coefs_xNz,out33coefs_0yz,out33coefs_Nyz)
        assign_boundcoefs!(HessOutCoefs.hesspsi11coefs,boundcoefs11)
        assign_boundcoefs!(HessOutCoefs.hesspsi12coefs,boundcoefs12)
        assign_boundcoefs!(HessOutCoefs.hesspsi13coefs,boundcoefs13)
        assign_boundcoefs!(HessOutCoefs.hesspsi22coefs,boundcoefs22)
        assign_boundcoefs!(HessOutCoefs.hesspsi23coefs,boundcoefs23)
        assign_boundcoefs!(HessOutCoefs.hesspsi33coefs,boundcoefs33)
    end

    function assign_boundcoefs!(outcoefs::AbstractArray{Float64,4},boundcoefs::NTuple{6,AbstractArray{Float64,3}})
        (Nx,Ny,Nz) = size(outcoefs)

        (coefs_xy0,coefs_xyN,coefs_x0z,coefs_xNz,coefs_0yz,coefs_Nyz) = boundcoefs

        outcoefs_inin0 = view(coefs_xy0,2:Nx-1,2:Ny-1,:)
        outcoefs_ininN = view(coefs_xyN,2:Nx-1,2:Ny-1,:)
        outcoefs_in0in = view(coefs_x0z,2:Nx-1,2:Nz-1,:)
        outcoefs_inNin = view(coefs_xNz,2:Nx-1,2:Nz-1,:)
        outcoefs_0inin = view(coefs_0yz,2:Ny-1,2:Nz-1,:)
        outcoefs_Ninin = view(coefs_Nyz,2:Ny-1,2:Nz-1,:)
        outcoefs_in00 = view(coefs_xy0,2:Nx-1,1,:)
        outcoefs_in0N = view(coefs_xyN,2:Nx-1,1,:)
        outcoefs_inN0 = view(coefs_xy0,2:Nx-1,Ny,:)
        outcoefs_inNN = view(coefs_xyN,2:Nx-1,Ny,:)
        outcoefs_0in0 = view(coefs_0yz,2:Ny-1,1,:)
        outcoefs_0inN = view(coefs_0yz,2:Ny-1,Nz,:)
        outcoefs_Nin0 = view(coefs_Nyz,2:Ny-1,1,:)
        outcoefs_NinN = view(coefs_Nyz,2:Ny-1,Nz,:)
        outcoefs_00in = view(coefs_x0z,1,2:Nz-1,:)
        outcoefs_0Nin = view(coefs_xNz,1,2:Nz-1,:)
        outcoefs_N0in = view(coefs_x0z,Nx,2:Nz-1,:)
        outcoefs_NNin = view(coefs_xNz,Nx,2:Nz-1,:)
        outcoefs_000 = view(coefs_xy0,1,1,:)
        outcoefs_00N = view(coefs_xyN,1,1,:)
        outcoefs_0N0 = view(coefs_xy0,1,Ny,:)
        outcoefs_N00 = view(coefs_xy0,Nx,1,:)
        outcoefs_0NN = view(coefs_xyN,1,Ny,:)
        outcoefs_N0N = view(coefs_xyN,Nx,1,:)
        outcoefs_NN0 = view(coefs_xy0,Nx,Ny,:)
        outcoefs_NNN = view(coefs_xyN,Nx,Ny,:)

        outcoefs[2:end-1,2:end-1,1,:] = outcoefs_inin0
        outcoefs[2:end-1,2:end-1,end,:] = outcoefs_ininN
        outcoefs[2:end-1,1,2:end-1,:] = outcoefs_in0in
        outcoefs[2:end-1,end,2:end-1,:] = outcoefs_inNin
        outcoefs[1,2:end-1,2:end-1,:] = outcoefs_0inin
        outcoefs[end,2:end-1,2:end-1,:] = outcoefs_Ninin
        outcoefs[2:end-1,1,1,:] = outcoefs_in00
        outcoefs[2:end-1,1,end,:] = outcoefs_in0N
        outcoefs[2:end-1,end,1,:] = outcoefs_inN0
        outcoefs[2:end-1,end,end,:] = outcoefs_inNN
        outcoefs[1,2:end-1,1,:] = outcoefs_0in0
        outcoefs[1,2:end-1,end,:] = outcoefs_0inN
        outcoefs[end,2:end-1,1,:] = outcoefs_Nin0
        outcoefs[end,2:end-1,end,:] = outcoefs_NinN
        outcoefs[1,1,2:end-1,:] = outcoefs_00in
        outcoefs[1,end,2:end-1,:] = outcoefs_0Nin
        outcoefs[end,1,2:end-1,:] = outcoefs_N0in
        outcoefs[end,end,2:end-1,:] = outcoefs_NNin
        outcoefs[1,1,1,:] = outcoefs_000
        outcoefs[1,1,end,:] = outcoefs_00N
        outcoefs[1,end,1,:] = outcoefs_0N0
        outcoefs[end,1,1,:] = outcoefs_N00
        outcoefs[1,end,end,:] = outcoefs_0NN
        outcoefs[end,end,1,:] = outcoefs_NN0
        outcoefs[end,1,end,:] = outcoefs_N0N
        outcoefs[end,end,end,:] = outcoefs_NNN
    end

    function solve_inhomogenous_poisson!(coefs::AbstractArray{Float64,4},rhs_ininin::AbstractArray{Float64,4},GalerkinMatrices_v::mySplines.GalerkinMatrices3D,coefs_init::AbstractArray{Float64,4},apply_op::Function,tol::Float64,maxiters::Int64)
        r = size(coefs)[end]
        for k = 1:r
            solve_inhomogenous_poisson!(k,coefs,rhs_ininin,GalerkinMatrices_v,coefs_init,apply_op,tol,maxiters)
        end
    end

    function solve_inhomogenous_poisson!(k::Int64,coefs::AbstractArray{Float64,4},rhs_ininin::AbstractArray{Float64,4},GalerkinMatrices::mySplines.GalerkinMatrices3D,coefs_init::AbstractArray{Float64,4},apply_op::Function,tol::Float64,maxiters::Int64)

        (Nx,Ny,Nz,_) = size(coefs)

        coefs_inin0 = view(coefs, 2:Nx-1, 2:Ny-1, 1     , k)
        coefs_ininN = view(coefs, 2:Nx-1, 2:Ny-1, Nz    , k)
        coefs_in0in = view(coefs, 2:Nx-1, 1     , 2:Nz-1, k)
        coefs_inNin = view(coefs, 2:Nx-1, Ny    , 2:Nz-1, k)
        coefs_0inin = view(coefs, 1     , 2:Ny-1, 2:Nz-1, k)
        coefs_Ninin = view(coefs, Nx    , 2:Ny-1, 2:Nz-1, k)
        coefs_in00  = view(coefs, 2:Nx-1, 1     , 1     , k)
        coefs_in0N  = view(coefs, 2:Nx-1, 1     , Nz    , k)
        coefs_inN0  = view(coefs, 2:Nx-1, Ny    , 1     , k)
        coefs_inNN  = view(coefs, 2:Nx-1, Ny    , Nz    , k)
        coefs_0in0  = view(coefs, 1     , 2:Ny-1, 1     , k)
        coefs_0inN  = view(coefs, 1     , 2:Ny-1, Nz    , k)
        coefs_Nin0  = view(coefs, Nx    , 2:Ny-1, 1     , k)
        coefs_NinN  = view(coefs, Nx    , 2:Ny-1, Nz    , k)
        coefs_00in  = view(coefs, 1     , 1     , 2:Nz-1, k)
        coefs_0Nin  = view(coefs, 1     , Ny    , 2:Nz-1, k)
        coefs_N0in  = view(coefs, Nx    , 1     , 2:Nz-1, k)
        coefs_NNin  = view(coefs, Nx    , Ny    , 2:Nz-1, k)
        coefs_000   = coefs[1 , 1 , 1 , k]
        coefs_00N   = coefs[1 , 1 , Nz, k]
        coefs_0N0   = coefs[1 , Ny, 1 , k]
        coefs_N00   = coefs[Nx, 1 , 1 , k]
        coefs_0NN   = coefs[1 , Ny, Nz, k]
        coefs_NN0   = coefs[Nx, Ny, 1 , k]
        coefs_N0N   = coefs[Nx, 1 , Nz, k]
        coefs_NNN   = coefs[Nx, Ny, Nz, k]

        rhs_bound = InhomoDirichlet.compute_boundterm_poisson(coefs_inin0,coefs_ininN,coefs_in0in,coefs_inNin,coefs_0inin,coefs_Ninin,coefs_in00,coefs_in0N,coefs_inN0,coefs_inNN,coefs_0in0,coefs_0inN,coefs_Nin0,coefs_NinN,coefs_00in,coefs_0Nin,coefs_N0in,coefs_NNin,coefs_000,coefs_00N,coefs_0N0,coefs_N00,coefs_0NN,coefs_N0N,coefs_NN0,coefs_NNN,GalerkinMatrices)
        rhs_k = rhs_ininin[:,:,:,k] .- rhs_bound

        #coefs_ininin = view(coefs,2:Nx-1,2:Ny-1,2:Nz-1,k)
        #mySplines.conjugate_gradient!(coefs_ininin,coefs_init[:,:,:,k],rhs_k,GalerkinMatrices;apply_operator=apply_op,tol=tol,maxiters=maxiters)
        coefs[2:Nx-1,2:Ny-1,2:Nz-1,k] .= mySplines.conjugate_gradient(coefs_init[:,:,:,k],rhs_k,GalerkinMatrices;apply_operator=apply_op,tol=tol,maxiters=maxiters)
    end

    function compute_boundterm_poisson(c_inin0::AbstractMatrix{Float64},c_ininN::AbstractMatrix{Float64},c_in0in::AbstractMatrix{Float64},c_inNin::AbstractMatrix{Float64},
                                       c_0inin::AbstractMatrix{Float64},c_Ninin::AbstractMatrix{Float64},c_in00::AbstractVector{Float64},c_in0N::AbstractVector{Float64},
                                       c_inN0::AbstractVector{Float64},c_inNN::AbstractVector{Float64},c_0in0::AbstractVector{Float64},c_0inN::AbstractVector{Float64},
                                       c_Nin0::AbstractVector{Float64},c_NinN::AbstractVector{Float64},c_00in::AbstractVector{Float64},c_0Nin::AbstractVector{Float64},
                                       c_N0in::AbstractVector{Float64},c_NNin::AbstractVector{Float64},c_000::Float64,c_00N::Float64,c_0N0::Float64,c_N00::Float64,
                                       c_0NN::Float64,c_N0N::Float64,c_NN0::Float64,c_NNN::Float64,GalerkinMatrices::mySplines.GalerkinMatrices3D)

        Mx = GalerkinMatrices.Mcomp1_00
        My = GalerkinMatrices.Mcomp2_00
        Mz = GalerkinMatrices.Mcomp3_00
        Sx = GalerkinMatrices.Mcomp1_11
        Sy = GalerkinMatrices.Mcomp2_11
        Sz = GalerkinMatrices.Mcomp3_11

        Nx = size(Mx)[1]
        Ny = size(My)[1]
        Nz = size(Mz)[1]
        inx = 2:Nx-1
        iny = 2:Ny-1 
        inz = 2:Nz-1 

        term_c_inin0 = reshape(ttt(Sx[inx,inx]*c_inin0*My[iny,iny]',Mz[inz,1]) .+ ttt(Mx[inx,inx]*c_inin0*Sy[iny,iny]',Mz[inz,1]) .+ ttt(Mx[inx,inx]*c_inin0*My[iny,iny]',Sz[inz,1]), ((Nx-2)*(Ny-2)*(Nz-2)))
        term_c_ininN = reshape(ttt(Sx[inx,inx]*c_ininN*My[iny,iny]',Mz[inz,Nz]) .+ ttt(Mx[inx,inx]*c_ininN*Sy[iny,iny]',Mz[inz,Nz]) .+ ttt(Mx[inx,inx]*c_ininN*My[iny,iny]',Sz[inz,Nz]), ((Nx-2)*(Ny-2)*(Nz-2)))
        term_c_in0in = reshape(PermutedDimsArray(ttt(Sx[inx,inx]*c_in0in*Mz[inz,inz]',My[iny,1]) .+ ttt(Mx[inx,inx]*c_in0in*Mz[inz,inz]',Sy[iny,1]) .+ ttt(Mx[inx,inx]*c_in0in*Sz[inz,inz]',My[iny,1]),[1,3,2]), ((Nx-2)*(Nz-2)*(Ny-2)))
        term_c_inNin = reshape(PermutedDimsArray(ttt(Sx[inx,inx]*c_inNin*Mz[inz,inz]',My[iny,Ny]) .+ ttt(Mx[inx,inx]*c_inNin*Mz[inz,inz]',Sy[iny,Ny]) .+ ttt(Mx[inx,inx]*c_inNin*Sz[inz,inz]',My[iny,Ny]),[1,3,2]), ((Nx-2)*(Nz-2)*(Ny-2)))
        term_c_0inin = reshape(PermutedDimsArray(ttt(My[iny,iny]*c_0inin*Mz[inz,inz]',Sx[inx,1]) .+ ttt(Sy[iny,iny]*c_0inin*Mz[inz,inz]',Mx[inx,1]) .+ ttt(My[iny,iny]*c_0inin*Sz[inz,inz]',Mx[inx,1]),[3,1,2]), ((Nx-2)*(Ny-2)*(Nz-2)))
        term_c_Ninin = reshape(PermutedDimsArray(ttt(My[iny,iny]*c_Ninin*Mz[inz,inz]',Sx[inx,Nx]) .+ ttt(Sy[iny,iny]*c_Ninin*Mz[inz,inz]',Mx[inx,Nx]) .+ ttt(My[iny,iny]*c_Ninin*Sz[inz,inz]',Mx[inx,Nx]),[3,1,2]), ((Nx-2)*(Ny-2)*(Nz-2)))
        term_c_in00 = kron(Mz[inz,1],kron(My[iny,1],Sx[inx,inx]*c_in00)) .+ kron(Mz[inz,1],kron(Sy[iny,1],Mx[inx,inx]*c_in00)) .+ kron(Sz[inz,1],kron(My[iny,1],Mx[inx,inx]*c_in00))
        term_c_in0N = kron(Mz[inz,Nz],kron(My[iny,1],Sx[inx,inx]*c_in0N)) .+ kron(Mz[inz,Nz],kron(Sy[iny,1],Mx[inx,inx]*c_in0N)) .+ kron(Sz[inz,Nz],kron(My[iny,1],Mx[inx,inx]*c_in0N))
        term_c_inN0 = kron(Mz[inz,1],kron(My[iny,Ny],Sx[inx,inx]*c_inN0)) .+ kron(Mz[inz,1],kron(Sy[iny,Ny],Mx[inx,inx]*c_inN0)) .+ kron(Sz[inz,1],kron(My[iny,Ny],Mx[inx,inx]*c_inN0))
        term_c_inNN = kron(Mz[inz,Nz],kron(My[iny,Ny],Sx[inx,inx]*c_inNN)) .+ kron(Mz[inz,Nz],kron(Sy[iny,Ny],Mx[inx,inx]*c_inNN)) .+ kron(Sz[inz,Nz],kron(My[iny,Ny],Mx[inx,inx]*c_inNN))
        term_c_0in0 = kron(Mz[inz,1],kron(My[iny,iny]*c_0in0,Sx[inx,1])) .+ kron(Mz[inz,1],kron(Sy[iny,iny]*c_0in0,Mx[inx,1])) .+ kron(Sz[inz,1],kron(My[iny,iny]*c_0in0,Mx[inx,1]))
        term_c_0inN = kron(Mz[inz,Nz],kron(My[iny,iny]*c_0inN,Sx[inx,1])) .+ kron(Mz[inz,Nz],kron(Sy[iny,iny]*c_0inN,Mx[inx,1])) .+ kron(Sz[inz,Nz],kron(My[iny,iny]*c_0inN,Mx[inx,1]))
        term_c_Nin0 = kron(Mz[inz,1],kron(My[iny,iny]*c_Nin0,Sx[inx,Nx])) .+ kron(Mz[inz,1],kron(Sy[iny,iny]*c_Nin0,Mx[inx,Nx])) .+ kron(Sz[inz,1],kron(My[iny,iny]*c_Nin0,Mx[inx,Nx]))
        term_c_NinN = kron(Mz[inz,Nz],kron(My[iny,iny]*c_NinN,Sx[inx,Nx])) .+ kron(Mz[inz,Nz],kron(Sy[iny,iny]*c_NinN,Mx[inx,Nx])) .+ kron(Sz[inz,Nz],kron(My[iny,iny]*c_NinN,Mx[inx,Nx]))
        term_c_00in = kron(Mz[inz,inz]*c_00in,kron(My[iny,1],Sx[inx,1])) .+ kron(Mz[inz,inz]*c_00in,kron(Sy[iny,1],Mx[inx,1])) .+ kron(Sz[inz,inz]*c_00in,kron(My[iny,1],Mx[inx,1]))
        term_c_0Nin = kron(Mz[inz,inz]*c_0Nin,kron(My[iny,Ny],Sx[inx,1])) .+ kron(Mz[inz,inz]*c_0Nin,kron(Sy[iny,Ny],Mx[inx,1])) .+ kron(Sz[inz,inz]*c_0Nin,kron(My[iny,Ny],Mx[inx,1]))
        term_c_N0in = kron(Mz[inz,inz]*c_N0in,kron(My[iny,1],Sx[inx,Nx])) .+ kron(Mz[inz,inz]*c_N0in,kron(Sy[iny,1],Mx[inx,Nx])) .+ kron(Sz[inz,inz]*c_N0in,kron(My[iny,1],Mx[inx,Nx]))
        term_c_NNin = kron(Mz[inz,inz]*c_NNin,kron(My[iny,Ny],Sx[inx,Nx])) .+ kron(Mz[inz,inz]*c_NNin,kron(Sy[iny,Ny],Mx[inx,Nx])) .+ kron(Sz[inz,inz]*c_NNin,kron(My[iny,Ny],Mx[inx,Nx]))
        term_c_000 = c_000*(kron(Mz[inz,1],kron(My[iny,1],Sx[inx,1])) .+ kron(Mz[inz,1],kron(Sy[iny,1],Mx[inx,1])) .+ kron(Sz[inz,1],kron(My[iny,1],Mx[inx,1])))
        term_c_00N = c_00N*(kron(Mz[inz,Nz],kron(My[iny,1],Sx[inx,1])) .+ kron(Mz[inz,Nz],kron(Sy[iny,1],Mx[inx,1])) .+ kron(Sz[inz,Nz],kron(My[iny,1],Mx[inx,1])))
        term_c_0N0 = c_0N0*(kron(Mz[inz,1],kron(My[iny,Ny],Sx[inx,1])) .+ kron(Mz[inz,1],kron(Sy[iny,Ny],Mx[inx,1])) .+ kron(Sz[inz,1],kron(My[iny,Ny],Mx[inx,1])))
        term_c_N00 = c_N00*(kron(Mz[inz,1],kron(My[iny,1],Sx[inx,Nx])) .+ kron(Mz[inz,1],kron(Sy[iny,1],Mx[inx,Nx])) .+ kron(Sz[inz,1],kron(My[iny,1],Mx[inx,Nx])))
        term_c_0NN = c_0NN*(kron(Mz[inz,Nz],kron(My[iny,Ny],Sx[inx,1])) .+ kron(Mz[inz,Nz],kron(Sy[iny,Ny],Mx[inx,1])) .+ kron(Sz[inz,Nz],kron(My[iny,Ny],Mx[inx,1])))
        term_c_NN0 = c_NN0*(kron(Mz[inz,1],kron(My[iny,Ny],Sx[inx,Nx])) .+ kron(Mz[inz,1],kron(Sy[iny,Ny],Mx[inx,Nx])) .+ kron(Sz[inz,1],kron(My[iny,Ny],Mx[inx,Nx])))
        term_c_N0N = c_N0N*(kron(Mz[inz,Nz],kron(My[iny,1],Sx[inx,Nx])) .+ kron(Mz[inz,Nz],kron(Sy[iny,1],Mx[inx,Nx])) .+ kron(Sz[inz,Nz],kron(My[iny,1],Mx[inx,Nx])))
        term_c_NNN = c_NNN*(kron(Mz[inz,Nz],kron(My[iny,Ny],Sx[inx,Nx])) .+ kron(Mz[inz,Nz],kron(Sy[iny,Ny],Mx[inx,Nx])) .+ kron(Sz[inz,Nz],kron(My[iny,Ny],Mx[inx,Nx])))

        g = term_c_inin0 .+ term_c_ininN .+ term_c_in0in .+
            term_c_inNin .+ term_c_0inin .+ term_c_Ninin .+ 
            term_c_in00 .+ term_c_in0N .+ term_c_inN0 .+ term_c_inNN .+
            term_c_0in0 .+ term_c_0inN .+ term_c_Nin0 .+ term_c_NinN .+
            term_c_00in .+ term_c_0Nin .+ term_c_N0in .+ term_c_NNin .+
            term_c_000 .+ term_c_00N .+ term_c_0N0 .+ term_c_N00 .+
            term_c_0NN .+ term_c_NN0 .+ term_c_N0N .+ term_c_NNN

        g = reshape(g,(Nx-2,Ny-2,Nz-2))
        return g
    end

    function compute_boundterm_dynamical(c_inin0::AbstractArray{Float64,3},c_ininN::AbstractArray{Float64,3},c_in0in::AbstractArray{Float64,3},c_inNin::AbstractArray{Float64,3},
                                         c_0inin::AbstractArray{Float64,3},c_Ninin::AbstractArray{Float64,3},c_in00::AbstractArray{Float64,2},c_in0N::AbstractArray{Float64,2},
                                         c_inN0::AbstractArray{Float64,2},c_inNN::AbstractArray{Float64,2},c_0in0::AbstractArray{Float64,2},c_0inN::AbstractArray{Float64,2},
                                         c_Nin0::AbstractArray{Float64,2},c_NinN::AbstractArray{Float64,2},c_00in::AbstractArray{Float64,2},c_0Nin::AbstractArray{Float64,2},
                                         c_N0in::AbstractArray{Float64,2},c_NNin::AbstractArray{Float64,2},c_000::AbstractArray{Float64,1},c_00N::AbstractArray{Float64,1},
                                         c_0N0::AbstractArray{Float64,1},c_N00::AbstractArray{Float64,1},c_0NN::AbstractArray{Float64,1},c_N0N::AbstractArray{Float64,1},
                                         c_NN0::AbstractArray{Float64,1},c_NNN::AbstractArray{Float64,1},GalerkinMatrices::mySplines.GalerkinMatrices3D)
        
        Mx = GalerkinMatrices.Mcomp1_00
        My = GalerkinMatrices.Mcomp2_00
        Mz = GalerkinMatrices.Mcomp3_00

        r = size(c_inin0)[3]
        Nx = size(Mx)[1]
        Ny = size(My)[1]
        Nz = size(Mz)[1]
        inx = 2:Nx-1
        iny = 2:Ny-1 
        inz = 2:Nz-1 
        Mx_inin = view(Mx, inx, inx)
        My_inin = view(My, iny, iny)
        Mz_inin = view(Mz, inz, inz)
        Mx_in0 = view(Mx, inx, 1)
        Mx_inN = view(Mx, inx, Nx)
        My_in0 = view(My, iny, 1)
        My_inN = view(My, iny, Ny)
        Mz_in0 = view(Mz, inz, 1)
        Mz_inN = view(Mz, inz, Nz)

        TensorOperations.@tensor begin
            cMxMy_inin0[k1,k2,i] := c_inin0[l1,l2,i] * Mx_inin[k1,l1] * My_inin[k2,l2]
            cMxMy_ininN[k1,k2,i] := c_ininN[l1,l2,i] * Mx_inin[k1,l1] * My_inin[k2,l2]
            cMxMz_in0in[k1,k3,i] := c_in0in[l1,l3,i] * Mx_inin[k1,l1] * Mz_inin[k3,l3]
            cMxMz_inNin[k1,k3,i] := c_inNin[l1,l3,i] * Mx_inin[k1,l1] * Mz_inin[k3,l3]
            cMyMz_0inin[k2,k3,i] := c_0inin[l2,l3,i] * My_inin[k2,l2] * Mz_inin[k3,l3]
            cMyMz_Ninin[k2,k3,i] := c_Ninin[l2,l3,i] * My_inin[k2,l2] * Mz_inin[k3,l3]

            cMx_in00[k1,i] := c_in00[l1,i] * Mx_inin[k1,l1]
            cMx_in0N[k1,i] := c_in0N[l1,i] * Mx_inin[k1,l1]
            cMx_inN0[k1,i] := c_inN0[l1,i] * Mx_inin[k1,l1]
            cMx_inNN[k1,i] := c_inNN[l1,i] * Mx_inin[k1,l1]
            cMy_0in0[k2,i] := c_0in0[l2,i] * My_inin[k2,l2]
            cMy_0inN[k2,i] := c_0inN[l2,i] * My_inin[k2,l2]
            cMy_Nin0[k2,i] := c_Nin0[l2,i] * My_inin[k2,l2]
            cMy_NinN[k2,i] := c_NinN[l2,i] * My_inin[k2,l2]
            cMz_00in[k3,i] := c_00in[l3,i] * Mz_inin[k3,l3]
            cMz_0Nin[k3,i] := c_0Nin[l3,i] * Mz_inin[k3,l3]
            cMz_N0in[k3,i] := c_N0in[l3,i] * Mz_inin[k3,l3]
            cMz_NNin[k3,i] := c_NNin[l3,i] * Mz_inin[k3,l3]
        end

        Mx_in0 = reshape(Mx_in0,(Nx-2,1,1,1))
        Mx_inN = reshape(Mx_inN,(Nx-2,1,1,1))
        My_in0 = reshape(My_in0,(1,Ny-2,1,1))
        My_inN = reshape(My_inN,(1,Ny-2,1,1))
        Mz_in0 = reshape(Mz_in0,(1,1,Nz-2,1))
        Mz_inN = reshape(Mz_inN,(1,1,Nz-2,1))
        cMxMy_inin0 = reshape(cMxMy_inin0,(Nx-2,Ny-2,1,r))
        cMxMy_ininN = reshape(cMxMy_ininN,(Nx-2,Ny-2,1,r))
        cMxMz_in0in = reshape(cMxMz_in0in,(Nx-2,1,Nz-2,r))
        cMxMz_inNin = reshape(cMxMz_inNin,(Nx-2,1,Nz-2,r))
        cMyMz_0inin = reshape(cMyMz_0inin,(1,Ny-2,Nz-2,r))
        cMyMz_Ninin = reshape(cMyMz_Ninin,(1,Ny-2,Nz-2,r))
        cMx_in00 = reshape(cMx_in00,(Nx-2,1,1,r))
        cMx_in0N = reshape(cMx_in0N,(Nx-2,1,1,r))
        cMx_inN0 = reshape(cMx_inN0,(Nx-2,1,1,r))
        cMx_inNN = reshape(cMx_inNN,(Nx-2,1,1,r))
        cMy_0in0 = reshape(cMy_0in0,(1,Ny-2,1,r))
        cMy_0inN = reshape(cMy_0inN,(1,Ny-2,1,r))
        cMy_Nin0 = reshape(cMy_Nin0,(1,Ny-2,1,r))
        cMy_NinN = reshape(cMy_NinN,(1,Ny-2,1,r))
        cMz_00in = reshape(cMz_00in,(1,1,Nz-2,r))
        cMz_0Nin = reshape(cMz_0Nin,(1,1,Nz-2,r))
        cMz_N0in = reshape(cMz_N0in,(1,1,Nz-2,r))
        cMz_NNin = reshape(cMz_NNin,(1,1,Nz-2,r))
        c_000 = reshape(c_000,(1,1,1,r))
        c_00N = reshape(c_00N,(1,1,1,r))
        c_0N0 = reshape(c_0N0,(1,1,1,r))
        c_N00 = reshape(c_N00,(1,1,1,r))
        c_0NN = reshape(c_0NN,(1,1,1,r))
        c_NN0 = reshape(c_NN0,(1,1,1,r))
        c_N0N = reshape(c_N0N,(1,1,1,r))
        c_NNN = reshape(c_NNN,(1,1,1,r))

        term_c_inin0 = cMxMy_inin0 .* Mz_in0
        term_c_ininN = cMxMy_ininN .* Mz_inN
        term_c_in0in = cMxMz_in0in .* My_in0
        term_c_inNin = cMxMz_inNin .* My_inN
        term_c_0inin = cMyMz_0inin .* Mx_in0
        term_c_Ninin = cMyMz_Ninin .* Mx_inN
        term_c_in00 = cMx_in00 .* My_in0 .* Mz_in0
        term_c_in0N = cMx_in0N .* My_in0 .* Mz_inN
        term_c_inN0 = cMx_inN0 .* My_inN .* Mz_in0
        term_c_inNN = cMx_inNN .* My_inN .* Mz_inN
        term_c_0in0 = cMy_0in0 .* Mx_in0 .* Mz_in0
        term_c_0inN = cMy_0inN .* Mx_in0 .* Mz_inN
        term_c_Nin0 = cMy_Nin0 .* Mx_inN .* Mz_in0
        term_c_NinN = cMy_NinN .* Mx_inN .* Mz_inN
        term_c_00in = cMz_00in .* Mx_in0 .* My_in0
        term_c_0Nin = cMz_0Nin .* Mx_in0 .* My_inN
        term_c_N0in = cMz_N0in .* Mx_inN .* My_in0
        term_c_NNin = cMz_NNin .* Mx_inN .* My_inN
        term_c_000 = c_000 .* Mx_in0 .* My_in0 .* Mz_in0
        term_c_00N = c_00N .* Mx_in0 .* My_in0 .* Mz_inN
        term_c_0N0 = c_0N0 .* Mx_in0 .* My_inN .* Mz_in0
        term_c_N00 = c_N00 .* Mx_inN .* My_in0 .* Mz_in0
        term_c_0NN = c_0NN .* Mx_in0 .* My_inN .* Mz_inN
        term_c_NN0 = c_NN0 .* Mx_inN .* My_inN .* Mz_in0
        term_c_N0N = c_N0N .* Mx_inN .* My_in0 .* Mz_inN
        term_c_NNN = c_NNN .* Mx_inN .* My_inN .* Mz_inN

        g = term_c_inin0 .+ term_c_ininN .+ term_c_in0in .+
            term_c_inNin .+ term_c_0inin .+ term_c_Ninin .+ 
            term_c_in00 .+ term_c_in0N .+ term_c_inN0 .+ term_c_inNN .+
            term_c_0in0 .+ term_c_0inN .+ term_c_Nin0 .+ term_c_NinN .+
            term_c_00in .+ term_c_0Nin .+ term_c_N0in .+ term_c_NNin .+
            term_c_000 .+ term_c_00N .+ term_c_0N0 .+ term_c_N00 .+
            term_c_0NN .+ term_c_NN0 .+ term_c_N0N .+ term_c_NNN

        return g
    end

end