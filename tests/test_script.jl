using PyPlot
using LinearAlgebra
using SparseArrays
using TensorToolbox
using TensorOperations
using FFTW
using BSplineKit
using Polynomials
using SpecialPolynomials
using FastGaussQuadrature
using Trapz
using Test
using JLD
include("../splines.jl")
include("../structs.jl")
include("../fourier.jl")
include("../derivatives.jl")
include("../innerproducts.jl")
include("../coefficients.jl")
include("../helperfuncs.jl")
include("../initialize.jl")
include("../integrators.jl")
include("../inhomodirichlet.jl")
include("../twoparticle3D.jl")

tolerance = 1e-12

v_max = 8.0; v_min = -v_max
vx_min = v_min; vx_max = v_max
vy_min = v_min; vy_max = v_max
vz_min = v_min; vz_max = v_max

Nv_knots = 9
Nvx_knots = Nv_knots
Nvy_knots = Nv_knots
Nvz_knots = Nv_knots
splineorder = 3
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
BoundaryTensorsHessPsi = InhomoDirichlet.load_boundarytensors_hesspsi(BSplines_v,boundtensors_loadpath,splineorder,v_max)

# Boundary tensors for each component of the gradient of phi
Tgradphi1_xy0 = BoundaryTensorsGradPhi.Tgradphi1_xy0;   Tgradphi2_xy0 = BoundaryTensorsGradPhi.Tgradphi2_xy0;   Tgradphi3_xy0 = BoundaryTensorsGradPhi.Tgradphi3_xy0
Tgradphi1_xyN = BoundaryTensorsGradPhi.Tgradphi1_xyN;   Tgradphi2_xyN = BoundaryTensorsGradPhi.Tgradphi2_xyN;   Tgradphi3_xyN = BoundaryTensorsGradPhi.Tgradphi3_xyN
Tgradphi1_x0z = BoundaryTensorsGradPhi.Tgradphi1_x0z;   Tgradphi2_x0z = BoundaryTensorsGradPhi.Tgradphi2_x0z;   Tgradphi3_x0z = BoundaryTensorsGradPhi.Tgradphi3_x0z
Tgradphi1_xNz = BoundaryTensorsGradPhi.Tgradphi1_xNz;   Tgradphi2_xNz = BoundaryTensorsGradPhi.Tgradphi2_xNz;   Tgradphi3_xNz = BoundaryTensorsGradPhi.Tgradphi3_xNz
Tgradphi1_0yz = BoundaryTensorsGradPhi.Tgradphi1_0yz;   Tgradphi2_0yz = BoundaryTensorsGradPhi.Tgradphi2_0yz;   Tgradphi3_0yz = BoundaryTensorsGradPhi.Tgradphi3_0yz
Tgradphi1_Nyz = BoundaryTensorsGradPhi.Tgradphi1_Nyz;   Tgradphi2_Nyz = BoundaryTensorsGradPhi.Tgradphi2_Nyz;   Tgradphi3_Nyz = BoundaryTensorsGradPhi.Tgradphi3_Nyz

# Boundary tensors for each component of the hessian of psi
Thesspsi11_xy0 = BoundaryTensorsHessPsi.Thesspsi11_xy0;     Thesspsi21_xy0 = BoundaryTensorsHessPsi.Thesspsi21_xy0;     Thesspsi31_xy0 = BoundaryTensorsHessPsi.Thesspsi31_xy0
Thesspsi11_xyN = BoundaryTensorsHessPsi.Thesspsi11_xyN;     Thesspsi21_xyN = BoundaryTensorsHessPsi.Thesspsi21_xyN;     Thesspsi31_xyN = BoundaryTensorsHessPsi.Thesspsi31_xyN
Thesspsi11_x0z = BoundaryTensorsHessPsi.Thesspsi11_x0z;     Thesspsi21_x0z = BoundaryTensorsHessPsi.Thesspsi21_x0z;     Thesspsi31_x0z = BoundaryTensorsHessPsi.Thesspsi31_x0z
Thesspsi11_xNz = BoundaryTensorsHessPsi.Thesspsi11_xNz;     Thesspsi21_xNz = BoundaryTensorsHessPsi.Thesspsi21_xNz;     Thesspsi31_xNz = BoundaryTensorsHessPsi.Thesspsi31_xNz
Thesspsi11_0yz = BoundaryTensorsHessPsi.Thesspsi11_0yz;     Thesspsi21_0yz = BoundaryTensorsHessPsi.Thesspsi21_0yz;     Thesspsi31_0yz = BoundaryTensorsHessPsi.Thesspsi31_0yz
Thesspsi11_Nyz = BoundaryTensorsHessPsi.Thesspsi11_Nyz;     Thesspsi21_Nyz = BoundaryTensorsHessPsi.Thesspsi21_Nyz;     Thesspsi31_Nyz = BoundaryTensorsHessPsi.Thesspsi31_Nyz
Thesspsi12_xy0 = BoundaryTensorsHessPsi.Thesspsi12_xy0;     Thesspsi22_xy0 = BoundaryTensorsHessPsi.Thesspsi22_xy0;     Thesspsi32_xy0 = BoundaryTensorsHessPsi.Thesspsi32_xy0
Thesspsi12_xyN = BoundaryTensorsHessPsi.Thesspsi12_xyN;     Thesspsi22_xyN = BoundaryTensorsHessPsi.Thesspsi22_xyN;     Thesspsi32_xyN = BoundaryTensorsHessPsi.Thesspsi32_xyN
Thesspsi12_x0z = BoundaryTensorsHessPsi.Thesspsi12_x0z;     Thesspsi22_x0z = BoundaryTensorsHessPsi.Thesspsi22_x0z;     Thesspsi32_x0z = BoundaryTensorsHessPsi.Thesspsi32_x0z
Thesspsi12_xNz = BoundaryTensorsHessPsi.Thesspsi12_xNz;     Thesspsi22_xNz = BoundaryTensorsHessPsi.Thesspsi22_xNz;     Thesspsi32_xNz = BoundaryTensorsHessPsi.Thesspsi32_xNz
Thesspsi12_0yz = BoundaryTensorsHessPsi.Thesspsi12_0yz;     Thesspsi22_0yz = BoundaryTensorsHessPsi.Thesspsi22_0yz;     Thesspsi32_0yz = BoundaryTensorsHessPsi.Thesspsi32_0yz
Thesspsi12_Nyz = BoundaryTensorsHessPsi.Thesspsi12_Nyz;     Thesspsi22_Nyz = BoundaryTensorsHessPsi.Thesspsi22_Nyz;     Thesspsi32_Nyz = BoundaryTensorsHessPsi.Thesspsi32_Nyz
Thesspsi13_xy0 = BoundaryTensorsHessPsi.Thesspsi13_xy0;     Thesspsi23_xy0 = BoundaryTensorsHessPsi.Thesspsi23_xy0;     Thesspsi33_xy0 = BoundaryTensorsHessPsi.Thesspsi33_xy0
Thesspsi13_xyN = BoundaryTensorsHessPsi.Thesspsi13_xyN;     Thesspsi23_xyN = BoundaryTensorsHessPsi.Thesspsi23_xyN;     Thesspsi33_xyN = BoundaryTensorsHessPsi.Thesspsi33_xyN
Thesspsi13_x0z = BoundaryTensorsHessPsi.Thesspsi13_x0z;     Thesspsi23_x0z = BoundaryTensorsHessPsi.Thesspsi23_x0z;     Thesspsi33_x0z = BoundaryTensorsHessPsi.Thesspsi33_x0z
Thesspsi13_xNz = BoundaryTensorsHessPsi.Thesspsi13_xNz;     Thesspsi23_xNz = BoundaryTensorsHessPsi.Thesspsi23_xNz;     Thesspsi33_xNz = BoundaryTensorsHessPsi.Thesspsi33_xNz
Thesspsi13_0yz = BoundaryTensorsHessPsi.Thesspsi13_0yz;     Thesspsi23_0yz = BoundaryTensorsHessPsi.Thesspsi23_0yz;     Thesspsi33_0yz = BoundaryTensorsHessPsi.Thesspsi33_0yz
Thesspsi13_Nyz = BoundaryTensorsHessPsi.Thesspsi13_Nyz;     Thesspsi23_Nyz = BoundaryTensorsHessPsi.Thesspsi23_Nyz;     Thesspsi33_Nyz = BoundaryTensorsHessPsi.Thesspsi33_Nyz

### Symmetry tests for gradient of phi ###

# Tgradphi1_xy{0,N}[k1,k2,l1,l2,l3] == Tgradphi2_xy{0,N}[k2,k1,l2,l1,l3] == Tgradphi3_{0,N}yz[k2,k1,l3,l2,l1]
symerror_gradphi1_xy0_xyswap = maximum(abs.(Tgradphi1_xy0 .- permutedims(Tgradphi2_xy0,[2,1,4,3,5])))
symerror_gradphi1_xyN_xyswap = maximum(abs.(Tgradphi1_xyN .- permutedims(Tgradphi2_xyN,[2,1,4,3,5])))
symerror_gradphi1_xy0_xzswap = maximum(abs.(Tgradphi1_xy0 .- permutedims(Tgradphi3_0yz,[2,1,5,4,3])))
symerror_gradphi1_xyN_xzswap = maximum(abs.(Tgradphi1_xyN .- permutedims(Tgradphi3_Nyz,[2,1,5,4,3])))
@test symerror_gradphi1_xy0_xyswap < tolerance
@test symerror_gradphi1_xyN_xyswap < tolerance
@test symerror_gradphi1_xy0_xzswap < tolerance
@test symerror_gradphi1_xyN_xzswap < tolerance

# Tgradphi1_x{0,N}z[k1,k3,l1,l2,l3] == Tgradphi2_{0,N}yz[k1,k3,l2,l1,l3] == Tgradphi3_x{0,N}z[k3,k1,l3,l2,l1]
symerror_gradphi1_x0z_xyswap = maximum(abs.(Tgradphi1_x0z .- permutedims(Tgradphi2_0yz,[1,2,4,3,5])))
symerror_gradphi1_xNz_xyswap = maximum(abs.(Tgradphi1_xNz .- permutedims(Tgradphi2_Nyz,[1,2,4,3,5])))
symerror_gradphi1_x0z_xzswap = maximum(abs.(Tgradphi1_x0z .- permutedims(Tgradphi3_x0z,[2,1,5,4,3])))
symerror_gradphi1_xNz_xzswap = maximum(abs.(Tgradphi1_xNz .- permutedims(Tgradphi3_xNz,[2,1,5,4,3])))
@test symerror_gradphi1_x0z_xyswap < tolerance
@test symerror_gradphi1_xNz_xyswap < tolerance
@test symerror_gradphi1_x0z_xzswap < tolerance
@test symerror_gradphi1_xNz_xzswap < tolerance

# Tgradphi1_{0,N}yz[k2,k3,l1,l2,l3] == Tgradphi2_x{0,N}z[k2,k3,l2,l1,l3] == Tgradphi3_xy{0,N}[k3,k2,l3,l2,l1]
symerror_gradphi1_0yz_xyswap = maximum(abs.(Tgradphi1_0yz .- permutedims(Tgradphi2_x0z,[1,2,4,3,5])))
symerror_gradphi1_Nyz_xyswap = maximum(abs.(Tgradphi1_Nyz .- permutedims(Tgradphi2_xNz,[1,2,4,3,5])))
symerror_gradphi1_0yz_xzswap = maximum(abs.(Tgradphi1_0yz .- permutedims(Tgradphi3_xy0,[2,1,5,4,3])))
symerror_gradphi1_Nyz_xzswap = maximum(abs.(Tgradphi1_Nyz .- permutedims(Tgradphi3_xyN,[2,1,5,4,3])))
@test symerror_gradphi1_0yz_xyswap < tolerance
@test symerror_gradphi1_Nyz_xyswap < tolerance
@test symerror_gradphi1_0yz_xzswap < tolerance
@test symerror_gradphi1_Nyz_xzswap < tolerance

### Symmetry tests for hessian of psi ###

# Thesspsi11_xy{0,N}[k1,k2,l1,l2,l3] == Thesspsi22_xy{0,N}[k2,k1,l2,l1,l3] == Thesspsi33_{0,N}yz[k2,k1,l3,l2,l1]
symerror_hesspsi11_xy0_xyswap = maximum(abs.(Thesspsi11_xy0 .- permutedims(Thesspsi22_xy0,[2,1,4,3,5])))
symerror_hesspsi11_xyN_xyswap = maximum(abs.(Thesspsi11_xyN .- permutedims(Thesspsi22_xyN,[2,1,4,3,5])))
symerror_hesspsi11_xy0_xzswap = maximum(abs.(Thesspsi11_xy0 .- permutedims(Thesspsi33_0yz,[2,1,5,4,3])))
symerror_hesspsi11_xyN_xzswap = maximum(abs.(Thesspsi11_xyN .- permutedims(Thesspsi33_Nyz,[2,1,5,4,3])))
@test symerror_hesspsi11_xy0_xyswap < tolerance
@test symerror_hesspsi11_xyN_xyswap < tolerance
@test symerror_hesspsi11_xy0_xzswap < tolerance
@test symerror_hesspsi11_xyN_xzswap < tolerance

# Thesspsi11_x{0,N}z[k1,k3,l1,l2,l3] == Thesspsi22_{0,N}yz[k1,k3,l2,l1,l3] == Thesspsi33_x{0,N}z[k3,k1,l3,l2,l1]
symerror_hesspsi11_x0z_xyswap = maximum(abs.(Thesspsi11_x0z .- permutedims(Thesspsi22_0yz,[1,2,4,3,5])))
symerror_hesspsi11_xNz_xyswap = maximum(abs.(Thesspsi11_xNz .- permutedims(Thesspsi22_Nyz,[1,2,4,3,5])))
symerror_hesspsi11_x0z_xzswap = maximum(abs.(Thesspsi11_x0z .- permutedims(Thesspsi33_x0z,[2,1,5,4,3])))
symerror_hesspsi11_xNz_xzswap = maximum(abs.(Thesspsi11_xNz .- permutedims(Thesspsi33_xNz,[2,1,5,4,3])))
@test symerror_hesspsi11_x0z_xyswap < tolerance
@test symerror_hesspsi11_xNz_xyswap < tolerance
@test symerror_hesspsi11_x0z_xzswap < tolerance
@test symerror_hesspsi11_xNz_xzswap < tolerance

# Thesspsi11_{0,N}yz[k2,k3,l1,l2,l3] == Thesspsi22_x{0,N}z[k2,k3,l2,l1,l3] == Thesspsi33_xy{0,N}[k3,k2,l3,l2,l1]
symerror_hesspsi11_0yz_xyswap = maximum(abs.(Thesspsi11_0yz .- permutedims(Thesspsi22_x0z,[1,2,4,3,5])))
symerror_hesspsi11_Nyz_xyswap = maximum(abs.(Thesspsi11_Nyz .- permutedims(Thesspsi22_xNz,[1,2,4,3,5])))
symerror_hesspsi11_0yz_xzswap = maximum(abs.(Thesspsi11_0yz .- permutedims(Thesspsi33_xy0,[2,1,5,4,3])))
symerror_hesspsi11_Nyz_xzswap = maximum(abs.(Thesspsi11_Nyz .- permutedims(Thesspsi33_xyN,[2,1,5,4,3])))
@test symerror_hesspsi11_0yz_xyswap < tolerance
@test symerror_hesspsi11_Nyz_xyswap < tolerance
@test symerror_hesspsi11_0yz_xzswap < tolerance
@test symerror_hesspsi11_Nyz_xzswap < tolerance

# Thesspsi12_xy{0,N}[k1,k2,l1,l2,l3] == Thesspsi21_xy{0,N}[k2,k1,l2,l1,l3] == Thesspsi32_{0,N}yz[k2,k1,l3,l2,l1]
symerror_hesspsi12_xy0_xyswap = maximum(abs.(Thesspsi12_xy0 .- permutedims(Thesspsi21_xy0,[2,1,4,3,5])))
symerror_hesspsi12_xyN_xyswap = maximum(abs.(Thesspsi12_xyN .- permutedims(Thesspsi21_xyN,[2,1,4,3,5])))
symerror_hesspsi12_xy0_xzswap = maximum(abs.(Thesspsi12_xy0 .- permutedims(Thesspsi32_0yz,[2,1,5,4,3])))
symerror_hesspsi12_xyN_xzswap = maximum(abs.(Thesspsi12_xyN .- permutedims(Thesspsi32_Nyz,[2,1,5,4,3])))
@test symerror_hesspsi12_xy0_xyswap < tolerance
@test symerror_hesspsi12_xyN_xyswap < tolerance
@test symerror_hesspsi12_xy0_xzswap < tolerance
@test symerror_hesspsi12_xyN_xzswap < tolerance

# Thesspsi12_x{0,N}z[k1,k3,l1,l2,l3] == Thesspsi21_{0,N}yz[k1,k3,l2,l1,l3] == Thesspsi32_x{0,N}z[k3,k1,l3,l2,l1]
symerror_hesspsi12_x0z_xyswap = maximum(abs.(Thesspsi12_x0z .- permutedims(Thesspsi21_0yz,[1,2,4,3,5])))
symerror_hesspsi12_xNz_xyswap = maximum(abs.(Thesspsi12_xNz .- permutedims(Thesspsi21_Nyz,[1,2,4,3,5])))
symerror_hesspsi12_x0z_xzswap = maximum(abs.(Thesspsi12_x0z .- permutedims(Thesspsi32_x0z,[2,1,5,4,3])))
symerror_hesspsi12_xNz_xzswap = maximum(abs.(Thesspsi12_xNz .- permutedims(Thesspsi32_xNz,[2,1,5,4,3])))
@test symerror_hesspsi12_x0z_xyswap < tolerance
@test symerror_hesspsi12_xNz_xyswap < tolerance
@test symerror_hesspsi12_x0z_xzswap < tolerance
@test symerror_hesspsi12_xNz_xzswap < tolerance

# Thesspsi12_{0,N}yz[k2,k3,l1,l2,l3] == Thesspsi21_x{0,N}z[k2,k3,l2,l1,l3] == Thesspsi32_xy{0,N}[k3,k2,l3,l2,l1]
symerror_hesspsi12_0yz_xyswap = maximum(abs.(Thesspsi12_0yz .- permutedims(Thesspsi21_x0z,[1,2,4,3,5])))
symerror_hesspsi12_Nyz_xyswap = maximum(abs.(Thesspsi12_Nyz .- permutedims(Thesspsi21_xNz,[1,2,4,3,5])))
symerror_hesspsi12_0yz_xzswap = maximum(abs.(Thesspsi12_0yz .- permutedims(Thesspsi32_xy0,[2,1,5,4,3])))
symerror_hesspsi12_Nyz_xzswap = maximum(abs.(Thesspsi12_Nyz .- permutedims(Thesspsi32_xyN,[2,1,5,4,3])))
@test symerror_hesspsi12_0yz_xyswap < tolerance
@test symerror_hesspsi12_Nyz_xyswap < tolerance
@test symerror_hesspsi12_0yz_xzswap < tolerance
@test symerror_hesspsi12_Nyz_xzswap < tolerance

# Thesspsi13_xy{0,N}[k1,k2,l1,l2,l3] == Thesspsi23_xy{0,N}[k2,k1,l2,l1,l3] == Thesspsi31_{0,N}yz[k2,k1,l3,l2,l1]
symerror_hesspsi13_xy0_xyswap = maximum(abs.(Thesspsi13_xy0 .- permutedims(Thesspsi23_xy0,[2,1,4,3,5])))
symerror_hesspsi13_xyN_xyswap = maximum(abs.(Thesspsi13_xyN .- permutedims(Thesspsi23_xyN,[2,1,4,3,5])))
symerror_hesspsi13_xy0_xzswap = maximum(abs.(Thesspsi13_xy0 .- permutedims(Thesspsi31_0yz,[2,1,5,4,3])))
symerror_hesspsi13_xyN_xzswap = maximum(abs.(Thesspsi13_xyN .- permutedims(Thesspsi31_Nyz,[2,1,5,4,3])))
@test symerror_hesspsi13_xy0_xyswap < tolerance
@test symerror_hesspsi13_xyN_xyswap < tolerance
@test symerror_hesspsi13_xy0_xzswap < tolerance
@test symerror_hesspsi13_xyN_xzswap < tolerance

# Thesspsi13_x{0,N}z[k1,k3,l1,l2,l3] == Thesspsi23_{0,N}yz[k1,k3,l2,l1,l3] == Thesspsi31_x{0,N}z[k3,k1,l3,l2,l1]
symerror_hesspsi13_x0z_xyswap = maximum(abs.(Thesspsi13_x0z .- permutedims(Thesspsi23_0yz,[1,2,4,3,5])))
symerror_hesspsi13_xNz_xyswap = maximum(abs.(Thesspsi13_xNz .- permutedims(Thesspsi23_Nyz,[1,2,4,3,5])))
symerror_hesspsi13_x0z_xzswap = maximum(abs.(Thesspsi13_x0z .- permutedims(Thesspsi31_x0z,[2,1,5,4,3])))
symerror_hesspsi13_xNz_xzswap = maximum(abs.(Thesspsi13_xNz .- permutedims(Thesspsi31_xNz,[2,1,5,4,3])))
@test symerror_hesspsi13_x0z_xyswap < tolerance
@test symerror_hesspsi13_xNz_xyswap < tolerance
@test symerror_hesspsi13_x0z_xzswap < tolerance
@test symerror_hesspsi13_xNz_xzswap < tolerance

# Thesspsi13_{0,N}yz[k2,k3,l1,l2,l3] == Thesspsi23_x{0,N}z[k2,k3,l2,l1,l3] == Thesspsi31_xy{0,N}[k3,k2,l3,l2,l1]
symerror_hesspsi13_0yz_xyswap = maximum(abs.(Thesspsi13_0yz .- permutedims(Thesspsi23_x0z,[1,2,4,3,5])))
symerror_hesspsi13_Nyz_xyswap = maximum(abs.(Thesspsi13_Nyz .- permutedims(Thesspsi23_xNz,[1,2,4,3,5])))
symerror_hesspsi13_0yz_xzswap = maximum(abs.(Thesspsi13_0yz .- permutedims(Thesspsi31_xy0,[2,1,5,4,3])))
symerror_hesspsi13_Nyz_xzswap = maximum(abs.(Thesspsi13_Nyz .- permutedims(Thesspsi31_xyN,[2,1,5,4,3])))
@test symerror_hesspsi13_0yz_xyswap < tolerance
@test symerror_hesspsi13_Nyz_xyswap < tolerance
@test symerror_hesspsi13_0yz_xzswap < tolerance
@test symerror_hesspsi13_Nyz_xzswap < tolerance