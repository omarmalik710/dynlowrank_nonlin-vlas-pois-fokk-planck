module BoundaryTensorsTests
    using ..Test
    using ..LinearAlgebra
    using ..BSplineKit
    using ..FastGaussQuadrature
    using ..Structs
    using ..Initialize
    using ..mySplines
    using ..InhomoDirichlet
    using ..TwoParticle

    # The boundary tensors of the six faces are computed by quadrature for a small number of B-splines (no files needed).
    # Checks the multithreaded quadrature, the symmetries of the faces, and that the boundary coefficients of the
    # Rosenbluth potentials agree between the three ways of storing the tensors (all faces, two faces, one face)
    runtests_boundtensors3D(splineorder::Int64,v_max::Float64,Nv_knots::Int64;tolerance=1e-12::Float64) = @testset verbose = true "[3D] TESTS FOR BOUNDARY TENSORS, 'splineorder' = $(splineorder), 'v_max' = $(v_max), 'Nv_knots' = $(Nv_knots)" begin

        v_min = -v_max
        boundconds = Nothing()
        BSplines_v = Initialize.init_bsplines(v_min,v_max,Nv_knots,splineorder,
                                              v_min,v_max,Nv_knots,splineorder,
                                              v_min,v_max,Nv_knots,splineorder,
                                              boundconds,boundconds,boundconds)
        GalerkinMatrices_v = mySplines.compute_galerkin_matrices(BSplines_v)
        bsplinesv = BSplines_v.bsplines_comp1
        N = bsplinesv.B.N
        (v_quad,v_weights) = gausslegendre(cld(2*splineorder-1,2))
        bsplines5 = ntuple(_->bsplinesv,5)
        quadpoints5 = ntuple(_->v_quad,5)
        quadweights5 = ntuple(_->v_weights,5)
        derivs5 = ntuple(_->Derivative(0),5)
        # Relative error in the maximum norm
        relerror(A,B) = maximum(abs.(A.-B))/maximum(abs.(B))

        # Tensor T[lp,l,k1,k2,k3] of one face by multithreaded quadrature; integfunc is the kernel on this face
        function compute_tensor(integfunc::Function)
            T = zeros(N,N,N,N,N)
            mySplines.integrate_bsplines_gaussquad2_threaded!(T,integfunc,bsplines5,quadpoints5,quadweights5,derivs5)
            return T
        end

        r = 2
        incoefs = [sin(n1 + 2*n2 + 3*n3*k) for n1 = 1:N, n2 = 1:N, n3 = 1:N, k = 1:r] # no symmetries

        for (name,kernel) in (("phi",TwoParticle.phi_kernel),("psi",TwoParticle.psi_kernel))
            @testset "$(name)" begin
                # kernel(v,w) on the faces v_z = vb, v_y = vb and v_x = vb, where w = (x2,y2,z2)
                face_xy(vb) = (x1::Vector{Float64},y1::Vector{Float64},x2::Vector{Float64},y2::Vector{Float64},z2::Vector{Float64}) -> kernel(x1,y1,vb,x2,y2,z2,0.0)
                face_xz(vb) = (x1::Vector{Float64},z1::Vector{Float64},x2::Vector{Float64},y2::Vector{Float64},z2::Vector{Float64}) -> kernel(x1,vb,z1,x2,y2,z2,0.0)
                face_yz(vb) = (y1::Vector{Float64},z1::Vector{Float64},x2::Vector{Float64},y2::Vector{Float64},z2::Vector{Float64}) -> kernel(vb,y1,z1,x2,y2,z2,0.0)
                T_xy0 = compute_tensor(face_xy(v_min)); T_xyN = compute_tensor(face_xy(v_max))
                T_x0z = compute_tensor(face_xz(v_min)); T_xNz = compute_tensor(face_xz(v_max))
                T_0yz = compute_tensor(face_yz(v_min)); T_Nyz = compute_tensor(face_yz(v_max))

                # Multithreaded quadrature == serial quadrature
                T_serial = mySplines.integrate_bsplines_gaussquad2(face_xy(v_min),bsplines5,quadpoints5,quadweights5)
                @test relerror(T_xy0,T_serial) < tolerance

                # T_xyN[lp,l,k1,k2,k3] == T_xy0[lp,l,k1,k2,N+1-k3]
                @test relerror(T_xyN,T_xy0[:,:,:,:,N:-1:1]) < tolerance
                # T_x{0,N}z[lp,l,k1,k2,k3] == T_xy{0,N}[lp,l,k1,k3,k2]
                @test relerror(T_x0z,permutedims(T_xy0,[1,2,3,5,4])) < tolerance
                @test relerror(T_xNz,permutedims(T_xyN,[1,2,3,5,4])) < tolerance
                # T_{0,N}yz[lp,l,k1,k2,k3] == T_xy{0,N}[l,lp,k3,k2,k1]
                @test relerror(T_0yz,permutedims(T_xy0,[2,1,5,4,3])) < tolerance
                @test relerror(T_Nyz,permutedims(T_xyN,[2,1,5,4,3])) < tolerance

                c = -1.0
                (c_nosymm,c_symm,c_face) = (zeros(N,N,N,r),zeros(N,N,N,r),zeros(N,N,N,r))
                InhomoDirichlet.compute_boundcoefs!(c_nosymm,incoefs,InhomoDirichlet.BoundaryTensors3D_Rosbluth_NoSymm(T_xy0,T_xyN,T_x0z,T_xNz,T_0yz,T_Nyz),GalerkinMatrices_v,c)
                InhomoDirichlet.compute_boundcoefs!(c_symm,incoefs,InhomoDirichlet.BoundaryTensors3D_Rosbluth_Symm(T_xy0,T_xyN),GalerkinMatrices_v,c)
                InhomoDirichlet.compute_boundcoefs!(c_face,incoefs,InhomoDirichlet.BoundaryTensors3D_Rosbluth_Face(T_xy0),GalerkinMatrices_v,c)
                @test maximum(abs.(c_nosymm)) > 0.0
                @test relerror(c_symm,c_nosymm) < 1e-10
                @test relerror(c_face,c_nosymm) < 1e-10
            end
        end
    end
end
