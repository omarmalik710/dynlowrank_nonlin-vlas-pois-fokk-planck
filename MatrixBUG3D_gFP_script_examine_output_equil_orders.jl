# Plots for Experiment 1 (equilibrium) with various B-spline orders k: distance to the equilibrium state, mass and rank.
#
# Required runs of MatrixBUG3D_gFP_script.jl (testcase = 0): (splineorder,knots) = (3,29), (4,28), (5,27), (6,26), i.e.
# Nv = 30 B-splines, knudsInv = 4*pi
using PyPlot
using BSplineKit
using LinearAlgebra
using TensorToolbox
using TensorOperations
using Polynomials
using SpecialPolynomials
using Trapz
using FastGaussQuadrature
using SparseArrays
using FFTW
using JLD
include("./splines.jl")
include("./structs.jl")
include("./fourier.jl")
include("./innerproducts.jl")
include("./coefficients.jl")
include("./helperfuncs.jl")
include("./initialize.jl")

# Directories of the simulation results and of the figures (adapt, or set the environment variables)
saveddata_path = get(ENV,"SAVEDDATA_DIR",joinpath(@__DIR__,"saveddata"))
figures_path = get(ENV,"FIGURES_DIR",joinpath(@__DIR__,"figs"))
mkpath(figures_path)

# Equilibrium state f_eq(v) (constant in x)
function compute_fequil(vx::Vector{Float64},vy::Vector{Float64},vz::Vector{Float64},m::Float64,T::Float64)
    vx = reshape(vx,(length(vx),1,1))
    vy = reshape(vy,(1,length(vy),1))
    vz = reshape(vz,(1,1,length(vz)))
    feq = (0.5*m/(pi*T))^(1.5)*exp.(-(0.5*m/T)*(vx.^2 .+ vy.^2 .+ vz.^2))
    return feq
end

testname = "equilibrium"
mequil = 1.0
Tequil = 33/16
truncsvd_tol = 1e-6
cg_tol = 1e-5
v_max = 8.0; v_min = -v_max
Nx = 32
knudsInv = 4*pi
splineorders = [3,4,5,6]
num_orders = length(splineorders)
Nv = 30

time_final = 250
dt = 0.02
Nt = 12500
timestamps = collect(0:100:Nt)
timestamps[1] = 1
num_timestamps = length(timestamps)

Nv_eval = 61
v_eval = collect(range(v_min,v_max,length=Nv_eval))
fequil = compute_fequil(v_eval,v_eval,v_eval,mequil,Tequil)

masses = zeros((Nt,num_orders))
ranks = zeros(Int64,(Nt,num_orders))
equilerrors_Linf = zeros((num_timestamps,num_orders))
legendtexts = String[]
for i = 1:num_orders
    splineorder = splineorders[i]
    Nv_knots = Nv - splineorder + 2
    push!(legendtexts, "\$k\$ = $(splineorder)")

    BSplines_v = Initialize.init_bsplines(v_min,v_max,Nv_knots,splineorder,
                                          v_min,v_max,Nv_knots,splineorder,
                                          v_min,v_max,Nv_knots,splineorder,
                                          Nothing(),Nothing(),Nothing())
    Bv = mySplines.compute_evaluation_matrices(v_eval,v_eval,v_eval,BSplines_v).Bcomp1

    loadpath = "$(saveddata_path)/$(testname)_rosbluth_adaptrank_order$(splineorder)_vmax$(v_max)_Nx$(Nx)$(Nx)$(Nx)_Nvknots$(Nv_knots)$(Nv_knots)$(Nv_knots)_T$(time_final)_dt$(dt)_knudsInv$(knudsInv/pi)pi_tolrank$(truncsvd_tol)_tolcg$(cg_tol)"
    isdir(loadpath) || error("No simulation results in $(loadpath). Set SAVEDDATA_DIR to the directory of the results, see README.md")
    masses[:,i] = load("$(loadpath)/masses.jld")["data"]
    ranks[:,i] = load("$(loadpath)/ranks.jld")["data"]
    fMu_vprojcoefs = load("$(loadpath)/fMu_vprojcoefs_timestamps.jld")["data"]

    # Projection of f onto v-space
    TensorOperations.@tensor fMu_vproj[n1,n2,n3,t] := fMu_vprojcoefs[l1,l2,l3,t] * Bv[n1,l1] * Bv[n2,l2] * Bv[n3,l3]
    equilerrors_Linf[:,i] = maximum(abs.(fMu_vproj .- fequil),dims=(1,2,3))[:]
end

textsize = 20
legendsize = 14
linewidth = 2.0
linestyles = ["-","--","-.",":"]
leftpos = 0.15
rightpos = 0.9
toppos = 0.9
bottompos = 0.12
filename = "$(figures_path)/equilibrium_rosbluth_order$(splineorders[1])-$(splineorders[end])_Nx$(Nx)Nv$(Nv)"

figure(figsize=(8,6))
for i = 1:num_orders
    plot(timestamps*dt,abs.(masses[1,i] .- masses[timestamps,i]),linestyle=linestyles[i],linewidth=linewidth)
end
xlabel("\$t\$",size=textsize)
ylabel("\$ | \\frac{1}{L^3} \\int \\rho (\\mathbf{x},t) d\\mathbf{x} - \\frac{1}{L^3} \\int \\rho_0 (\\mathbf{x}) d\\mathbf{x} | \$",size=textsize)
legend(legendtexts,fontsize=legendsize)
title("\$N_{v_x} = N_{v_y} = N_{v_z} = $(Nv)\$",size=textsize)
xticks(size=legendsize)
yticks(size=legendsize)
gca().yaxis.get_offset_text().set_fontsize(legendsize)
subplots_adjust(left=leftpos,right=rightpos,top=toppos,bottom=bottompos)
savefig("$(filename)_masses.svg")
close()

figure(figsize=(8,6))
for i = 1:num_orders
    plot(timestamps*dt,ranks[timestamps,i],linestyle=linestyles[i],linewidth=linewidth)
end
xlabel("\$t\$",size=textsize)
ylabel("rank",size=textsize)
legend(legendtexts,fontsize=legendsize)
title("\$N_{v_x} = N_{v_y} = N_{v_z} = $(Nv)\$",size=textsize)
xticks(size=legendsize)
yticks(size=legendsize)
ylim([0,6])
subplots_adjust(left=leftpos,right=rightpos,top=toppos,bottom=bottompos)
savefig("$(filename)_ranks.svg")
close()

figure(figsize=(8,6))
for i = 1:num_orders
    semilogy(timestamps*dt,equilerrors_Linf[:,i],linestyle=linestyles[i],linewidth=linewidth)
end
xlabel("\$t\$",size=textsize)
ylabel("\$ \\| \\frac{1}{L^3} \\int f(\\mathbf{x},\\mathbf{v},t) d\\mathbf{x} - f_{\\mathrm{eq}}(\\mathbf{v}) \\|_{\\infty} \$",size=textsize)
legend(legendtexts,fontsize=legendsize)
title("\$N_{v_x} = N_{v_y} = N_{v_z} = $(Nv)\$",size=textsize)
xticks(size=legendsize)
yticks(size=legendsize)
subplots_adjust(left=leftpos,right=rightpos,top=toppos,bottom=bottompos)
savefig("$(filename)_equilerror.svg")
close()
