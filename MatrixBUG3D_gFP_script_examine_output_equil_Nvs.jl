# Plots for Experiment 1 (equilibrium) with various numbers of B-splines Nv: distance to the equilibrium state, mass, rank,
# and isosurfaces of the projection of f onto v-space for the largest Nv.
#
# Required runs of MatrixBUG3D_gFP_script.jl (testcase = 0): 19, 29 and 59 knots with splineorder = 3, knudsInv = 4*pi
using PyPlot
import PlotlyJS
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
splineorder = 3
Nvs = [20,30,60]
num_Nvs = length(Nvs)

time_final = 250
dt = 0.02
Nt = 12500
timestamps = collect(0:100:Nt)
timestamps[1] = 1
num_timestamps = length(timestamps)
inds = [1,11,21,num_timestamps] # timestamps at which the isosurfaces are plotted
timeinds = timestamps[inds]*dt

Nv_eval = 61
v_eval = collect(range(v_min,v_max,length=Nv_eval))
fequil = compute_fequil(v_eval,v_eval,v_eval,mequil,Tequil)

masses = zeros((Nt,num_Nvs))
ranks = zeros(Int64,(Nt,num_Nvs))
equilerrors_Linf = zeros((num_timestamps,num_Nvs))
legendtexts = String[]
for i = 1:num_Nvs
    Nv = Nvs[i]
    Nv_knots = Nv - splineorder + 2
    push!(legendtexts, "\$N_{v_x} = N_{v_y} = N_{v_z} = $(Nv)\$")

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

    # Projection of f onto v-space. After the loop, it holds the values for the largest Nv, which are used for the isosurfaces
    global fMu_vproj
    TensorOperations.@tensor fMu_vproj[n1,n2,n3,t] := fMu_vprojcoefs[l1,l2,l3,t] * Bv[n1,l1] * Bv[n2,l2] * Bv[n3,l3]
    equilerrors_Linf[:,i] = maximum(abs.(fMu_vproj .- fequil),dims=(1,2,3))[:]
end

textsize = 20
legendsize = 14
linewidth = 2.0
linestyles = [":","-.","--"]
leftpos = 0.15
rightpos = 0.9
toppos = 0.9
bottompos = 0.12
filename_2dplot = "$(figures_path)/equilibrium_rosbluth_order$(splineorder)_Nx$(Nx)Nv$(Nvs[1])-$(Nvs[end])"
filename_3dplot = "$(figures_path)/equilibrium_rosbluth_order$(splineorder)_Nx$(Nx)Nv$(Nvs[end])"

figure(figsize=(8,6))
for i = 1:num_Nvs
    plot(timestamps*dt,abs.(masses[1,i] .- masses[timestamps,i]),linestyle=linestyles[i],linewidth=linewidth)
end
xlabel("\$t\$",size=textsize)
ylabel("\$ | \\frac{1}{L^3} \\int \\rho (\\mathbf{x},t) d\\mathbf{x} - \\frac{1}{L^3} \\int \\rho_0 (\\mathbf{x}) d\\mathbf{x} | \$",size=textsize)
legend(legendtexts,fontsize=legendsize)
title("\$k\$ = $(splineorder)",size=textsize)
xticks(size=legendsize)
yticks(size=legendsize)
gca().yaxis.get_offset_text().set_fontsize(legendsize)
subplots_adjust(left=leftpos,right=rightpos,top=toppos,bottom=bottompos)
savefig("$(filename_2dplot)_masses.svg")
close()

figure(figsize=(8,6))
for i = 1:num_Nvs
    plot(timestamps*dt,ranks[timestamps,i],linestyle=linestyles[i],linewidth=linewidth)
end
xlabel("\$t\$",size=textsize)
ylabel("rank",size=textsize)
legend(legendtexts,fontsize=legendsize)
title("\$k\$ = $(splineorder)",size=textsize)
xticks(size=legendsize)
yticks(size=legendsize)
ylim([0,6])
subplots_adjust(left=leftpos,right=rightpos,top=toppos,bottom=bottompos)
savefig("$(filename_2dplot)_ranks.svg")
close()

figure(figsize=(8,6))
for i = 1:num_Nvs
    semilogy(timestamps*dt,equilerrors_Linf[:,i],linestyle=linestyles[i],linewidth=linewidth)
end
xlabel("\$t\$",size=textsize)
ylabel("\$ \\| \\frac{1}{L^3} \\int f(\\mathbf{x},\\mathbf{v},t) d\\mathbf{x} - f_{\\mathrm{eq}}(\\mathbf{v}) \\|_{\\infty} \$",size=textsize)
legend(legendtexts,fontsize=legendsize)
title("\$k\$ = $(splineorder)",size=textsize)
xticks(size=legendsize)
yticks(size=legendsize)
subplots_adjust(left=leftpos,right=rightpos,top=toppos,bottom=bottompos)
savefig("$(filename_2dplot)_equilerror.svg")
close()

### Isosurfaces for the largest Nv ###
isotextsize = 40
isoticksize = 17
colorticksize = 30
width = 600
height = 600
margin = PlotlyJS.attr(l=0,r=0,b=0,t=0)
# Set zoomfac smaller -> zoom in, larger -> zoom out
zoomfac = 0.75
camera = PlotlyJS.attr(eye=PlotlyJS.attr(x=zoomfac*1.5,y=-zoomfac*2.1,z=zoomfac*0.2),center=PlotlyJS.attr(x=-0.16,y=0,z=-0.15))
vaxis(component) = PlotlyJS.attr(title_text="v<sub>$(component)</sub>",tickfont=PlotlyJS.attr(size=isoticksize),title_font=PlotlyJS.attr(size=isotextsize))
isocolorbar = PlotlyJS.attr(nticks=8,tickfont=PlotlyJS.attr(size=colorticksize))
(VX,VY,VZ) = PlotlyJS.mgrid(v_eval,v_eval,v_eval)

for i in eachindex(inds)
    uplim = i == 1 ? 0.082 : 0.021 # upper limit of the color scale
    p = PlotlyJS.plot(PlotlyJS.isosurface(x=VX[:],y=VY[:],z=VZ[:],value=fMu_vproj[:,:,:,inds[i]][:],opacity=0.5,surface_count=10,isomin=1e-3,
                                          caps=PlotlyJS.attr(x_show=false,y_show=false),showscale=true,colorbar=isocolorbar,cmin=0.0,cmax=uplim))
    PlotlyJS.relayout!(p,scene_camera=camera,width=width,height=height,margin=margin)
    PlotlyJS.update_scenes!(p,xaxis=vaxis("x"),yaxis=vaxis("y"),zaxis=vaxis("z"))
    PlotlyJS.savefig(p,"$(filename_3dplot)_t$(timeinds[i]).eps")
end
