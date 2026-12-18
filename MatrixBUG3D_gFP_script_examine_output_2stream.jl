# Plots for Experiment 3 (two-stream instability): electric energy, mass, rank, and the projection of f onto (x,v_x)-space.
#
# Required runs of MatrixBUG3D_gFP_script.jl (testcase = 4): knudsInv = 0, pi, 2*pi, 4*pi with 29 knots, splineorder = 3.
# The plots end at t = 35, so that the runs need at least 3500 of the 4000 time steps.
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

testname = "two-stream-instability_einkemmer2D"
truncsvd_tol = 1e-5
cg_tol = 1e-5
aMu = 0.2
x_min = 0.0; x_max = 2*pi/aMu
v_max = 8.0; v_min = -v_max
Nx = 32
splineorder = 3
Nv_knots = 29
Nv = Nv_knots + splineorder - 2
knudsInvs = [0*pi,1*pi,2*pi,4*pi]

time_final = 40
dt = 0.01
Nt = 3500 # last time step plotted
ts = (0:Nt)*dt
timestamps = collect(0:50:Nt)
timestamps[1] = 1
num_timestamps = length(timestamps)
inds = [1,5,10,30,60,71] # timestamps at which f is plotted
timeinds = timestamps[inds]*dt

Nv_eval = 61
v_eval = collect(range(v_min,v_max,length=Nv_eval))
BSplines_v = Initialize.init_bsplines(v_min,v_max,Nv_knots,splineorder,
                                      v_min,v_max,Nv_knots,splineorder,
                                      v_min,v_max,Nv_knots,splineorder,
                                      Nothing(),Nothing(),Nothing())
Bvx = mySplines.compute_evaluation_matrices(v_eval,v_eval,v_eval,BSplines_v).Bcomp1
b0vy = mySplines.compute_dynlowrank_integrals(BSplines_v).b0comp2

num_knudsInvs = length(knudsInvs)
energy = zeros((Nt+1,num_knudsInvs))
masses = zeros((Nt,num_knudsInvs))
ranks = zeros(Int64,(Nt,num_knudsInvs))
fMu_xvproj = zeros((Nx,Nv_eval,num_timestamps,num_knudsInvs))
legendtexts = String[]
for i = 1:num_knudsInvs
    knudsInv = knudsInvs[i]
    push!(legendtexts, "\$ \\mathrm{Kn}^{-1} = $(knudsInv/(4*pi))\$")

    loadpath = "$(saveddata_path)/$(testname)_rosbluth_adaptrank_order$(splineorder)_vmax$(v_max)_Nx$(Nx)$(Nx)$(Nx)_Nvknots$(Nv_knots)$(Nv_knots)$(Nv_knots)_T$(time_final)_dt$(dt)_knudsInv$(knudsInv/pi)pi_tolrank$(truncsvd_tol)_tolcg$(cg_tol)"
    isdir(loadpath) || error("No simulation results in $(loadpath). Set SAVEDDATA_DIR to the directory of the results, see README.md")
    energy[:,i] = 0.5*load("$(loadpath)/energy_fMu.jld")["data"][1:Nt+1].^2
    masses[:,i] = load("$(loadpath)/masses.jld")["data"][1:Nt]
    ranks[:,i] = load("$(loadpath)/ranks.jld")["data"][1:Nt]
    fMu_xvprojcoefs = load("$(loadpath)/fMu_xvprojcoefs_timestamps.jld")["data"][:,:,:,1:num_timestamps]

    TensorOperations.@tensor fMu_xvproj_i[m1,n1,n2,t] := fMu_xvprojcoefs[m1,k1,k2,t] * Bvx[n1,k1] * b0vy[n2,k2]
    fMu_xvproj[:,:,:,i] = dropdims(fMu_xvproj_i,dims=3)
end

textsize = 20
legendsize = 14
linewidth = 2.0
linestyles = ["-","--","-.",":"]
leftpos = 0.15
rightpos = 0.9
toppos = 0.9
bottompos = 0.12
filename = "$(figures_path)/twostream2D_rosbluth_order$(splineorder)_Nx$(Nx)Nv$(Nv)_knudsInvs"
filename_all = "$(filename)$(knudsInvs[1]/pi)pi-$(knudsInvs[end]/pi)pi"

figure(figsize=(8,6))
for i = 1:num_knudsInvs
    semilogy(ts,energy[:,i],linestyle=linestyles[i],linewidth=linewidth)
end
xlabel("\$t\$",size=textsize)
ylabel("\$\\frac{1}{2} \\int | \\mathbf{E}(\\mathbf{x},t) |^2 d\\mathbf{x}\$",size=textsize)
legend(legendtexts,fontsize=legendsize)
xticks(size=legendsize)
yticks(size=legendsize)
subplots_adjust(left=leftpos,right=rightpos,top=toppos,bottom=bottompos)
savefig("$(filename_all)_energy.svg")
close()

figure(figsize=(8,6))
for i = 1:num_knudsInvs
    plot(timestamps*dt,abs.(masses[1,i] .- masses[timestamps,i]),linestyle=linestyles[i],linewidth=linewidth)
end
xlabel("\$t\$",size=textsize)
ylabel("\$ | \\frac{1}{L^3} \\int \\rho (\\mathbf{x},t) d\\mathbf{x} - \\frac{1}{L^3} \\int \\rho_0 (\\mathbf{x}) d\\mathbf{x} | \$",size=textsize)
legend(legendtexts,fontsize=legendsize)
xticks(size=legendsize)
yticks(size=legendsize)
gca().yaxis.get_offset_text().set_fontsize(legendsize)
subplots_adjust(left=leftpos,right=rightpos,top=toppos,bottom=bottompos)
savefig("$(filename_all)_masses.svg")
close()

figure(figsize=(8,6))
for i = 1:num_knudsInvs
    plot(timestamps*dt,ranks[timestamps,i],linestyle=linestyles[i],linewidth=linewidth)
end
xlabel("\$t\$",size=textsize)
ylabel("rank",size=textsize)
legend(legendtexts,fontsize=legendsize)
xticks(size=legendsize)
yticks(size=legendsize)
ylim([0,100])
subplots_adjust(left=leftpos,right=rightpos,top=toppos,bottom=bottompos)
savefig("$(filename_all)_ranks.svg")
close()

fmin = 0.00
fmax = 0.20
for i = 1:num_knudsInvs
    for j in eachindex(inds)
        figure(figsize=(8,6))
        p = imshow(fMu_xvproj[:,:,inds[j],i]',vmin=fmin,vmax=fmax,extent=[x_min,x_max,v_min,v_max])
        xlabel("\$x\$",size=textsize)
        ylabel("\$v_x\$",size=textsize)
        title("\$ \\mathrm{Kn}^{-1} = $(knudsInvs[i]/(4*pi)) , t = $(timeinds[j]) \$",size=textsize)
        xticks(size=legendsize)
        yticks(size=legendsize)
        colorbar(p,location="bottom")
        p.figure.axes[2].tick_params(axis="x",labelsize=legendsize)
        savefig("$(filename)$(knudsInvs[i]/pi)pi_t$(timeinds[j]).svg")
        close()
    end
end
