# Plots for Experiment 2 (linear Landau damping): electric energy, L2 difference of consecutive time steps, mass, rank, and
# the projection of f-f0 onto (x,v_x)-space.
#
# Required runs of MatrixBUG3D_gFP_script.jl (testcase = 1): (knudsInv,knots) = (0,59), (4*pi,29), (8*pi,29), splineorder = 3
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

testname = "linear-landau-damping3D"
truncsvd_tol = 1e-5
cg_tol = 1e-5
aMu = 1.0; alphaMu = 0.01
x_min = 0.0; x_max = 2*pi/aMu
v_max = 8.0; v_min = -v_max
Nx = 32
splineorder = 3
knudsInvs = [0*pi,4*pi,8*pi]
Nvs_knots = [59,29,29]
Nv = Nvs_knots[end] + splineorder - 2 # number of B-splines in the file names (the run with knudsInv = 0 has 60)

time_final = 10
dt = 0.005
Nt = 2000
ts = (0:Nt)*dt
timestamps = collect(0:50:Nt)
timestamps[1] = 1
num_timestamps = length(timestamps)
inds = [2,12,num_timestamps] # timestamps at which f-f0 is plotted
timeinds = timestamps[inds]*dt

# Reference decay rate of the electric energy without collisions
decayrate = 2*(-0.85)
decayplot = exp(-3.8)*exp.(decayrate.*ts)

xdomain = Initialize.init_domain_period(x_min,x_max,Nx,x_min,x_max,Nx,x_min,x_max,Nx)
x = xdomain.comp1
Nv_eval = 61
v_eval = collect(range(v_min,v_max,length=Nv_eval))

# Projection of the initial value onto (x,v_x)-space
fMu0_xvproj = (1 .+ alphaMu*cos.(aMu*x)) .* (1/sqrt(2*pi) * exp.(-v_eval.^2/2))'

num_knudsInvs = length(knudsInvs)
energy = zeros((Nt+1,num_knudsInvs))
masses = zeros((Nt,num_knudsInvs))
ranks = zeros(Int64,(Nt,num_knudsInvs))
L2errors = zeros((Nt,num_knudsInvs))
fMu_xvproj = zeros((Nx,Nv_eval,num_timestamps,num_knudsInvs))
legendtexts = String[]
for i = 1:num_knudsInvs
    knudsInv = knudsInvs[i]
    Nv_knots = Nvs_knots[i]
    push!(legendtexts, "\$ \\mathrm{Kn}^{-1} = $(knudsInv/(4*pi))\$")

    BSplines_v = Initialize.init_bsplines(v_min,v_max,Nv_knots,splineorder,
                                          v_min,v_max,Nv_knots,splineorder,
                                          v_min,v_max,Nv_knots,splineorder,
                                          Nothing(),Nothing(),Nothing())
    Bvx = mySplines.compute_evaluation_matrices(v_eval,v_eval,v_eval,BSplines_v).Bcomp1
    b0vy = mySplines.compute_dynlowrank_integrals(BSplines_v).b0comp2

    loadpath = "$(saveddata_path)/$(testname)_rosbluth_adaptrank_order$(splineorder)_vmax$(v_max)_Nx$(Nx)$(Nx)$(Nx)_Nvknots$(Nv_knots)$(Nv_knots)$(Nv_knots)_T$(time_final)_dt$(dt)_knudsInv$(knudsInv/pi)pi_tolrank$(truncsvd_tol)_tolcg$(cg_tol)"
    isdir(loadpath) || error("No simulation results in $(loadpath). Set SAVEDDATA_DIR to the directory of the results, see README.md")
    energy[:,i] = 0.5*load("$(loadpath)/energy_fMu.jld")["data"].^2
    masses[:,i] = load("$(loadpath)/masses.jld")["data"]
    ranks[:,i] = load("$(loadpath)/ranks.jld")["data"]
    L2errors[:,i] = load("$(loadpath)/L2errors.jld")["data"]
    fMu_xvprojcoefs = load("$(loadpath)/fMu_xvprojcoefs_timestamps.jld")["data"]

    TensorOperations.@tensor fMu_xvproj_i[m1,n1,n2,t] := fMu_xvprojcoefs[m1,k1,k2,t] * Bvx[n1,k1] * b0vy[n2,k2]
    fMu_xvproj[:,:,:,i] = dropdims(fMu_xvproj_i,dims=3)
end
push!(legendtexts, "Reference rate (\$\\mathrm{Kn}^{-1} = 0.0\$)")

textsize = 20
legendsize = 14
linewidth = 2.0
linestyles = ["--","-.",":","-"]
leftpos = 0.15
rightpos = 0.9
toppos = 0.9
bottompos = 0.12
filename = "$(figures_path)/linlan3D_rosbluth_order$(splineorder)_Nx$(Nx)Nv$(Nv)_knudsInvs"
filename_all = "$(filename)$(knudsInvs[1]/pi)pi-$(knudsInvs[end]/pi)pi"

figure(figsize=(8,6))
for i = 1:num_knudsInvs
    semilogy(ts,energy[:,i],linestyle=linestyles[i],linewidth=linewidth)
end
semilogy(ts,decayplot,linestyle=linestyles[end],linewidth=linewidth)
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
legend(legendtexts[1:end-1],fontsize=legendsize)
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
legend(legendtexts[1:end-1],fontsize=legendsize)
xticks(size=legendsize)
# Change y-axis values to integers
(locs,labels) = yticks()
dloc = Int64(ceil(locs[2]-locs[1]))
new_yticks = Int64.(collect(minimum(locs):dloc:maximum(locs)))
yticks(new_yticks,size=legendsize)
subplots_adjust(left=leftpos,right=rightpos,top=toppos,bottom=bottompos)
savefig("$(filename_all)_ranks.svg")
close()

figure(figsize=(8,6))
for i = 1:num_knudsInvs
    semilogy(timestamps,L2errors[timestamps,i],linestyle=linestyles[i],linewidth=linewidth)
end
xlabel("\$n\$",size=textsize)
ylabel("\$\\sqrt{ \\int \\left[ f(\\mathbf{x},\\mathbf{v},t_{n})-f(\\mathbf{x},\\mathbf{v},t_{n-1}) \\right]^2 d\\mathbf{x}d\\mathbf{v} }\$",size=textsize)
legend(legendtexts[1:end-1],fontsize=legendsize)
xticks(size=legendsize)
yticks(size=legendsize)
subplots_adjust(left=leftpos,right=rightpos,top=toppos,bottom=bottompos)
savefig("$(filename_all)_L2errors.svg")
close()

for i = 1:num_knudsInvs
    for j in eachindex(inds)
        figure(figsize=(8,6))
        p = imshow(fMu_xvproj[:,:,inds[j],i] .- fMu0_xvproj,extent=[v_min,v_max,x_min,x_max])
        xlabel("\$v_x\$",size=textsize)
        ylabel("\$x\$",size=textsize)
        title("\$ \\mathrm{Kn}^{-1} = $(knudsInvs[i]/(4*pi)) , t = $(timeinds[j]) \$",size=textsize)
        xticks(size=legendsize)
        yticks(size=legendsize)
        colorbar(p,location="bottom")
        p.figure.axes[2].tick_params(axis="x",labelsize=legendsize)
        savefig("$(filename)$(knudsInvs[i]/pi)pi_t$(timeinds[j]).svg")
        close()
    end
end
