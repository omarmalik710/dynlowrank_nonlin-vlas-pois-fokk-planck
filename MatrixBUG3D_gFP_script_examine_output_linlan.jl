# Plots for Experiment 2 (linear Landau damping): electric energy, L2 difference of consecutive time steps, mass, rank, and
# the projection of f-f0 onto (x,v_x)-space.
# The values are read from plotdata/linlan.jld, see MatrixBUG3D_gFP_script_extract_plotdata.jl for the required simulations.
using PyPlot
using JLD

# Directories of the extracted values and of the figures (adapt, or set the environment variables)
plotdata_path = get(ENV,"PLOTDATA_DIR",joinpath(@__DIR__,"plotdata"))
figures_path = get(ENV,"FIGURES_DIR",joinpath(@__DIR__,"figs"))
mkpath(figures_path)

plotdata = load("$(plotdata_path)/linlan.jld")
splineorder = plotdata["splineorder"]
knudsInvs = plotdata["knudsInvs"]
Nv = plotdata["Nvs"][end] # number of B-splines in the file names (the run with knudsInv = 0 has 60)
t_energy = plotdata["t_energy"]
energy = plotdata["energy"]
n = plotdata["n"] # time steps
t = plotdata["t"]
massdiff = plotdata["massdiff"]
ranks = plotdata["rank"]
L2diff = plotdata["L2diff"]
t_fdiff = plotdata["t_fdiff"] # times at which f-f0 is plotted
(x_min,x_max) = (0.0,plotdata["Lx"])
(v_min,v_max) = extrema(plotdata["v"])
fdiff = plotdata["fdiff"]

# Reference decay rate of the electric energy without collisions
decayrate = 2*(-0.85)
decayplot = exp(-3.8)*exp.(decayrate.*t_energy)

Nx = 32 # for the file names
num_knudsInvs = length(knudsInvs)
legendtexts = ["\$ \\mathrm{Kn}^{-1} = $(knudsInv/(4*pi))\$" for knudsInv in knudsInvs]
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
    semilogy(t_energy,energy[:,i],linestyle=linestyles[i],linewidth=linewidth)
end
semilogy(t_energy,decayplot,linestyle=linestyles[end],linewidth=linewidth)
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
    plot(t,massdiff[:,i],linestyle=linestyles[i],linewidth=linewidth)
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
    plot(t,ranks[:,i],linestyle=linestyles[i],linewidth=linewidth)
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
    semilogy(n,L2diff[:,i],linestyle=linestyles[i],linewidth=linewidth)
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
    for j in eachindex(t_fdiff)
        figure(figsize=(8,6))
        p = imshow(fdiff[:,:,j,i],extent=[v_min,v_max,x_min,x_max])
        xlabel("\$v_x\$",size=textsize)
        ylabel("\$x\$",size=textsize)
        title("\$ \\mathrm{Kn}^{-1} = $(knudsInvs[i]/(4*pi)) , t = $(t_fdiff[j]) \$",size=textsize)
        xticks(size=legendsize)
        yticks(size=legendsize)
        colorbar(p,location="bottom")
        p.figure.axes[2].tick_params(axis="x",labelsize=legendsize)
        savefig("$(filename)$(knudsInvs[i]/pi)pi_t$(t_fdiff[j]).svg")
        close()
    end
end
