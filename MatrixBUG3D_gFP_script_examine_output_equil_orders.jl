# Plots for Experiment 1 (equilibrium) with various B-spline orders k: distance to the equilibrium state, mass and rank.
# The values are read from plotdata/equil_orders.jld, see MatrixBUG3D_gFP_script_extract_plotdata.jl for the required simulations.
using PyPlot
using JLD

# Directories of the extracted values and of the figures (adapt, or set the environment variables)
plotdata_path = get(ENV,"PLOTDATA_DIR",joinpath(@__DIR__,"plotdata"))
figures_path = get(ENV,"FIGURES_DIR",joinpath(@__DIR__,"figs"))
mkpath(figures_path)

plotdata = load("$(plotdata_path)/equil_orders.jld")
splineorders = plotdata["splineorders"]
Nv = plotdata["Nv"]
t = plotdata["t"]
massdiff = plotdata["massdiff"]
ranks = plotdata["rank"]
equilerrors = plotdata["equilerror"]

Nx = 32 # for the file names
num_orders = length(splineorders)
legendtexts = ["\$k\$ = $(splineorder)" for splineorder in splineorders]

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
    plot(t,massdiff[:,i],linestyle=linestyles[i],linewidth=linewidth)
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
    plot(t,ranks[:,i],linestyle=linestyles[i],linewidth=linewidth)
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
    semilogy(t,equilerrors[:,i],linestyle=linestyles[i],linewidth=linewidth)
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
