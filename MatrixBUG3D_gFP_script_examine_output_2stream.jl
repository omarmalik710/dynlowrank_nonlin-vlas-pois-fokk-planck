# Plots for Experiment 3 (two-stream instability): electric energy, mass, rank, and the projection of f onto (x,v_x)-space.
# The values are read from plotdata/2stream.jld, see MatrixBUG3D_gFP_script_extract_plotdata.jl for the required simulations.
using PyPlot
using JLD

# Directories of the extracted values and of the figures (adapt, or set the environment variables)
plotdata_path = get(ENV,"PLOTDATA_DIR",joinpath(@__DIR__,"plotdata"))
figures_path = get(ENV,"FIGURES_DIR",joinpath(@__DIR__,"figs"))
mkpath(figures_path)

plotdata = load("$(plotdata_path)/2stream.jld")
splineorder = plotdata["splineorder"]
knudsInvs = plotdata["knudsInvs"]
Nv = plotdata["Nv"]
t_energy = plotdata["t_energy"]
energy = plotdata["energy"]
t = plotdata["t"]
massdiff = plotdata["massdiff"]
ranks = plotdata["rank"]
t_f = plotdata["t_f"] # times at which f is plotted
(x_min,x_max) = (0.0,plotdata["Lx"])
(v_min,v_max) = extrema(plotdata["v"])
fMu_xvproj = plotdata["f"]

Nx = 32 # for the file names
num_knudsInvs = length(knudsInvs)
legendtexts = ["\$ \\mathrm{Kn}^{-1} = $(knudsInv/(4*pi))\$" for knudsInv in knudsInvs]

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
    semilogy(t_energy,energy[:,i],linestyle=linestyles[i],linewidth=linewidth)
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
    plot(t,massdiff[:,i],linestyle=linestyles[i],linewidth=linewidth)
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
    plot(t,ranks[:,i],linestyle=linestyles[i],linewidth=linewidth)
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
    for j in eachindex(t_f)
        figure(figsize=(8,6))
        p = imshow(fMu_xvproj[:,:,j,i]',vmin=fmin,vmax=fmax,extent=[x_min,x_max,v_min,v_max])
        xlabel("\$x\$",size=textsize)
        ylabel("\$v_x\$",size=textsize)
        title("\$ \\mathrm{Kn}^{-1} = $(knudsInvs[i]/(4*pi)) , t = $(t_f[j]) \$",size=textsize)
        xticks(size=legendsize)
        yticks(size=legendsize)
        colorbar(p,location="bottom")
        p.figure.axes[2].tick_params(axis="x",labelsize=legendsize)
        savefig("$(filename)$(knudsInvs[i]/pi)pi_t$(t_f[j]).svg")
        close()
    end
end
