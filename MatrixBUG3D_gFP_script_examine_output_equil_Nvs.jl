# Plots for Experiment 1 (equilibrium) with various numbers of B-splines Nv: distance to the equilibrium state, mass, rank,
# and isosurfaces of the projection of f onto v-space for the largest Nv.
# The values are read from plotdata/equil_Nvs.jld, see MatrixBUG3D_gFP_script_extract_plotdata.jl for the required simulations.
using PyPlot
import PlotlyJS
using JLD

# Directories of the extracted values and of the figures (adapt, or set the environment variables)
plotdata_path = get(ENV,"PLOTDATA_DIR",joinpath(@__DIR__,"plotdata"))
figures_path = get(ENV,"FIGURES_DIR",joinpath(@__DIR__,"figs"))
mkpath(figures_path)

plotdata = load("$(plotdata_path)/equil_Nvs.jld")
splineorder = plotdata["splineorder"]
Nvs = plotdata["Nvs"]
t = plotdata["t"]
massdiff = plotdata["massdiff"]
ranks = plotdata["rank"]
equilerrors = plotdata["equilerror"]
t_f = plotdata["t_f"] # times at which the isosurfaces are plotted
v_eval = plotdata["v"]
f_vproj = plotdata["f"]

Nx = 32 # for the file names
num_Nvs = length(Nvs)
legendtexts = ["\$N_{v_x} = N_{v_y} = N_{v_z} = $(Nv)\$" for Nv in Nvs]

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
    plot(t,massdiff[:,i],linestyle=linestyles[i],linewidth=linewidth)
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
    plot(t,ranks[:,i],linestyle=linestyles[i],linewidth=linewidth)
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
    semilogy(t,equilerrors[:,i],linestyle=linestyles[i],linewidth=linewidth)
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
# Axis of the isosurface plots for the component x, y or z of v
vaxis(component) = PlotlyJS.attr(title_text="v<sub>$(component)</sub>",tickfont=PlotlyJS.attr(size=isoticksize),title_font=PlotlyJS.attr(size=isotextsize))
isocolorbar = PlotlyJS.attr(nticks=8,tickfont=PlotlyJS.attr(size=colorticksize))
(VX,VY,VZ) = PlotlyJS.mgrid(v_eval,v_eval,v_eval)

for i in eachindex(t_f)
    uplim = i == 1 ? 0.082 : 0.021 # upper limit of the color scale
    p = PlotlyJS.plot(PlotlyJS.isosurface(x=VX[:],y=VY[:],z=VZ[:],value=f_vproj[:,:,:,i][:],opacity=0.5,surface_count=10,isomin=1e-3,
                                          caps=PlotlyJS.attr(x_show=false,y_show=false),showscale=true,colorbar=isocolorbar,cmin=0.0,cmax=uplim))
    PlotlyJS.relayout!(p,scene_camera=camera,width=width,height=height,margin=margin)
    PlotlyJS.update_scenes!(p,xaxis=vaxis("x"),yaxis=vaxis("y"),zaxis=vaxis("z"))
    PlotlyJS.savefig(p,"$(filename_3dplot)_t$(t_f[i]).eps")
end
