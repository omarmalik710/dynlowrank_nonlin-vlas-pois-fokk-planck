# Extracts the values shown in the figures of the VPFP experiments from the simulation results, and saves them in plotdata/.
# The scripts MatrixBUG3D_gFP_script_examine_output_*.jl draw the figures from these files.
#
# Usage: SAVEDDATA_DIR=<results> julia --project=. MatrixBUG3D_gFP_script_extract_plotdata.jl [<experiment> ...]
# with the experiments equil_Nvs, equil_orders, linlan and 2stream (default: all of them). The comments at the functions below
# list the required runs of MatrixBUG3D_gFP_script.jl. All runs use knudsInv = 4π/Kn, cf. README.md.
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

# Directories of the simulation results and of the extracted values (adapt, or set the environment variables)
const saveddata_path = get(ENV,"SAVEDDATA_DIR",joinpath(@__DIR__,"saveddata"))
const plotdata_path = get(ENV,"PLOTDATA_DIR",joinpath(@__DIR__,"plotdata"))

# Parameters common to all runs
const v_max = 8.0
const v_min = -v_max
const Nx = 32
const tol_CG = 1e-5
const v_eval = collect(range(v_min,v_max,length=61)) # points at which the projections of f are evaluated

# Directory of the run with the given parameters
function run_directory(testname,splineorder,Nv_knots,time_final,dt,knudsInv,tol_rank)
    path = "$(saveddata_path)/$(testname)_rosbluth_adaptrank_order$(splineorder)_vmax$(v_max)_Nx$(Nx)$(Nx)$(Nx)_Nvknots$(Nv_knots)$(Nv_knots)$(Nv_knots)_T$(time_final)_dt$(dt)_knudsInv$(knudsInv/pi)pi_tolrank$(tol_rank)_tolcg$(tol_CG)"
    isdir(path) || error("No simulation results in $(path). Set SAVEDDATA_DIR to the directory of the results, see README.md")
    return path
end

# Quantity saved by MatrixBUG3D_gFP_script.jl in the file name.jld
load_result(path,name) = load("$(path)/$(name).jld")["data"]

# Time steps at which the projections of f are saved: 1, interval, 2*interval, ..., Nt
function saved_timesteps(interval,Nt)
    timestamps = collect(0:interval:Nt)
    timestamps[1] = 1
    return timestamps
end

# B-splines of the runs, the same in all three directions of v
init_bsplines_v(Nv_knots,splineorder) = Initialize.init_bsplines(v_min,v_max,Nv_knots,splineorder,
                                                                 v_min,v_max,Nv_knots,splineorder,
                                                                 v_min,v_max,Nv_knots,splineorder,
                                                                 Nothing(),Nothing(),Nothing())

# Equilibrium state f_eq(v) (eq:equilibrium_state, eq:equilibrium_experiment1; constant in x) for the mass m and the temperature T
function compute_fequil(vx::Vector{Float64},vy::Vector{Float64},vz::Vector{Float64},m::Float64,T::Float64)
    vx = reshape(vx,(length(vx),1,1))
    vy = reshape(vy,(1,length(vy),1))
    vz = reshape(vz,(1,1,length(vz)))
    feq = (0.5*m/(pi*T))^(1.5)*exp.(-(0.5*m/T)*(vx.^2 .+ vy.^2 .+ vz.^2))
    return feq
end

# Projection of f onto v-space (average over x) at all saved time steps, size (61,61,61,num_timestamps)
function compute_fvproj(path,Nv_knots,splineorder)
    Bv = mySplines.compute_evaluation_matrices(v_eval,v_eval,v_eval,init_bsplines_v(Nv_knots,splineorder)).Bcomp1
    f_vprojcoefs = load_result(path,"fMu_vprojcoefs_timestamps")
    TensorOperations.@tensor f_vproj[n1,n2,n3,t] := f_vprojcoefs[l1,l2,l3,t] * Bv[n1,l1] * Bv[n2,l2] * Bv[n3,l3]
    return f_vproj
end

# Projection of f onto (x,v_x)-space (average over y and z, integral over v_y and v_z) at the first num_timestamps saved time steps, size (Nx,61,num_timestamps)
function compute_fxvproj(path,Nv_knots,splineorder,num_timestamps)
    BSplines_v = init_bsplines_v(Nv_knots,splineorder)
    Bvx = mySplines.compute_evaluation_matrices(v_eval,v_eval,v_eval,BSplines_v).Bcomp1
    intBvy = mySplines.compute_dynlowrank_integrals(BSplines_v).intBcomp2
    f_xvprojcoefs = load_result(path,"fMu_xvprojcoefs_timestamps")[:,:,:,1:num_timestamps]
    TensorOperations.@tensor f_xvproj[m1,n1,n2,t] := f_xvprojcoefs[m1,l1,l2,t] * Bvx[n1,l1] * intBvy[n2,l2]
    return dropdims(f_xvproj,dims=3)
end

### Experiment 1 (equilibrium): testcase = 0, knudsInv = 4*pi ###
const dt_equil = 0.02
const timestamps_equil = saved_timesteps(100,12500)

# Change of the mass, rank and distance to the equilibrium state (maximum norm) for one run. Also returns f in v-space
function extract_equilibrium(splineorder,Nv)
    Nv_knots = Nv - splineorder + 2
    path = run_directory("equilibrium",splineorder,Nv_knots,250,dt_equil,4*pi,1e-6)
    masses = load_result(path,"masses")
    ranks = load_result(path,"ranks")
    f_vproj = compute_fvproj(path,Nv_knots,splineorder)
    fequil = compute_fequil(v_eval,v_eval,v_eval,1.0,33/16)
    equilerrors = maximum(abs.(f_vproj .- fequil),dims=(1,2,3))[:]
    return (abs.(masses[1] .- masses[timestamps_equil]),ranks[timestamps_equil],equilerrors,f_vproj)
end

# Values for the comparison of various numbers N_v of B-splines, incl. f at some times.
# Required runs: splineorder = 3 with 19, 29 and 59 knots, i.e. Nv = 20, 30 and 60 B-splines
function extract_equil_Nvs()
    splineorder = 3
    Nvs = [20,30,60]
    inds = [1,11,21,length(timestamps_equil)] # saved time steps at which the isosurfaces are plotted (for the largest Nv)
    results = [extract_equilibrium(splineorder,Nv) for Nv in Nvs]
    return Dict("splineorder" => splineorder,
                "Nvs" => Nvs,
                "t" => timestamps_equil*dt_equil,
                "massdiff" => reduce(hcat,[r[1] for r in results]),
                "rank" => reduce(hcat,[r[2] for r in results]),
                "equilerror" => reduce(hcat,[r[3] for r in results]),
                "t_f" => timestamps_equil[inds]*dt_equil,
                "v" => v_eval,
                "f" => results[end][4][:,:,:,inds])
end

# Values for the comparison of various B-spline orders k.
# Required runs: (splineorder,knots) = (3,29), (4,28), (5,27), (6,26), i.e. Nv = 30 B-splines
function extract_equil_orders()
    splineorders = [3,4,5,6]
    Nv = 30
    results = [extract_equilibrium(splineorder,Nv)[1:3] for splineorder in splineorders]
    return Dict("splineorders" => splineorders,
                "Nv" => Nv,
                "t" => timestamps_equil*dt_equil,
                "massdiff" => reduce(hcat,[r[1] for r in results]),
                "rank" => reduce(hcat,[r[2] for r in results]),
                "equilerror" => reduce(hcat,[r[3] for r in results]))
end

### Experiment 2 (linear Landau damping) ###
# Electric energy 1/2 ∫|E|² dx, change of the mass, rank, L² difference of consecutive time steps, and f-f_0 in (x,v_x)-space.
# Required runs: testcase = 1, splineorder = 3 with (knudsInv,knots) = (0,59), (4*pi,29), (8*pi,29)
function extract_linlan()
    splineorder = 3
    knudsInvs = [0*pi,4*pi,8*pi]
    Nvs = [60,30,30]
    dt = 0.005
    Nt = 2000
    timestamps = saved_timesteps(50,Nt)
    inds = [2,12,length(timestamps)] # saved time steps at which f-f0 is plotted

    a = 1.0; alpha = 0.01
    Lx = 2*pi/a
    x = Initialize.init_domain_period(0.0,Lx,Nx,0.0,Lx,Nx,0.0,Lx,Nx).comp1
    # Projection of the initial value onto (x,v_x)-space
    f0_xvproj = (1 .+ alpha*cos.(a*x)) .* (1/sqrt(2*pi) * exp.(-v_eval.^2/2))'

    num_runs = length(knudsInvs)
    energy = zeros((Nt+1,num_runs))
    massdiff = zeros((length(timestamps),num_runs))
    rank = zeros(Int64,(length(timestamps),num_runs))
    L2diff = zeros((length(timestamps),num_runs))
    fdiff = zeros((Nx,length(v_eval),length(inds),num_runs))
    for i = 1:num_runs
        Nv_knots = Nvs[i] - splineorder + 2
        path = run_directory("linear-landau-damping3D",splineorder,Nv_knots,10,dt,knudsInvs[i],1e-5)
        masses = load_result(path,"masses")
        energy[:,i] = 0.5*load_result(path,"energy_fMu").^2
        massdiff[:,i] = abs.(masses[1] .- masses[timestamps])
        rank[:,i] = load_result(path,"ranks")[timestamps]
        L2diff[:,i] = load_result(path,"L2errors")[timestamps]
        fdiff[:,:,:,i] = compute_fxvproj(path,Nv_knots,splineorder,length(timestamps))[:,:,inds] .- f0_xvproj
    end
    return Dict("splineorder" => splineorder,
                "knudsInvs" => knudsInvs,
                "Nvs" => Nvs,
                "t_energy" => collect((0:Nt)*dt),
                "energy" => energy,
                "n" => timestamps,
                "t" => timestamps*dt,
                "massdiff" => massdiff,
                "rank" => rank,
                "L2diff" => L2diff,
                "t_fdiff" => timestamps[inds]*dt,
                "x" => x,
                "Lx" => Lx,
                "v" => v_eval,
                "fdiff" => fdiff)
end

### Experiment 3 (two-stream instability) ###
# Electric energy 1/2 ∫|E|² dx, change of the mass, rank, and f in (x,v_x)-space.
# Required runs: testcase = 2, splineorder = 3 with 29 knots, knudsInv = 0, pi, 2*pi, 4*pi.
# The plots end at t = 35, so that the runs need at least 3500 of the 4000 time steps
function extract_2stream()
    splineorder = 3
    knudsInvs = [0*pi,1*pi,2*pi,4*pi]
    Nv = 30
    Nv_knots = Nv - splineorder + 2
    dt = 0.01
    Nt = 3500 # last time step plotted
    timestamps = saved_timesteps(50,Nt)
    inds = [1,5,10,30,60,71] # saved time steps at which f is plotted

    a = 0.2
    Lx = 2*pi/a
    x = Initialize.init_domain_period(0.0,Lx,Nx,0.0,Lx,Nx,0.0,Lx,Nx).comp1

    num_runs = length(knudsInvs)
    energy = zeros((Nt+1,num_runs))
    massdiff = zeros((length(timestamps),num_runs))
    rank = zeros(Int64,(length(timestamps),num_runs))
    f = zeros((Nx,length(v_eval),length(inds),num_runs))
    for i = 1:num_runs
        path = run_directory("two-stream-instability_einkemmer2D",splineorder,Nv_knots,40,dt,knudsInvs[i],1e-5)
        masses = load_result(path,"masses")
        energy[:,i] = 0.5*load_result(path,"energy_fMu")[1:Nt+1].^2
        massdiff[:,i] = abs.(masses[1] .- masses[timestamps])
        rank[:,i] = load_result(path,"ranks")[timestamps]
        f[:,:,:,i] = compute_fxvproj(path,Nv_knots,splineorder,length(timestamps))[:,:,inds]
    end
    return Dict("splineorder" => splineorder,
                "knudsInvs" => knudsInvs,
                "Nv" => Nv,
                "t_energy" => collect((0:Nt)*dt),
                "energy" => energy,
                "t" => timestamps*dt,
                "massdiff" => massdiff,
                "rank" => rank,
                "t_f" => timestamps[inds]*dt,
                "x" => x,
                "Lx" => Lx,
                "v" => v_eval,
                "f" => f)
end

extract_functions = ["equil_Nvs" => extract_equil_Nvs, "equil_orders" => extract_equil_orders, "linlan" => extract_linlan, "2stream" => extract_2stream]
experiments = isempty(ARGS) ? first.(extract_functions) : ARGS
for experiment in experiments
    experiment in first.(extract_functions) || error("Unknown experiment $(experiment). Choose from $(join(first.(extract_functions),", "))")
end
mkpath(plotdata_path)
for (experiment,extract) in extract_functions
    experiment in experiments || continue
    plotdata = extract()
    save("$(plotdata_path)/$(experiment).jld",plotdata)
    println("[INFO] Saved $(plotdata_path)/$(experiment).jld")
end
