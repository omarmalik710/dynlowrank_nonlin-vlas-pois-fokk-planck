# Splits the time steps 1,...,Nt of a simulation into jobs of timestep_size steps and writes the pairs "Nstart,Nend", separated by spaces, to Ns.txt.
# Each pair gives the command-line arguments of one run of MatrixBUG3D_gFP_script.jl
using JLD

# Nt = time_final/dt of the test case in MatrixBUG3D_gFP_script.jl: 12500 (equilibrium), 2000 (linear Landau
# damping) or 4000 (two-stream instability)
Nt = 2000
timestep_size = 500 # number of time steps per job
@assert timestep_size <= Nt

Nstart_first = 1
Nstart_final = Nt - timestep_size + 1
Nstarts = Nstart_first:timestep_size:Nstart_final

Nend_first = Nstart_first + timestep_size - 1
Nend_final = Nt
Nends = Nend_first:timestep_size:Nend_final

# Account for case where a job is part-way cancelled and
# one wants to restart from last checkpoint, i.e: Nstart = Ncheckpoint
if !(Nt in Nends)
    Nstarts = [Nstarts;Nends[end]+1]
    Nends = [Nends;Nt]
end

len_Nstarts = length(Nstarts)
len_Nends = length(Nends)
@assert len_Nstarts == len_Nends
len_Ns = len_Nstarts

Ns = Vector(undef,len_Ns)
for i = 1:len_Ns
    Ns[i] = join([Nstarts[i] Nends[i]], ",")
end
Ns = join(Ns," ")

println(Ns)
open("./Ns.txt","w") do file
    write(file,Ns)
end
