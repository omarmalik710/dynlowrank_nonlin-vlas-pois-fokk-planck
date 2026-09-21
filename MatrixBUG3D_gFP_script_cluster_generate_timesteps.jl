using JLD

Nt = 8000
timestep_size = 2000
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
open("./twoparticle3D/Ns.txt","w") do file
    write(file,Ns)
end