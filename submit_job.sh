#!/bin/bash

# Minimal Cpu Job Example SLURM Script

# This is the SLURM header.
# It is ignored by the bash interpreter,
# but parsed by sbatch.
# Complete list of options: https://slurm.schedmd.com/sbatch.html
# Note that on Elysium partition, time, and account must be provided.

#SBATCH --nodes=1                           # number of nodes
#SBATCH --partition=cpu                     # run in partition cpu (check list of partitions by running ´sinfo´ in terminal)
#SBATCH --cpus-per-task=8	                # number of CPUs for shared-memory parallelism
#SBATCH --mem-per-cpu=6GB	                # increase this when job fails due to low memory
#SBATCH --job-name="myjob"                  # name of the job in squeue
#SBATCH --time=48:00:00                     # estimated runtime (dd-hh:mm:ss)
#SBATCH --account=myaccount                 # project ID if applicable
#SBATCH --mail-type=ALL		                # send email when any events occur (job starting, ending, failing, etc.)
#SBATCH --mail-user=myemail@mydomain.com    # email address to which email is to be sent

### Insert command to execute here (replace Nstart and Nend with first and last timestep) ###
# julia MatrixBUG3D_gFP_script.jl Nstart Nend
