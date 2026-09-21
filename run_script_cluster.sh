#!/bin/bash
TEMPJOBSCRIPT=$1
JOBSCRIPT=$2
JULIASCRIPT=$3
NS=$(cat "$4")
IFS=" "
COUNTER=1
for N in $NS
do
	# Extract Nstart and Nend from tuple "Nstart,Nend"
	IFS=","
	set $N
	echo "Running script $JULIASCRIPT with Nstart = $1, Nend = $2..."

	# Overwrite contents of $JOBSCRIPT with that of $TEMPJOBSCRIPT,
	# then add the command to be executed to $JOBSCRIPT.
	# (In this case, the command is `julia` and takes
	# the input arguments $JULIASCRIPT, Nstart, and Nend.)
	cat $TEMPJOBSCRIPT > $JOBSCRIPT
	echo "julia $JULIASCRIPT $1 $2" >> $JOBSCRIPT

	# Submit $JOBSCRIPT and start a job. The flag `--parsable`
	# makes it so that the `sbatch` command returns the job ID,
	# which is used for setting up job dependencies.
	if [ $COUNTER = 1 ]
	then
		ID=$(sbatch --parsable $JOBSCRIPT)
	else	
		ID=$(sbatch --parsable --dependency=afterok:$ID $JOBSCRIPT)
	fi

	### Test block of same format as the previous block.
	### For testing, comment out the previous block and
	### uncomment this block.
	#cat $TEMPJOBSCRIPT > $JOBSCRIPT
	#echo "echo \"Job Nummer $COUNTER meldet sich zum Dienst!\"" >> $JOBSCRIPT
	##cat $JOBSCRIPT
	#if [ $COUNTER = 1 ]
	#then
	#	echo "ID=\$(sbatch --parsable $JOBSCRIPT)"
	#else	
	#	echo "ID=\$(sbatch --parsable --dependency=afterok:$COUNTER $JOBSCRIPT)"
	#fi

	COUNTER=$(($COUNTER+1))
done
