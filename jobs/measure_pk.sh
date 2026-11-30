#!/bin/bash
#PBS -N measure_pk
#PBS -l walltime=24:00:00
#PBS -q small
#PBS -j oe
#PBS -l nodes=1:ppn=52

# Submit from the repository root: qsub jobs/measure_pk.sh
# Set FS2_PFS_DIR if the catalogues are not in ./catalogs, e.g.
#   qsub -v FS2_PFS_DIR=/lustre/work/osatokn/FS2_PFS jobs/measure_pk.sh
# The Monte Carlo realizations are cached, so a job that runs out of time can simply be resubmitted.

export OMP_NUM_THREADS=52
cd $PBS_O_WORKDIR

source venv/bin/activate
mkdir -p logs

for i in `seq 0 4`
do
    python scripts/measure_pk.py $i --nthreads 52 > logs/measure_pk_$i.log 2>&1
done
