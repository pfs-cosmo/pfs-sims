#!/bin/bash
#PBS -N calc_xi
#PBS -l walltime=24:00:00
#PBS -q small
#PBS -j oe
#PBS -l nodes=1:ppn=52

# Submit from the repository root: qsub jobs/calc_xi.sh
# Set FS2_PFS_DIR if the catalogues are not in ./catalogs, e.g.
#   qsub -v FS2_PFS_DIR=/lustre/work/osatokn/FS2_PFS jobs/calc_xi.sh

export OMP_NUM_THREADS=52
cd $PBS_O_WORKDIR

source venv/bin/activate
mkdir -p logs
cp /dev/null logs/calc_xi.log

for i in `seq 0 4`
do
    python scripts/calc_xi.py $i --nthreads 52 >> logs/calc_xi.log
done
