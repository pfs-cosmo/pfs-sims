#!/bin/bash
# Power spectra and Gaussian covariances of the fibre-assigned DR1 mock (cutout dr1, see scripts/dr1.py) on this
# machine, detached from the terminal so that it keeps running after logout:
#   setsid nohup jobs/dr1_local.sh > logs/dr1/dr1_local.log 2>&1 < /dev/null &
# Before: the fiber-assignment run dr1 with its catalogue and randoms, and scripts/dr1_forecast.py fiducial.
# After:  scripts/dr1_forecast.py report.
# Environment: ZBINS (default: "1 2 0 3 4"), NTHREADS (32), N_FISHER (20), N_COV (4).
# The two pieces of DR1 (spring: RA 100-177, autumn: RA 300-60) are measured separately: galaxies with a fibre,
# weighted (--upweight), without pairs closer than 0.05 deg. The covariance uses the monopole and quadrupole of the
# fiducial signal (--cov-lmax 2): the hexadecapole is a few per cent of the monopole and would make it 2.5 times slower.
# Finished Monte Carlo realizations are cached, so a stopped run resumes where it left off.
cd "$(dirname "$0")/.."
mkdir -p logs/dr1
NTHREADS=${NTHREADS:-32}
ZEDGES=(0.6 0.9 1.2 1.5 1.9 2.3)
for i in ${ZBINS:-1 2 0 3 4}
do
    for range in "100 177" "300 60"
    do
        fiducial=output/dr1/pk_fiducial_${ZEDGES[$i]}-${ZEDGES[$((i+1))]}.dat
        echo "$(date '+%F %T') RA $range, bin $i started"
        venv/bin/python scripts/measure_pk.py $i --cutout dr1 --ra-range $range --upweight --theta-cut 0.05 \
            --n-fisher ${N_FISHER:-20} --n-cov ${N_COV:-4} --pk-cov $fiducial --cov-lmax 2 \
            --nthreads $NTHREADS $MEASURE_PK_ARGS > "logs/dr1/measure_pk_${range/ /-}_$i.log" 2>&1
        echo "$(date '+%F %T') RA $range, bin $i finished with exit code $?"
    done
done
echo "$(date '+%F %T') all done"
