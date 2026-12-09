#!/bin/bash
# Correlation function multipoles of the DR1 mock (cutout dr1, see scripts/dr1.py), about a minute per run:
#   jobs/dr1_xi_local.sh > logs/dr1/dr1_xi_local.log 2>&1
# Before: the fiber-assignment run dr1 with its catalogue and randoms. After: scripts/dr1_forecast.py xi.
# Environment: ZBINS (default: "0 1 2 3 4"), NTHREADS (32), P0_ALL (4190).
# The two pieces of DR1 (spring: RA 100-177, autumn: RA 300-60) are measured separately, as for the power spectrum,
# without pairs closer than 0.05 deg: the galaxies with a fibre with their kNN weights (--upweight), which is the
# DR1 sample, and all ELGs under the DR1 pointings, which is what the sample should reproduce. The density of the
# sample is that of all ELGs times the completeness FA_COMP (0.419 on average in DR1), so all ELGs get P_FKP = 4190
# to have the same FKP weights, i.e. the same weighting in redshift (tag fkpmatched, as in output/fs2_fdfc).
cd "$(dirname "$0")/.."
mkdir -p logs/dr1
NTHREADS=${NTHREADS:-32}
for i in ${ZBINS:-0 1 2 3 4}
do
    for range in "100 177" "300 60"
    do
        for label in knn all
        do
            sample="--upweight"
            [ $label = all ] && sample="--p0 ${P0_ALL:-4190} --tag _ra${range/ /-}_fkpmatched_thetacut0.05"
            echo "$(date '+%F %T') RA $range, bin $i, $label started"
            venv/bin/python scripts/calc_xi.py $i --cutout dr1 --ra-range $range $sample --theta-cut 0.05 \
                --nthreads $NTHREADS $CALC_XI_ARGS > "logs/dr1/calc_xi_${label}_${range/ /-}_$i.log" 2>&1
            echo "$(date '+%F %T') RA $range, bin $i, $label finished with exit code $?"
        done
    done
done
echo "$(date '+%F %T') all done"
