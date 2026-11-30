#!/bin/bash
# Run scripts/measure_pk.py for several redshift bins on this machine, detached from the terminal
# so that it keeps running after logout:
#   setsid nohup jobs/measure_pk_local.sh [bins...] > logs/measure_pk_local.log 2>&1 < /dev/null &
# Default: all five bins of the default cutout. Extra options go in MEASURE_PK_ARGS, e.g.
#   MEASURE_PK_ARGS="--cutout 30x30deg2_cutout_noRSD" setsid nohup jobs/measure_pk_local.sh > ... &
# Finished Monte Carlo realizations are cached, so a stopped run resumes where it left off.
cd "$(dirname "$0")/.."
mkdir -p logs
NTHREADS=${NTHREADS:-32}
for i in ${@:-0 1 2 3 4}
do
    echo "$(date '+%F %T') bin $i started"
    venv/bin/python scripts/measure_pk.py $i --nthreads $NTHREADS $MEASURE_PK_ARGS > logs/measure_pk_$i.log 2>&1
    echo "$(date '+%F %T') bin $i finished with exit code $?"
done
echo "$(date '+%F %T') all done"
