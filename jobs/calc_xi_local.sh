#!/bin/bash
# Run scripts/calc_xi.py for several redshift bins on this machine, detached from the terminal
# so that it keeps running after logout:
#   setsid nohup jobs/calc_xi_local.sh [bins...] > logs/calc_xi_local.log 2>&1 < /dev/null &
# Default: all five bins of the default cutout. Extra options go in CALC_XI_ARGS, and LABEL names the log files, e.g.
#   CALC_XI_ARGS="--cutout fs2_fdfc --ra-range 300 60 --upweight --theta-cut 0.05" LABEL=fs2_fdfc_autumn_upweighted \
#       setsid nohup jobs/calc_xi_local.sh > ... &
cd "$(dirname "$0")/.."
mkdir -p logs
NTHREADS=${NTHREADS:-32}
for i in ${@:-0 1 2 3 4}
do
    echo "$(date '+%F %T') bin $i started"
    venv/bin/python scripts/calc_xi.py $i --nthreads $NTHREADS $CALC_XI_ARGS > logs/calc_xi${LABEL:+_$LABEL}_z$i.log 2>&1
    echo "$(date '+%F %T') bin $i finished with exit code $?"
done
echo "$(date '+%F %T') all done"
