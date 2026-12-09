#!/bin/bash
# One batch job on the HXMT server: reduces the observations of one line of a list.
#   hep_sub -g hxmt -wt mid -m 9000 -n <lines> -o "<log>/%{ProcId}.out" -e "<log>/%{ProcId}.err" job.sh -argu <list> "%{ProcId}" <train|sealed|crab|source>
# The list holds one or more ObsIDs per line, separated by blanks; %{ProcId} (from 0) picks the line. "sealed" is the
# mode --only-sealed of server_reduce.py. The largest blank-sky observation (23 ks) took 8.3 GB and 2 min.
W=/hxmtfs/home/$(id -un)/tuoyl      # runs on the server under the account itself
case "$3" in
    train) MODE=() ;;
    sealed) MODE=(--only-sealed) ;;
    crab) MODE=(--out reduced_crab) ;;
    source) MODE=(--out reduced_src) ;;
    *) echo "mode train, sealed, crab or source, got '$3'"; exit 2 ;;
esac
source /cvmfs/sft.cern.ch/lcg/views/LCG_107/x86_64-el9-gcc11-opt/setup.sh
export PYTHONPATH=$W/code/src:$PYTHONPATH OMP_NUM_THREADS=1
IDS=$(sed -n "$(($2 + 1))p" "$1")
hostname; date
[ -n "$IDS" ] || { echo "no such line"; exit 2; }
/usr/bin/time -v python3 $W/code/server_reduce.py --work $W --caldb $W/calib/caldb --hxmtsoft $W/calib/hxmtsoft \
    --sealed $W/code/sealed.txt "${MODE[@]}" $IDS
