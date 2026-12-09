#!/bin/bash
# One batch job on the HXMT server: rebuilds the observation of one line of a list from the continuous data (1K).
#   hep_sub -g hxmt -wt mid -m 12000 -n <lines> -o "<log>/%{ProcId}.out" -e "<log>/%{ProcId}.err" job_1k.sh -argu <list> "%{ProcId}" <train|crab|check|check2>
# The list holds one "ObsID:TSTART:TSTOP" per line (scripts/server/rebuild_list.py); %{ProcId} (from 0) picks the line.
W=/hxmtfs/home/$(id -un)/tuoyl      # runs on the server under the account itself
case "$3" in
    train) OUT=reduced_1k ;;
    crab) OUT=reduced_crab_1k ;;
    check) OUT=check_1k ;;
    check2) OUT=check_1k_v2 ;;
    *) echo "mode train, crab, check or check2, got $3"; exit 2 ;;
esac
source /cvmfs/sft.cern.ch/lcg/views/LCG_107/x86_64-el9-gcc11-opt/setup.sh
export PYTHONPATH=$W/code/src:$PYTHONPATH OMP_NUM_THREADS=1
ITEM=$(sed -n "$(($2 + 1))p" "$1")
hostname; date
[ -n "$ITEM" ] || { echo "no such line"; exit 2; }
/usr/bin/time -v python3 $W/code/rebuild_1k.py --work $W --caldb $W/calib/caldb --hxmtsoft $W/calib/hxmtsoft \
    --sealed $W/code/sealed.txt --sealed-windows $W/code/sealed_windows.csv --out $OUT $ITEM
