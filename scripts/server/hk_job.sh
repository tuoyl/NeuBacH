#!/bin/bash
# One batch job: the daily housekeeping tables of one month.  hep_sub -g hxmt -wt short -m 2000 -n <months> -o ... -e ... hk_job.sh -argu <list of months> "%{ProcId}"
W=/hxmtfs/home/$(id -un)/tuoyl      # runs on the server under the account itself
source /cvmfs/sft.cern.ch/lcg/views/LCG_107/x86_64-el9-gcc11-opt/setup.sh
M=$(sed -n "$(($2 + 1))p" "$1")
[ -n "$M" ] || exit 2
hostname; date
DAYS=$(for d in $(seq 1 31); do date -d "${M:0:4}-${M:4:2}-$d" +%Y%m%d 2>/dev/null; done | sort -u | grep "^$M")
python3 $W/code/housekeeping_day.py $DAYS --work $W
echo FINISHED
