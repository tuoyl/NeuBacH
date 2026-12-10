#!/bin/bash
# Submits the official chain (official_job.sh) for a list in batches, one batch at a time, so that the scratch copies of
# the calibrated events (a few GB an exposure, in ~/tuoyl) of jobs that run together stay far below the shared quota.
#   nohup bash official_batches.sh <list below ~/tuoyl/lists> <name> [<lines a batch, default 24>] > logs/<name>.driver 2>&1 &
# JOB=code/hpipeline_job.sh in the environment: the job script (default code/official_job.sh).
# SUBMITTED="00 01" in the environment: these batches are not submitted again, only waited for.
# Logs: ~/tuoyl/logs/<name>/<batch>/<line>.out|.err; a batch is over when every job wrote its "job end" line, or after 90 min.
W=/hxmtfs/home/$(id -un)/tuoyl
LIST=$W/lists/$1; NAME=$2; PER=${3:-24}
cd "$W" || exit 1
[ -s "$LIST" ] || { echo "no list $LIST"; exit 2; }
set --                # the setup script of the job system reads the positional parameters
source /cvmfs/common.ihep.ac.cn/software/hepjob/setup_hepjob.sh
# parts that exist are kept as they are: jobs of an earlier start may still read them
ls "$W/lists/$NAME".part.* > /dev/null 2>&1 || split -l "$PER" -d -a 2 "$LIST" "$W/lists/$NAME.part."
for part in "$W/lists/$NAME".part.*; do
    b=${part##*.}; n=$(wc -l < "$part"); log=$W/logs/$NAME/$b
    mkdir -p "$log"
    date; echo "batch $b: $n observations"
    case " ${SUBMITTED:-} " in *" $b "*) echo "batch $b: already submitted, waiting only" ;; *)
    hep_sub -g hxmt -wt mid -m 6000 -n "$n" -o "$log/%{ProcId}.out" -e "$log/%{ProcId}.err" "${JOB:-code/official_job.sh}" -argu "$part" "%{ProcId}" 2>&1 | tail -n 1 ;; esac
    for i in $(seq 1 180); do
        [ "$(cat "$log"/*.out 2>/dev/null | grep -c '^job end')" -ge "$n" ] && break
        sleep 30
    done
    echo "batch $b: $(cat "$log"/*.out 2>/dev/null | grep -c '^job end 0') of $n ended without error"
done
date; echo "all batches submitted and waited for"
