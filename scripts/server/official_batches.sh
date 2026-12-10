#!/bin/bash
# Submits the official chain (official_job.sh) for a list in batches, one batch at a time, so that the scratch copies of
# the calibrated events (a few GB an exposure, in ~/tuoyl) of jobs that run together stay far below the shared quota.
#   nohup bash official_batches.sh <list below ~/tuoyl/lists> <name> [<lines a batch, default 24>] > logs/<name>.driver 2>&1 &
# JOB=code/hpipeline_job.sh in the environment: the job script (default code/official_job.sh).
# SUBMITTED="00 01" in the environment: these batches are not submitted again, only waited for.
# MEM=12000 in the environment: memory asked for a job in MB (default 6000; a job that takes more is held by the system).
# Logs: ~/tuoyl/logs/<name>/<batch>/<line>.out|.err; a batch is over when every job wrote its "job end" line or is held
# (listed; a held job stays in the queue and is not touched here), or after 90 min.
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
    hep_sub -g hxmt -wt mid -m "${MEM:-6000}" -n "$n" -o "$log/%{ProcId}.out" -e "$log/%{ProcId}.err" "${JOB:-code/official_job.sh}" -argu "$part" "%{ProcId}" 2>&1 | tail -n 1 | tee "$log/cluster" ;; esac
    cluster=$(grep -o 'cluster [0-9]*' "$log/cluster" 2>/dev/null | cut -d' ' -f2)
    for i in $(seq 1 180); do
        ended=$(cat "$log"/*.out 2>/dev/null | grep -c '^job end')
        held=0
        [ -n "$cluster" ] && held=$(hep_q -u "$(id -un)" 2>/dev/null | awk -v c="$cluster" 'index($1, c ".") == 1 && $6 == "H"' | wc -l)
        [ $((ended + held)) -ge "$n" ] && break
        sleep 30
    done
    [ "${held:-0}" -gt 0 ] && hep_q -u "$(id -un)" 2>/dev/null | awk -v c="$cluster" 'index($1, c ".") == 1 && $6 == "H" {print "held: " $1}'
    echo "batch $b: $(cat "$log"/*.out 2>/dev/null | grep -c '^job end 0') of $n ended without error"
done
date; echo "all batches submitted and waited for"
