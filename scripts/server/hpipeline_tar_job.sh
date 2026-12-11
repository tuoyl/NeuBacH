#!/bin/bash
# hpipeline_job.sh for one observation, then its output directory packed into one file: the shared account has a quota
# of files, and an exposure leaves about 25 small files. Nothing but what this job wrote is removed.
#   bash hpipeline_tar_job.sh <list> <line, from 0> [<out directory below ~/tuoyl, default hpipeline_raise>]
W=$HOME/tuoyl      # on the server the copy that runs spells the path out, as hpipeline_job.sh does
LIST=$1; LINE=$2; NAME=${3:-hpipeline_raise}; OUT=$W/$NAME
read -r OBS L1 < <(sed -n "$((LINE + 1))p" "$LIST")
[ -s "$OUT/$OBS.tar" ] && { echo "$OBS packed already"; echo "job end 0"; exit 0; }
bash "$W/code/hpipeline_job.sh" "$LIST" "$LINE" "$NAME" > "$OUT.$OBS.log" 2>&1
rc=$?
mkdir -p "$OUT/$OBS"; mv "$OUT.$OBS.log" "$OUT/$OBS/job.log"
tar -cf "$OUT/$OBS.tar.part" -C "$OUT" "$OBS" && mv "$OUT/$OBS.tar.part" "$OUT/$OBS.tar" && rm -rf "${OUT:?}/$OBS"
grep -h "^SKIP\|^FAILED" <(tar -xOf "$OUT/$OBS.tar" "$OBS/job.log" 2>/dev/null)
echo "job end $rc"
exit $rc
