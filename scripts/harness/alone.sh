#!/bin/sh
# Every observation of a list through scripts/m2/recipes/new_observations.sh on its own: what a user with one new
# observation gets (the gain trend of its CsI peaks has only the development blank sky for neighbours).
#
#   sh scripts/harness/alone.sh <reduced dir> <ids.txt> <out dir> <model.pt> [<tree root>]
#
# Written: <out dir>/<ObsID>/ (the work directory of the recipe for that observation alone), <out dir>/<ObsID>.txt
# (its list), <out dir>/failed.txt when a call failed. An observation whose predictions exist is skipped; one whose
# work directory exists without them is continued (RESUME=1). scripts/harness/alone_join.py puts the results together.
RED=$1; IDS=$2; OUT=$3; MODEL=$4; TREES=${5:-D:/NeuBacH/y17_25r}
mkdir -p "$OUT"
for i in $(cat "$IDS"); do
  [ -f "$OUT/$i/predictions.parquet" ] && continue
  R=0; [ -e "$OUT/$i" ] && R=1
  echo "$i" > "$OUT/$i.txt"
  RESUME=$R sh scripts/m2/recipes/new_observations.sh "$RED" "$OUT/$i.txt" "trees:$TREES" "$OUT/$i" "$MODEL" || echo "$i" >> "$OUT/failed.txt"
  echo "$i done"
done
