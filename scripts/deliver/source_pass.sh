#!/bin/sh
# Second pass for an observation of a bright hard source: its own counts taken out of the CsI monitors, then predicted again.
#
#   sh scripts/deliver/source_pass.sh <work dir of new_observations.sh> <model.pt> [<table.json>]
#
# What the baseline does for the Crab (experiment 0050, scripts/m2/source_in_csi.py): the strength of the source in
# every observation is its net rate at 102-154 keV in the first pass (<work dir>/predictions.parquet), in units of the
# Crab; the counts of the table times that strength, for the share of the smoothing window in which the target is in
# view, are subtracted from the ten CsI monitors, and predict.py runs again with those rows. The table is measured on
# the Crab (default scripts/m2/crab_in_csi_v2.json): it holds for a source with the Crab's spectrum; for another
# spectrum it is not validated. Blank sky gets a strength near zero: on three forward observations -0.011 to +0.005 Crab
# and a background changed by less than 0.005 % (out/harness/source_pass/checks.json).
# Written to the work directory: source_rows.parquet, predictions_source.parquet (scripts/harness/alone_join.py takes
# it in place of predictions.parquet when it is there), logs/source_in_csi.log, logs/predict_source.log.
set -e
W=$1; MODEL=$2; TABLE=${3:-scripts/m2/crab_in_csi_v2.json}
PY=".venv/Scripts/python.exe -I"
[ -f $W/predictions.parquet ] || { echo "$W: no first pass"; exit 3; }
[ -f $W/predictions_source.parquet ] && { echo "$W/predictions_source.parquet exists"; exit 0; }
TEMPLATE=$W/trees.parquet
ROWS=$(sed -n 's/.*rows options: //p' $W/logs/choices.txt)
[ -f $W/source_rows.parquet ] || $PY scripts/m2/source_in_csi.py $W/cache $W/source_rows.parquet --table $TABLE --strength-from $W/predictions.parquet > $W/logs/source_in_csi.log 2>&1
$PY scripts/m2/predict.py $TEMPLATE $W/cache $W/predictions_source.parquet --model $MODEL $ROWS --rows $W/source_rows.parquet > $W/logs/predict_source.log 2>&1
echo "source pass: done"
