#!/bin/sh
# The unified model's predictions for observations that were in no fit, from their reduced data.
#
#   sh scripts/m2/recipes/new_observations.sh <reduced dir> <ids.txt> <template predictions.parquet> <work dir (new)> <model.pt> [options of predict.py]
#
# Every step the inputs of the development blank sky went through between 0031 and 0045, in one pass and with the
# code as it is now (the development caches were patched step by step: docs/experiments/sealed-0003-dry-run.md):
#   build.py         CsI peaks and gains of the listed exposures, the table of seconds (load_exposure: the SAA timers
#                    counted again where the flag missed a passage, the flag of the short-pulse state)
#   wide_band.py     counts of the two wide-field detectors
#   input_table.py   both repairs of the detector boxes (silent CsI completed, events delivered twice counted once),
#                    the flags, the rows that change and the wide-field counts of the doubled seconds
#   cache.py --all   the arrays of the model, with the dose states from the launch on
#   add_states.py    the two-step chain state of 0039 (the dose through the 86-day filter twice)
#   saa_rows.py      the columns of the template that the recounted SAA timers change
#   predict.py       the predictions in the layout of the template (the tree predictions of the same seconds)
#
# The template gives the rows and the columns the products read; its p_## are replaced. Inputs that do not belong to
# the observations (the same for every call unless the environment names others):
#   SHARES   the box shares of the development blank sky (a silent box is completed from the exposures before it)
#   BLIND    a models_live with the trees of the blind detector (only for the columns blind_*_pred of rows.parquet)
#   STATES   the dose states: particle monitor of the continuous housekeeping, no detector counts, no observation
# Where no exposure has a second to repair, input_table.py and saa_rows.py say so and write nothing: the table of
# build.py is then the input table, and the template keeps its columns.
# Nothing existing is overwritten. The commit of the code is written to <work dir>/logs/commit.txt.
set -e
RED=$1; IDS=$2; TEMPLATE=$3; W=$4; MODEL=$5
shift 5
PY=".venv/Scripts/python.exe -I"
SHARES=${SHARES:-E:/NeuBacH/inputs_v1/box_shares.parquet}
BLIND=${BLIND:-D:/NeuBacH/y17_22r/models_live}
STATES=${STATES:-D:/NeuBacH/m2_forward/states_launch_2025.npz}
[ -e $W ] && { echo "$W exists"; exit 3; }
L=$W/logs
mkdir -p $W/root $L
git rev-parse HEAD > $L/commit.txt
git status --short -- src scripts > $L/uncommitted.txt
$PY scripts/cross_year/build.py $W/root $IDS --reduced $RED --processes 4 > $L/build.log 2>&1
$PY scripts/cross_year/wide_band.py $W/root/wide_band.parquet $RED -p 4 > $L/wide_band.log 2>&1
ROWS=""; TABLE=$W/root/table.parquet
if $PY scripts/m2/input_table.py $W/root/csi_gain.parquet $SHARES $W/root/table.parquet $BLIND $W/inputs $RED --wide $W/root/wide_band.parquet > $L/input_table.log 2>&1; then
  ROWS="--rows $W/inputs/rows.parquet"; TABLE=$W/inputs/table.parquet
else
  grep -q "nothing to repair" $L/input_table.log || { echo "input_table.py failed"; exit 4; }
fi
$PY scripts/m2/cache.py $TABLE $STATES $W/cache_l 0 --all > $L/cache.log 2>&1
$PY scripts/m2/add_states.py $STATES $W/cache_l $W/cache "2056.7>2056.7" 86d2 > $L/add_states.log 2>&1
if $PY scripts/m2/saa_rows.py $W/saa_rows.parquet $RED $TEMPLATE > $L/saa_rows.log 2>&1; then
  ROWS="$ROWS --rows $W/saa_rows.parquet"
else
  grep -q "no exposure with a missed passage" $L/saa_rows.log || { echo "saa_rows.py failed"; exit 4; }
fi
echo "table $TABLE; rows options: $ROWS" > $L/choices.txt
$PY scripts/m2/predict.py $TEMPLATE $W/cache $W/predictions.parquet --model $MODEL $ROWS "$@" > $L/predict.log 2>&1
echo "new_observations: done"
