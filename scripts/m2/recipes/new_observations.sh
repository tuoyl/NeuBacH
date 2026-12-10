#!/bin/sh
# The unified model's predictions for observations that were in no fit, from their reduced data.
#
#   sh scripts/m2/recipes/new_observations.sh <reduced dir> <ids.txt> <template predictions.parquet | trees:<tree root>> <work dir> <model.pt> [options of predict.py]
#
# Every step the inputs of the development blank sky went through between 0031 and 0045, in one pass and with the
# code as it is now (the development caches were patched step by step: docs/experiments/sealed-0003-dry-run.md):
#   build.py           CsI peaks and gains of the listed exposures (the trend of the gains with the peaks of PEAKS),
#                      the table of seconds (load_exposure: the SAA timers counted again where the flag missed a
#                      passage, the flag of the short-pulse state)
#   forward.py predict with trees:<tree root> as the template: the predictions of the trees of that root on this table
#                      (<work dir>/trees.parquet), which are then the template
#   wide_band.py       counts of the two wide-field detectors
#   input_table.py     both repairs of the detector boxes (silent CsI completed, events delivered twice counted once),
#                      the flags, the rows that change and the wide-field counts of the doubled seconds
#   cache.py --all     the arrays of the model, with the dose states from the launch on
#   add_states.py      the two-step chain state of 0039 (the dose through the 86-day filter twice)
#   template_rows.py   the columns of the template that the recounted SAA timers change
#   predict.py         the predictions in the layout of the template (the tree predictions of the same seconds)
#
# The template gives the rows and the columns the products read; its p_## are replaced. Inputs that do not belong to
# the observations (the same for every call unless the environment names others):
#   PEAKS    the CsI peaks of the development blank sky: the trend the gain of an exposure is weighed against needs
#            neighbours in time, which a sparse list does not have (build.py --peaks-with)
#   SHARES   the box shares of the development blank sky (a silent box is completed from the exposures before it)
#   BLIND    a models_live with the trees of the blind detector (only for the columns blind_*_pred of rows.parquet)
#   STATES   the dose states: particle monitor of the continuous housekeeping, no detector counts, no observation
# Where no exposure has a second to repair, input_table.py and template_rows.py say so and write nothing: the table
# of build.py is then the input table, and the template keeps its columns.
# Written to <work dir>: predictions.parquet, wide_band.parquet (for the scorecard), the intermediate files and logs/
# (commit.txt: the commit of the code). No script overwrites a file.
# The recipe does not start with uncommitted changes in src or scripts (the commit in the log is then the code that
# ran), nor in a work directory that exists. RESUME=1 in the environment continues a call that stopped: a step whose
# result exists is not made again.
set -e
RED=$1; IDS=$2; TEMPLATE=$3; W=$4; MODEL=$5
shift 5
PY=".venv/Scripts/python.exe -I"
PEAKS=${PEAKS:-D:/NeuBacH/y17_25r/csi_peaks.parquet}
SHARES=${SHARES:-E:/NeuBacH/inputs_v1/box_shares.parquet}
BLIND=${BLIND:-D:/NeuBacH/y17_22r/models_live}
STATES=${STATES:-D:/NeuBacH/m2_forward/states_launch_2025.npz}
[ -n "$(git status --short -- src scripts)" ] && { echo "uncommitted changes in src or scripts"; exit 5; }
[ -e $W ] && [ "$RESUME" != 1 ] && { echo "$W exists (RESUME=1 continues a call that stopped)"; exit 3; }
[ -e $W/predictions.parquet ] && { echo "$W/predictions.parquet exists"; exit 3; }
L=$W/logs
mkdir -p $W/root $L
git rev-parse HEAD >> $L/commit.txt
[ -f $W/root/table.parquet ] || $PY scripts/cross_year/build.py $W/root $IDS --reduced $RED --processes 4 --peaks-with $PEAKS > $L/build.log 2>&1
case $TEMPLATE in trees:*)
  [ -f $W/trees.parquet ] || $PY scripts/cross_year/forward.py predict $W/root ${TEMPLATE#trees:} 0 $W/trees.parquet > $L/trees.log 2>&1
  TEMPLATE=$W/trees.parquet;;
esac
[ -f $W/root/wide_band.parquet ] || $PY scripts/cross_year/wide_band.py $W/root/wide_band.parquet $RED -p 4 > $L/wide_band.log 2>&1
if [ ! -d $W/inputs ] && ! grep -qs "nothing to repair" $L/input_table.log; then
  $PY scripts/m2/input_table.py $W/root/csi_gain.parquet $SHARES $W/root/table.parquet $BLIND $W/inputs $RED --wide $W/root/wide_band.parquet > $L/input_table.log 2>&1 \
    || grep -q "nothing to repair" $L/input_table.log || { echo "input_table.py failed"; exit 4; }
fi
ROWS=""; TABLE=$W/root/table.parquet; WIDE=$W/root/wide_band.parquet
if [ -d $W/inputs ]; then ROWS="--rows $W/inputs/rows.parquet"; TABLE=$W/inputs/table.parquet; WIDE=$W/inputs/wide_band.parquet; fi
[ -f $W/wide_band.parquet ] || cp -p $WIDE $W/wide_band.parquet
[ -d $W/cache_l ] || $PY scripts/m2/cache.py $TABLE $STATES $W/cache_l 0 --all > $L/cache.log 2>&1
[ -d $W/cache ] || $PY scripts/m2/add_states.py $STATES $W/cache_l $W/cache "2056.7>2056.7" 86d2 > $L/add_states.log 2>&1
if [ ! -f $W/template_rows.parquet ]; then
  $PY scripts/m2/template_rows.py $TABLE $TEMPLATE $W/template_rows.parquet > $L/template_rows.log 2>&1 \
    || grep -q "no exposure differs from the template" $L/template_rows.log || { echo "template_rows.py failed"; exit 4; }
fi
[ -f $W/template_rows.parquet ] && ROWS="$ROWS --rows $W/template_rows.parquet"
echo "table $TABLE; wide band $WIDE; rows options: $ROWS" > $L/choices.txt
$PY scripts/m2/predict.py $TEMPLATE $W/cache $W/predictions.parquet --model $MODEL $ROWS "$@" > $L/predict.log 2>&1
echo "new_observations: done"
