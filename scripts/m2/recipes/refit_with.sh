#!/bin/sh
# The unified model fitted again with new blank-sky observations in the fit (experiment 0054): the recipe of the root
# E:/NeuBacH/m2_allm1 (0043 fits, 0045 calibrations, 0050 Crab predictions) with every setting as it was; only the
# list of the fit changes.
#
#   sh scripts/m2/recipes/refit_with.sh <work dir of new_observations.sh> <before: mission second> <new root> <name> <inputs dir>
#
#   <work dir>   the new observations from their reduced data (cache/, trees.parquet); those that start before
#                <before> go into the fit, the later ones are predicted forward
#   <new root>   the model root that is written; <name>: the Crab directories are E:/NeuBacH/crab_<name>, crab_new_<name>
#   <inputs dir> the combined cache and the folds (refit_inputs.py), written here
#
# Steps:
#   refit_inputs.py   the cache of the fits of 0043 with the seconds of the new observations appended; their folds
#   root.py           the table of the root: that of the reference (the calibrations keep their sample of observations)
#   fit.py            16 fits: three folds and all, seeds 0 to 3, the options of 0043 (fits/*/log.json of the reference)
#   predict.py        Crab as 0050 (the rows of source_in_csi.py; they depend on the reference's Crab predictions only)
#   forward_all.sh    cross-predictions of the blank sky of the reference, the reference of the products, all calibrations
#   predict.py        the new observations: every one by the fit on everything (<new root>/new/predictions.parquet: in the
#                     fit before <before>, forward after it) and those in the fit by the fold fits (cross.parquet)
# The new observations enter the fits only: the calibrations are made on the blank sky of the reference, so that the
# scorecard of the root can be judged against that of the reference row by row.
# The script does not start with uncommitted changes in src or scripts, nor when the root or the inputs exist.
set -e
WORK=$1; BEFORE=$2; NEW=$3; NAME=$4; IN=$5
PY=".venv/Scripts/python.exe -I"
BASE=${BASE:-E:/NeuBacH/inputs_v1/cache_all_lcs2}
TREES=${TREES:-D:/NeuBacH/y17_25r}
MON="veto_s32,large_evt_s32,pm_s32,self_csi_s256,blind_26-30_s256,blind_30-50_s256,blind_50-80_s256,blind_80-100_s256,blind_100-150_s256,csi_b0_s256,csia_b0_s256,csi_b1_s256,csia_b1_s256,csi_b2_s256,csia_b2_s256,csi_b3_s256,csia_b3_s256,csi_b4_s256,csia_b4_s256,csi_b5_s256,csia_b5_s256,csi_b6_s256,csia_b6_s256,csi_b7_s256,csia_b7_s256,csi_b8_s256,csia_b8_s256"
FIT="--cut 1e12 --no-compare --epochs 120 --last --monitors $MON --monitor-activation csi_b,self_csi,blind_ --occulted 3"
ROWS="--rows E:/NeuBacH/inputs_v1/rows.parquet --rows E:/NeuBacH/saa_rows/rows.parquet"
[ -n "$(git status --short -- src scripts)" ] && { echo "uncommitted changes in src or scripts"; exit 5; }
if [ "$RESUME" != 1 ]; then
  [ -e $NEW ] && { echo "$NEW exists (RESUME=1 continues a call that stopped)"; exit 3; }
  [ -e $IN ] && { echo "$IN exists"; exit 3; }
fi
[ -d $IN/cache ] || $PY scripts/m2/recipes/refit_inputs.py $BASE $WORK $BEFORE $TREES/predictions_any_elevation.parquet $IN
L=$NEW/logs
mkdir -p $NEW/fits $NEW/cross_live $L $NEW/new
git rev-parse HEAD >> $L/commit.txt
cp -p $IN/new_observations.txt $L/new_observations.txt
[ -f $NEW/table.parquet ] || $PY scripts/m2/root.py $TREES $NEW 0 --table-only --rows E:/NeuBacH/saa_rows/rows.parquet > $L/root_table.log 2>&1
date
for s in 0 1 2 3; do
  if [ $s = 0 ]; then T=""; SEED=""; else T="_s$s"; SEED="--seed $s"; fi
  for k in 0 1 2; do
    [ -f $NEW/fits/fold_$k$T/model.pt ] || $PY scripts/m2/fit.py $IN/cache $NEW/fits --tag fold_$k$T $SEED --exclude $IN/folds.parquet $k $FIT > $L/fit_fold_$k$T.log 2>&1
  done
  [ -f $NEW/fits/all$T/model.pt ] || $PY scripts/m2/fit.py $IN/cache $NEW/fits --tag all$T $SEED $FIT > $L/fit_all$T.log 2>&1
done
echo "fits done"; date
for s in crab crab_new; do
  O=E:/NeuBacH/${s}_$NAME; mkdir -p $O
  [ -f $O/source_rows.parquet ] || $PY scripts/m2/source_in_csi.py E:/NeuBacH/bcsi2/r2cache_$s $O/source_rows.parquet --table scripts/m2/crab_in_csi_v2.json --strength-from E:/NeuBacH/${s}_m2allh3/predictions.parquet > $L/source_in_csi_$s.log 2>&1
  [ -f $O/predictions.parquet ] || $PY scripts/m2/predict.py E:/NeuBacH/${s}_m2allh3/predictions.parquet E:/NeuBacH/bcsi2/r2cache_$s $O/predictions.parquet --model $NEW/fits/all/model.pt $ROWS --rows $O/source_rows.parquet > $L/predict_$s.log 2>&1
done
echo "Crab predictions done"; date
FIRST=0 CACHE_BLANK=$IN/cache CACHE_CRAB=E:/NeuBacH/bcsi2/r2cache_crab CACHE_CRAB_NEW=E:/NeuBacH/bcsi2/r2cache_crab_new SEEDS='1 2 3' PREDICT_OPTS="$ROWS" \
  sh scripts/m2/forward_all.sh $TREES $NEW 1e12 D:/NeuBacH/crab_r5 E:/NeuBacH/crab_$NAME D:/NeuBacH/crab_new5 E:/NeuBacH/crab_new_$NAME \
  --epochs 120 --last --monitors "$MON" --monitor-activation csi_b,self_csi,blind_ --occulted 3
# as new_observations.sh predicted them: the rows of template_rows.py when it wrote any
NR=""; [ -f $WORK/template_rows.parquet ] && NR="--rows $WORK/template_rows.parquet"
[ -f $NEW/new/predictions.parquet ] || $PY scripts/m2/predict.py $WORK/trees.parquet $WORK/cache $NEW/new/predictions.parquet --model $NEW/fits/all/model.pt $NR > $L/predict_new.log 2>&1
[ -f $NEW/new/cross.parquet ] || $PY scripts/m2/predict.py $IN/new_template.parquet $IN/cache $NEW/new/cross.parquet --folds $NEW/fits fold_ $NR > $L/predict_new_cross.log 2>&1
echo "refit_with: done"; date
