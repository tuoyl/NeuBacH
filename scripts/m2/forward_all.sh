#!/bin/sh
# The structured model through the pipeline of the trees, start to finish: three fits that each leave a fold out
# (cross-predictions for the calibrations), one fit on everything before the cut, predictions of the blank sky after
# the cut and of the two Crab sets, the calibrations of calibrate.sh.
#
#   sh scripts/m2/forward_all.sh <tree root of the same cut> <new root> <cut> <Crab dir of the tree root> <new Crab dir> <Crab-new dir of the tree root> <new Crab-new dir> [options of fit.py]
#
# The tree root gives the training table, the folds (column "fold" of its cross-predictions), the forward predictions
# as a template and the trees of the blind detector. Caches (cache.py --all): D:/NeuBacH/m2_forward/cache_all,
# cache_crab, cache_crab_new2 (dose states to day 4850). A cut after the last observation (e.g. 1e12) fits on everything; then there are no
# forward predictions. Nothing existing is overwritten.
# CACHE_BLANK, CACHE_CRAB, CACHE_CRAB_NEW in the environment name other caches (e.g. those made from the launch on,
# with the dose states of dose_states.py --before); FIRST is then the first mission second of the table of the new root.
# SEEDS in the environment (e.g. "1 2 3"): every fit is repeated with these seeds (tags fold_K_sN, all_sN) and predict.py
# averages the rates of all seeds of a fit.
# PREDICT_OPTS in the environment is passed to every call of predict.py (e.g. --edge).
# CACHE_CROSS in the environment: the cache of the three fold fits and of the cross-predictions, when it differs from that
# of the fit on everything (0037: dose states that, for every observation, rest only on the other folds).
# What uses data after the cut although the fit does not: as for the trees (forward_all.sh of scripts/cross_year), the
# exposure loss and the CsI gain table.
set -e
SRC=$1; NEW=$2; CUT=$3; CRABT=$4; CRABF=$5; CRABNT=$6; CRABNF=$7
shift 7
PY=".venv/Scripts/python.exe -I"
C=D:/NeuBacH/m2_forward
CB=${CACHE_BLANK:-$C/cache_all}; CX=${CACHE_CROSS:-$CB}; CC=${CACHE_CRAB:-$C/cache_crab}; CN=${CACHE_CRAB_NEW:-$C/cache_crab_new2}
M=$NEW/models_live; L=$NEW/logs
mkdir -p $NEW $L $CRABF $CRABNF $NEW/cross_live
$PY scripts/m2/root.py $SRC $NEW $FIRST > $L/root.log 2>&1
for k in 0 1 2; do
  [ -f $NEW/fits/fold_$k/model.pt ] || $PY scripts/m2/fit.py $CX $NEW/fits --cut $CUT --tag fold_$k --exclude $SRC/predictions_any_elevation.parquet $k --no-compare "$@" > $L/fit_fold_$k.log 2>&1
done
[ -f $NEW/fits/all/model.pt ] || $PY scripts/m2/fit.py $CB $NEW/fits --cut $CUT --tag all --no-compare "$@" > $L/fit_all.log 2>&1
for s in $SEEDS; do
  for k in 0 1 2; do
    [ -f $NEW/fits/fold_${k}_s$s/model.pt ] || $PY scripts/m2/fit.py $CX $NEW/fits --cut $CUT --tag fold_${k}_s$s --seed $s --exclude $SRC/predictions_any_elevation.parquet $k --no-compare "$@" > $L/fit_fold_${k}_s$s.log 2>&1
  done
  [ -f $NEW/fits/all_s$s/model.pt ] || $PY scripts/m2/fit.py $CB $NEW/fits --cut $CUT --tag all_s$s --seed $s --no-compare "$@" > $L/fit_all_s$s.log 2>&1
done
echo "fits done"; date
[ -f $NEW/predictions_any_elevation.parquet ] || $PY scripts/m2/predict.py $SRC/predictions_any_elevation.parquet $CX $NEW/predictions_any_elevation.parquet --folds $NEW/fits fold_ $PREDICT_OPTS > $L/predict_cross.log 2>&1
[ -f $NEW/cross_live/test_predictions.parquet ] || cp $NEW/predictions_any_elevation.parquet $NEW/cross_live/test_predictions.parquet
[ -f $CRABF/predictions.parquet ] || $PY scripts/m2/predict.py $CRABT/predictions.parquet $CC $CRABF/predictions.parquet --model $NEW/fits/all/model.pt $PREDICT_OPTS > $L/predict_crab.log 2>&1
[ -f $CRABNF/predictions.parquet ] || $PY scripts/m2/predict.py $CRABNT/predictions.parquet $CN $CRABNF/predictions.parquet --model $NEW/fits/all/model.pt $PREDICT_OPTS > $L/predict_crab_new.log 2>&1
for f in seconds.parquet wide_band.parquet; do [ -f $CRABF/$f ] || cp -p D:/NeuBacH/crab/$f $CRABF/$f; done
echo "predictions done"; date
mkdir -p $CRABF/probe
$PY scripts/cross_year/crab_probe.py $CRABF/predictions.parquet $CRABF/seconds.parquet $CRABF/probe 128 > $L/crab_probe_first.log 2>&1
cp $CRABF/probe/exposure_loss.json $M/exposure_loss.json
$PY scripts/cross_year/product_reference.py $NEW D:/NeuBacH/reduced3 > $L/product_reference.log 2>&1
echo "reference done"; date
sh scripts/cross_year/calibrate.sh $NEW $NEW $CRABF
echo "calibrations done"; date
if [ -f $SRC/forward/test_predictions.parquet ]; then
  $PY scripts/m2/predict.py $SRC/forward/test_predictions.parquet $CB $NEW/forward/test_predictions.parquet --model $NEW/fits/all/model.pt $PREDICT_OPTS > $L/forward_predict.log 2>&1
  echo "forward predictions done"; date
fi
