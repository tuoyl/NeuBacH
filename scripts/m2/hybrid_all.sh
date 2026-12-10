#!/bin/sh
# The hybrid (total of the trees, shape of the structured model) as a model root with its calibrations.
#
#   sh scripts/m2/hybrid_all.sh <tree root> <structured root> <new root> <Crab dir of the trees> <Crab dir of the structured model> <new Crab dir> <Crab-new of the trees> <Crab-new of the structured model> <new Crab-new dir>
#
# Cross-predictions of the blank sky and the predictions of the two Crab sets are made by hybrid.py; then the exposure
# loss (crab_probe.py), the reference (product_reference.py) and the calibrations (calibrate.sh) as for any root.
# HYBRID_OPTS in the environment is passed to every call of hybrid.py (e.g. --narrow 2 --where good).
# With forward predictions in both roots their hybrid is written too. Nothing existing is overwritten.
set -e
T=$1; S=$2; NEW=$3; CT=$4; CS=$5; CF=$6; CNT=$7; CNS=$8; CNF=$9
PY=".venv/Scripts/python.exe -I"
M=$NEW/models_live; L=$NEW/logs
mkdir -p $NEW $L $M $CF $CNF $NEW/cross_live
[ -f $NEW/table.parquet ] || $PY scripts/m2/root.py $T $NEW 0 --table-only > $L/root.log 2>&1      # the columns the calibrations read, not a copy of the table
for f in wide_band.parquet csi_gain.parquet csi_peaks.parquet; do [ -f $NEW/$f ] || cp -p $T/$f $NEW/$f; done
for f in features.json blind_lo.txt blind_hi.txt; do [ -f $M/$f ] || cp -p $T/models_live/$f $M/$f; done
[ -f $NEW/predictions_any_elevation.parquet ] || $PY scripts/m2/hybrid.py $T/predictions_any_elevation.parquet $S/predictions_any_elevation.parquet $NEW/predictions_any_elevation.parquet $HYBRID_OPTS > $L/hybrid_cross.log 2>&1
[ -f $NEW/cross_live/test_predictions.parquet ] || cp $NEW/predictions_any_elevation.parquet $NEW/cross_live/test_predictions.parquet
[ -f $CF/predictions.parquet ] || $PY scripts/m2/hybrid.py $CT/predictions.parquet $CS/predictions.parquet $CF/predictions.parquet $HYBRID_OPTS > $L/hybrid_crab.log 2>&1
[ -f $CNF/predictions.parquet ] || $PY scripts/m2/hybrid.py $CNT/predictions.parquet $CNS/predictions.parquet $CNF/predictions.parquet $HYBRID_OPTS > $L/hybrid_crab_new.log 2>&1
for f in seconds.parquet wide_band.parquet; do [ -f $CF/$f ] || cp -p D:/NeuBacH/crab/$f $CF/$f; done
echo "hybrid predictions done"; date
mkdir -p $CF/probe
$PY scripts/cross_year/crab_probe.py $CF/predictions.parquet $CF/seconds.parquet $CF/probe 128 > $L/crab_probe_first.log 2>&1
cp $CF/probe/exposure_loss.json $M/exposure_loss.json
$PY scripts/cross_year/product_reference.py $NEW D:/NeuBacH/reduced3 > $L/product_reference.log 2>&1
sh scripts/cross_year/calibrate.sh $NEW $NEW $CF
echo "calibrations done"; date
if [ -f $T/forward/test_predictions.parquet ] && [ -f $S/forward/test_predictions.parquet ]; then
  $PY scripts/m2/hybrid.py $T/forward/test_predictions.parquet $S/forward/test_predictions.parquet $NEW/forward/test_predictions.parquet $HYBRID_OPTS > $L/hybrid_forward.log 2>&1
  echo "forward predictions done"; date
fi
