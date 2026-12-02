#!/bin/sh
# Retraining from the table of blank sky to calibrated models, and the Crab as the check (docs/plan.md 8.25).
#   sh scripts/cross_year/retrain_all.sh <root with table.parquet> <new root> <blank reduced directory> <Crab directory of the old models> <new Crab directory>
# The Crab directory holds table.parquet (inputs per second, apply_source.py), seconds.parquet and wide_band.parquet,
# which do not depend on the trees. Every step writes its log into <new root>/logs.
set -e
ROOT=$1; NEW=$2; REDUCED=$3; CRAB=$4; NEWCRAB=$5
PY=".venv/Scripts/python.exe -I"
M=$NEW/models_live
mkdir -p $NEW/logs $NEWCRAB
for f in table.parquet wide_band.parquet csi_peaks.parquet csi_gain.parquet; do [ -f $NEW/$f ] || cp -p $ROOT/$f $NEW/$f; done
$PY scripts/cross_year/retrain.py $ROOT $NEW 3 > $NEW/logs/retrain.log 2>&1
# source observations with the new trees
$PY scripts/cross_year/apply_source.py $NEWCRAB D:/NeuBacH/reduced_crab $NEW $CRAB/table.parquet > $NEW/logs/apply_crab.log 2>&1
for f in seconds.parquet wide_band.parquet; do [ -f $NEWCRAB/$f ] || cp -p $CRAB/$f $NEWCRAB/$f; done
# loss of exposure with the shield rate (fitted on the Crab), then the calibrations on cross-predicted blank sky
mkdir -p $NEWCRAB/probe
$PY scripts/cross_year/crab_probe.py $NEWCRAB/predictions.parquet $NEWCRAB/seconds.parquet $NEWCRAB/probe 128 > $NEW/logs/crab_probe_first.log 2>&1
cp $NEWCRAB/probe/exposure_loss.json $M/exposure_loss.json
$PY scripts/cross_year/product_reference.py $NEW $REDUCED > $NEW/logs/product_reference.log 2>&1
$PY scripts/cross_year/tie_fit.py $NEW $M > $NEW/logs/tie_fit.log 2>&1
$PY scripts/cross_year/occult_fit.py $NEW $M $NEW/occult_fit.npz > $NEW/logs/occult_fit.log 2>&1
$PY scripts/cross_year/aperture_fit.py $NEW $NEW/wide_band.parquet $NEWCRAB/predictions.parquet $NEWCRAB/seconds.parquet $NEWCRAB/wide_band.parquet $M > $NEW/logs/aperture_fit.log 2>&1
# light-curve errors on the seconds the products keep (experiment 0002)
$PY scripts/cross_year/tie_fit.py $NEW $M --product-lightcurve > $NEW/logs/tie_fit_product.log 2>&1
# the standing metric
$PY scripts/cross_year/crab_probe.py $NEWCRAB/predictions.parquet $NEWCRAB/seconds.parquet $NEWCRAB/probe 128 $M/tie.json > $NEW/logs/crab_probe.log 2>&1
$PY scripts/cross_year/crab_products.py $NEWCRAB/predictions.parquet $NEWCRAB/seconds.parquet $NEWCRAB/wide_band.parquet $NEW D:/NeuBacH/caldb/CALDB2.08/data/hxmt/he $NEWCRAB > $NEW/logs/crab_products.log 2>&1
tail -3 $NEW/logs/retrain.log
grep -A 4 "^usable, tied, occulted" $NEW/logs/crab_products.log
