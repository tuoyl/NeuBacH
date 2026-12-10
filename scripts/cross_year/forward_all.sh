#!/bin/sh
# The forward test of one way of training, start to finish (docs/harness.md section 9).
#
#   sh scripts/cross_year/forward_all.sh <training root> <new root> <full root> <cut> <Crab dir> <new Crab dir> [retrain options]
#
# <training root>/table.parquet holds the blank sky before the cut (forward.py cut), <full root>/table.parquet all of it.
# Trains on the former into <new root> (retrain.py, with the options given, e.g. --monitor), predicts the Crab of
# D:/NeuBacH/crab and D:/NeuBacH/crab_new with the new trees, calibrates like the baseline (calibrate.sh) and
# predicts the blank sky from the cut on into <new root>/forward/test_predictions.parquet.
# Nothing existing is overwritten: the three output directories must be new or left by an interrupted run of this script.
# What uses data after the cut although the trees do not: the exposure loss (fitted on all Crab observations) and
# the CsI gain table of the full root.
set -e
SRC=$1; NEW=$2; FULL=$3; CUT=$4; CRABF=$5; CRABNF=$6
shift 6
PY=".venv/Scripts/python.exe -I"
M=$NEW/models_live; L=$NEW/logs
mkdir -p $NEW $L $CRABF $CRABNF
for f in wide_band.parquet csi_gain.parquet csi_peaks.parquet; do [ -f $NEW/$f ] || cp -p $FULL/$f $NEW/$f; done
$PY scripts/cross_year/retrain.py $SRC $NEW 3 "$@" > $L/retrain.log 2>&1
echo "trees done"; date
[ -f $NEW/table.parquet ] || cp -p $SRC/table.parquet $NEW/table.parquet
$PY scripts/cross_year/apply_source.py $CRABF D:/NeuBacH/reduced_crab $NEW D:/NeuBacH/crab/table.parquet > $L/apply_crab.log 2>&1
for f in seconds.parquet wide_band.parquet; do [ -f $CRABF/$f ] || cp -p D:/NeuBacH/crab/$f $CRABF/$f; done
mkdir -p $CRABF/probe
$PY scripts/cross_year/crab_probe.py $CRABF/predictions.parquet $CRABF/seconds.parquet $CRABF/probe 128 > $L/crab_probe_first.log 2>&1
cp $CRABF/probe/exposure_loss.json $M/exposure_loss.json
$PY scripts/cross_year/product_reference.py $NEW D:/NeuBacH/reduced3 > $L/product_reference.log 2>&1
echo "reference done"; date
sh scripts/cross_year/calibrate.sh $NEW $NEW $CRABF
echo "calibrations done"; date
$PY scripts/cross_year/apply_source.py $CRABNF D:/NeuBacH/reduced_crab_server $NEW D:/NeuBacH/crab_new/table.parquet > $L/apply_crab_new.log 2>&1
$PY scripts/cross_year/forward.py predict $FULL $NEW $CUT $NEW/forward/test_predictions.parquet > $L/forward_predict.log 2>&1
echo "forward predictions done"; date
