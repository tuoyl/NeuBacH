#!/bin/sh
# The calibrations of a retrained root as the baseline of experiment 0007 has them (docs/experiments/0006-product-sample.md,
# 0007-calibration-by-era.md): without the observations the blind detector flags, the occultation offset on the seconds
# the default product keeps, and one set per era.
#   sh scripts/cross_year/calibrate.sh <data root: table.parquet, cross_live, wide_band.parquet> <model root> <Crab directory> [split, mission seconds]
# The model root holds models_live with the trees, features.json, reference.json (product_reference.py) and
# exposure_loss.json (crab_probe.py); the data root and the model root may be the same directory. The Crab directory
# holds predictions.parquet, seconds.parquet and wide_band.parquet (apply_source.py). Logs go to <model root>/logs.
# The eras are split inside the gap of the blank-sky coverage of 2020 (2020-08-01) unless another time is given.
set -e
DATA=$1; NEW=$2; CRAB=$3; SPLIT=${4:-270864000}
PY=".venv/Scripts/python.exe -I"
M=$NEW/models_live
L=$NEW/logs
mkdir -p $L
# one set over all observations: the list of flagged observations, the aperture monitor, and the set a model root
# without eras.json would use
# FROM_APERTURE=1: the three steps before the aperture monitor are already done (a run that stopped there)
if [ -z "$FROM_APERTURE" ]; then
$PY scripts/cross_year/calibration_sample.py $DATA $M > $L/calibration_sample.log 2>&1
$PY scripts/cross_year/tie_fit.py $DATA $M > $L/tie_fit.log 2>&1
$PY scripts/cross_year/occult_fit.py $DATA $M $NEW/occult_fit.npz --product-seconds > $L/occult_fit.log 2>&1
fi
$PY scripts/cross_year/aperture_fit.py $DATA $DATA/wide_band.parquet $CRAB/predictions.parquet $CRAB/seconds.parquet $CRAB/wide_band.parquet $M > $L/aperture_fit.log 2>&1
$PY scripts/cross_year/tie_fit.py $DATA $M --product-lightcurve > $L/tie_fit_product.log 2>&1
# one set per era; the reference of the blind detector, the loss of exposure, the aperture monitor and the list stay common
for era in before after; do
  if [ $era = before ]; then W="--until $SPLIT"; else W="--from $SPLIT"; fi
  E=$NEW/eras/$era/models_live
  mkdir -p $E
  for f in reference.json exposure_loss.json aperture.json calibration_sample.json; do cp -p $M/$f $E/$f; done
  $PY scripts/cross_year/calibration_sample.py $DATA $E $W > $L/calibration_sample_$era.log 2>&1
  $PY scripts/cross_year/tie_fit.py $DATA $E $W > $L/tie_fit_$era.log 2>&1
  $PY scripts/cross_year/occult_fit.py $DATA $E $NEW/eras/$era/occult_fit.npz --product-seconds $W > $L/occult_fit_$era.log 2>&1
  $PY scripts/cross_year/tie_fit.py $DATA $E --product-lightcurve $W > $L/tie_fit_product_$era.log 2>&1
done
# written last: from here on the products take the calibrations of the era an observation starts in
cat > $M/eras.json <<EOF
{
 "eras": [
  {"name": "before", "from": null, "until": $SPLIT.0},
  {"name": "after", "from": $SPLIT.0, "until": null}
 ],
 "split": "mission second $SPLIT (default: 2020-08-01, inside the only gap of the blank-sky coverage); an observation takes the era its first second falls in"
}
EOF
echo "calibrations written: $M and $NEW/eras"
