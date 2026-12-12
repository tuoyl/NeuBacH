#!/bin/sh
# From the reduced data of observations to the default background product of the unified model, in one call.
#
#   sh scripts/deliver/background.sh <reduced dir> <ids.txt> <work dir> <out dir> [options of products.py]
#
# <reduced dir> holds one directory per ObsID as neubach.data.prepare leaves it; <ids.txt> lists the ObsIDs, one per
# line. Three steps, each as it was judged:
#   scripts/harness/alone.sh        every observation through scripts/m2/recipes/new_observations.sh ON ITS OWN (the
#                                   inputs and the per-second predictions; the frozen fit <MODEL_ROOT>/fits/all with its
#                                   four seeds, the trees of <TREE_ROOT> as the template of rows and columns)
#   scripts/harness/alone_join.py   the tables of the observations put together (<work dir>/joined)
#   scripts/deliver/products.py     the files of the product (out dir)
# Why one at a time: the CsI gain of an exposure is weighed against the trend through the exposures listed with it.
# A list of a few observations months apart gives a trend that is extrapolated wildly (one case: gains 7 % off, the
# background 2 to 8 % off); an observation alone has only the development blank sky for a trend and was checked: 21
# observations up to 200 days after the fit differ from their batch by 0.06 % rms in the default product
# (docs/decisions.md, 2026-12-10).
# SOURCE_TABLE=scripts/m2/crab_in_csi_v2.json in the environment adds the second pass for a bright hard source (the
# source's counts taken out of the CsI monitors; the table is the Crab's and holds for its spectrum only).
# The model and the tree root can be named in the environment (MODEL_ROOT, TREE_ROOT); the inputs that do not belong
# to the observations (SHARES, BLIND, STATES) are those of the recipe; PEAKS is the model root's csi_peaks.parquet. The dose states (STATES) must reach
# the time of the observations: scripts/physics_study/dose_states.py makes them from the continuous housekeeping.
# The out directory must not exist; a work directory that exists is continued. The recipe refuses to start with
# uncommitted changes in src or scripts.
set -e
RED=$1; IDS=$2; W=$3; OUT=$4
shift 4
MODEL_ROOT=${MODEL_ROOT:-E:/NeuBacH/m2_allr1_p08}
# The gain of an exposure is weighed against the peaks of the model root (v1.1: blank sky to 2025-08), not against the
# recipe's default (the tree root, to 2025-02); for the root of v1.0 the two files are the same.
PEAKS=${PEAKS:-$MODEL_ROOT/csi_peaks.parquet}; export PEAKS
TREE_ROOT=${TREE_ROOT:-D:/NeuBacH/y17_25r}
[ -e "$OUT" ] && { echo "$OUT exists"; exit 3; }
sh scripts/harness/alone.sh "$RED" "$IDS" "$W/each" "$MODEL_ROOT/fits/all/model.pt" "$TREE_ROOT"
[ -s "$W/each/failed.txt" ] && { echo "failed: $(tr '\n' ' ' < "$W/each/failed.txt")"; exit 4; }
if [ -n "$SOURCE_TABLE" ]; then                 # a bright hard source: scripts/deliver/source_pass.sh
  for i in $(cat "$IDS"); do sh scripts/deliver/source_pass.sh "$W/each/$i" "$MODEL_ROOT/fits/all/model.pt" "$SOURCE_TABLE"; done
fi
[ -d "$W/joined" ] || .venv/Scripts/python.exe -I scripts/harness/alone_join.py "$W/each" "$W/joined"
.venv/Scripts/python.exe -I scripts/deliver/products.py "$W/joined" "$RED" "$OUT" --root "$MODEL_ROOT" "$@"
