#!/bin/sh
# From the reduced data of observations to the default background product of the unified model, in one call.
#
#   sh scripts/deliver/background.sh <reduced dir> <ids.txt> <work dir> <out dir> [options of products.py]
#
# <reduced dir> holds one directory per ObsID as neubach.data.prepare leaves it; <ids.txt> lists the ObsIDs, one per
# line. Two steps, each as it was judged:
#   scripts/m2/recipes/new_observations.sh   the inputs and the per-second predictions (work dir; the frozen fit
#                                             E:/NeuBacH/m2_allm1/fits/all with its four seeds, the trees of
#                                             D:/NeuBacH/y17_25r as the template of rows and columns)
#   scripts/deliver/products.py              the files of the product (out dir)
# The model and the tree root can be named in the environment (MODEL_ROOT, TREE_ROOT); the inputs that do not belong
# to the observations (PEAKS, SHARES, BLIND, STATES) are those of the recipe. The dose states (STATES) must reach
# the time of the observations: scripts/physics_study/dose_states.py makes them from the continuous housekeeping.
# Neither directory may exist; the recipe refuses to start with uncommitted changes in src or scripts.
set -e
RED=$1; IDS=$2; W=$3; OUT=$4
shift 4
MODEL_ROOT=${MODEL_ROOT:-E:/NeuBacH/m2_allm1}
TREE_ROOT=${TREE_ROOT:-D:/NeuBacH/y17_25r}
[ -e "$OUT" ] && { echo "$OUT exists"; exit 3; }
sh scripts/m2/recipes/new_observations.sh "$RED" "$IDS" "trees:$TREE_ROOT" "$W" "$MODEL_ROOT/fits/all/model.pt"
.venv/Scripts/python.exe -I scripts/deliver/products.py "$W" "$RED" "$OUT" --root "$MODEL_ROOT" "$@"
