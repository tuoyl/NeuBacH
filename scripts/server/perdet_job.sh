#!/bin/bash
# The spectrum of every one of the 18 HE detectors of an observation in the official good time, with the official tools
# of the deployment (hxmtsoft v2.07): to see whether the level of an observation is carried by all 17 science detectors
# together or by a few (docs/decisions.md, 2026-12-10, the level offset of an observation).
#
#   bash perdet_job.sh <list> <line, from 0> [<out directory below ~/tuoyl, default perdet>]
#   hep_sub -g hxmt -wt mid -m 16000 -n <lines> -o "<log>/%{ProcId}.out" -e "<log>/%{ProcId}.err" perdet_job.sh -argu <list> "%{ProcId}"
#
# The chain is the one of official_job.sh up to hescreen (hepical, hegtigen with the official expression, hescreen);
# then hespecgen once per detector (userdetid=<n>, n = 0..17; 16 is the blind one). The 18 spectra are put into ONE
# file per exposure, <out>/<ObsID>/<exposure id>/he_perdet.npz (counts[18, 256], exposure[18], the GTI), because the
# file-count quota of the account is tight; a single spectrum is read and removed before the next is made, and the events
# stay in the scratch directory of the job and go with it. Reads the archive, writes only below ~/tuoyl.
set -u
W=/hxmtfs/home/$(id -un)/tuoyl
LIST=$1; LINE=$2; OUT=$W/${3:-perdet}
EXPR="ELV>10&&COR>8&&SAA_FLAG==0&&TN_SAA>300&&T_SAA>300&&ANG_DIST<=0.04"
read -r OBS L1 < <(sed -n "$((LINE + 1))p" "$LIST")
[ -n "${OBS:-}" ] && [ -d "${L1:-/nonexistent}" ] || { echo "no such line or directory: '$OBS' '$L1'"; exit 2; }
source /hxmtfs/work/users/hxmtsoft/hxmtsoftv2.07/hxmtsoft_v2.07.sh
export PATH="/epfs/data/software/anaconda3/bin:$PATH"
hostname; date
latest() { ls $1 2>/dev/null | sort | tail -n 1; }
TMP=$(mktemp -d "$W/perdet_tmp.XXXXXX") || exit 1
trap 'rm -rf "$TMP"' EXIT
mkdir -p "$TMP/pfiles"
export HEADASNOQUERY=1 HEADASPROMPT=/dev/null PFILES="$TMP/pfiles;$HEADAS/syspfiles"
status=0
for E in "$L1"/"$OBS"[0-9][0-9]-*; do
    [ -d "$E/HE" ] || continue
    X=$(basename "$E"); D=$OUT/$OBS/$X
    [ -e "$D/DONE" ] && { echo "$X done"; continue; }
    evt=$(latest "$E/HE/*HE-Evt_FFFFFF_V*_L1P.FITS"); hv=$(latest "$E/HE/*HE-HV_FFFFFF_V*_L1P.FITS"); pm=$(latest "$E/HE/*HE-PM_FFFFFF_V*_L1P.FITS")
    dt=$(latest "$E/HE/*HE-DTime_FFFFFF_V*_L1P.FITS"); th=$(latest "$E/HE/*HE-TH_FFFFFF_V*_L1P.FITS"); ehk=$(latest "$E/AUX/*_EHK_FFFFFF_V*_L1P.FITS")
    miss=""
    for f in "$evt" "$hv" "$pm" "$dt" "$th" "$ehk"; do [ -n "$f" ] && [ -r "$f" ] || miss=1; done
    [ -z "$miss" ] || { echo "SKIP $X: a level-1 file is missing or not readable"; status=1; continue; }
    mkdir -p "$D" || exit 1
    S=$TMP/$X; mkdir -p "$S"
    (
        set -e
        cd "$S"
        hepical evtfile="$evt" outfile="$TMP/he_pi.fits" minpulsewidth=54 maxpulsewidth=70 clobber=yes
        hegtigen hvfile="$hv" tempfile="$th" pmfile="$pm" outfile=he_gti.fits ehkfile="$ehk" defaultexpr=NONE expr="$EXPR" pmexpr="" clobber=yes history=yes
        hescreen evtfile="$TMP/he_pi.fits" gtifile=he_gti.fits outfile="$TMP/he_screen.fits" userdetid="0-17" eventtype=1 anticoincidence=yes starttime=0 stoptime=0 minPI=0 maxPI=255 clobber=yes history=yes
        # one spectrum at a time: read into acc.npy and removed at once (the file-count quota of the shared account is
        # tight, and 18 spectra of every job that runs would count against it)
        for d in $(seq 0 17); do
            hespecgen evtfile="$TMP/he_screen.fits" outfile="det$d" deadfile="$dt" userdetid="$d" eventtype=1 starttime=0 stoptime=0 minPI=0 maxPI=255 clobber=yes history=yes
            python - "$d" <<'PY'
import sys, glob, os
import numpy as np
from astropy.io import fits
d = int(sys.argv[1])
acc = np.load("acc.npy") if os.path.exists("acc.npy") else np.zeros((18, 257))
f = sorted(glob.glob(f"det{d}_g*.pha"))
assert len(f) == 1, (d, f)
with fits.open(f[0]) as h:
    acc[d, :256] = np.asarray(h[1].data["COUNTS"], float)
    acc[d, 256] = float(h[1].header["EXPOSURE"])
np.save("acc.npy", acc)
os.remove(f[0])
PY
        done
        python - "$D/he_perdet.npz" <<'PY'
import sys
import numpy as np
from astropy.io import fits
acc = np.load("acc.npy")
counts, expo = acc[:, :256], acc[:, 256]
assert (expo > 0).all(), expo
with fits.open("he_gti.fits") as h:
    g = h[1].data
    gti = np.c_[np.asarray(g["START"], float), np.asarray(g["STOP"], float)]
np.savez_compressed(sys.argv[1], counts=counts, exposure=expo, gti=gti)
print("per-detector counts", counts.sum(1).astype(int).tolist(), "exposure", expo.round(1).tolist())
PY
    ) > "$D/chain.log" 2>&1
    rc=$?
    # on success the log of the chain (progress bars of the tools) is not kept: its last line goes to the log of the job
    if [ $rc -eq 0 ] && [ -s "$D/he_perdet.npz" ]; then tail -n 1 "$D/chain.log" | cut -c1-600; rm -f "$D/chain.log"; touch "$D/DONE"; else echo "FAILED $X (see $D/chain.log)"; status=1; fi
    rm -rf "$TMP"/he_pi.fits "$TMP"/he_screen.fits "$S"
    echo "$X $(ls "$D" | wc -l) files"; date
done
echo "job end $status"
exit $status
