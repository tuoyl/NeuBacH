#!/bin/bash
# The standard HE analysis of the HXMTSOFT deployed on the server (v2.07, CALDB of that deployment), one observation:
# the official spectrum, light curve and background of every exposure, as a user of the official software gets them.
#
#   bash official_job.sh <list> <line, from 0> [<out directory below ~/tuoyl, default official>] [<GTI directory>]
#   hep_sub -g hxmt -wt mid -m 6000 -n <lines> -o "<log>/%{ProcId}.out" -e "<log>/%{ProcId}.err" official_job.sh -argu <list> "%{ProcId}"
#
# A line of the list: an ObsID and the path of its level-1 directory (the one that holds the exposure directories
# <ObsID>-<date>-<nn>-<nn>). For every exposure with HE events:
#
#   hepical     PI of the events, spikes removed
#   hegtigen    the official good time: ELV>10 && COR>8 && SAA_FLAG==0 && TN_SAA>300 && T_SAA>300 && ANG_DIST<=0.04
#   hescreen    the events in the good time
#   hespecgen   spectra of the 18 detectors (256 PI channels each)
#   helcgen     light curve of the 17 detectors that see the sky (0-15, 17), 1 s, 26-100 keV, dead time corrected
#   hebkgmap    the background of the spectra and of the light curve
#
# With a GTI directory (fourth argument: <dir>/<exposure id>.fits, a GTI extension made by us, e.g. the usable time of
# NeuBacH) the chain from hescreen on is run a second time with that file in place of the official good time (outputs
# with the suffix _wide): the official algorithm on the time the official selection leaves out.
#
# Kept per exposure in <out>/<ObsID>/<exposure id>/: he_gti.fits, he_spec_g*.pha, he_lc_g*.lc, he_bkg_spec*.pha,
# he_bkg_lc*.lc, the logs and versions.txt. The calibrated and the screened events are written to a scratch directory
# of this job and removed with it (they are copies of archive data, several GB an exposure). Reads the archive, writes
# only below ~/tuoyl. An exposure whose files cannot be read is reported and skipped; nothing is worked around.
set -u
W=/hxmtfs/home/$(id -un)/tuoyl
LIST=$1; LINE=$2; OUT=$W/${3:-official}; WIDE=${4:-}
EXPR="ELV>10&&COR>8&&SAA_FLAG==0&&TN_SAA>300&&T_SAA>300&&ANG_DIST<=0.04"
LO=${OFFICIAL_LC_LO:-26}; HI=${OFFICIAL_LC_HI:-100}          # keV; turned into PI below
read -r OBS L1 < <(sed -n "$((LINE + 1))p" "$LIST")
[ -n "${OBS:-}" ] && [ -d "${L1:-/nonexistent}" ] || { echo "no such line or directory: '$OBS' '$L1'"; exit 2; }
source /hxmtfs/work/users/hxmtsoft/hxmtsoftv2.07/hxmtsoft_v2.07.sh
export PATH="/epfs/data/software/anaconda3/bin:$PATH"
hostname; date
latest() { ls $1 2>/dev/null | sort | tail -n 1; }
TMP=$(mktemp -d "$W/official_tmp.XXXXXX") || exit 1
trap 'rm -rf "$TMP"' EXIT
# PI = (E - 15) * 256 / 370 for HE (the channel that holds the energy)
PILO=$(( (LO - 15) * 256 / 370 )); PIHI=$(( (HI - 15) * 256 / 370 ))
status=0
for E in "$L1"/"$OBS"-*; do
    [ -d "$E/HE" ] || continue
    X=$(basename "$E"); D=$OUT/$OBS/$X
    [ -e "$D/DONE" ] && { echo "$X done"; continue; }
    evt=$(latest "$E/HE/*HE-Evt_FFFFFF_V*_L1P.FITS"); hv=$(latest "$E/HE/*HE-HV_FFFFFF_V*_L1P.FITS"); pm=$(latest "$E/HE/*HE-PM_FFFFFF_V*_L1P.FITS")
    dt=$(latest "$E/HE/*HE-DTime_FFFFFF_V*_L1P.FITS"); th=$(latest "$E/HE/*HE-TH_FFFFFF_V*_L1P.FITS"); ehk=$(latest "$E/AUX/*_EHK_FFFFFF_V*_L1P.FITS")
    miss=""
    for f in "$evt" "$hv" "$pm" "$dt" "$th" "$ehk"; do [ -n "$f" ] && [ -r "$f" ] || miss=1; done
    [ -z "$miss" ] || { echo "SKIP $X: a level-1 file is missing or not readable"; status=1; continue; }
    mkdir -p "$D" || exit 1
    { echo "evt $evt"; echo "ehk $ehk"; echo "HEADAS $HEADAS"; echo "CALDB $CALDB"; echo "expr $EXPR"; echo "lc PI $PILO-$PIHI ($LO-$HI keV)"; which hepical hebkgmap; } > "$D/versions.txt"
    (
        set -e
        cd "$D"
        hepical evtfile="$evt" outfile="$TMP/he_pi.fits" clobber=yes
        hegtigen hvfile="$hv" tempfile="$th" pmfile="$pm" outfile=he_gti.fits ehkfile="$ehk" defaultexpr=NONE expr="$EXPR" pmexpr="" clobber=yes history=yes
        for tag in "" _wide; do
            gti=he_gti.fits
            if [ -n "$tag" ]; then
                [ -n "$WIDE" ] && [ -r "$WIDE/$X.fits" ] || continue
                gti=$WIDE/$X.fits
            fi
            hescreen evtfile="$TMP/he_pi.fits" gtifile="$gti" outfile="$TMP/he_screen$tag.fits" userdetid="0-17" eventtype=1 anticoincidence=yes starttime=0 stoptime=0 minPI=0 maxPI=255 clobber=yes
            hespecgen evtfile="$TMP/he_screen$tag.fits" outfile="he_spec$tag" deadfile="$dt" userdetid="0;1;2;3;4;5;6;7;8;9;10;11;12;13;14;15;16;17" eventtype=1 starttime=0 stoptime=0 minPI=0 maxPI=255 clobber=yes
            helcgen evtfile="$TMP/he_screen$tag.fits" outfile="he_lc$tag" deadfile="$dt" userdetid="0-15,17" binsize=1 starttime=0 stoptime=0 minPI=$PILO maxPI=$PIHI deadcorr=yes clobber=yes
            ls he_spec${tag}_g*.pha > "spec$tag.txt"
            ls he_lc${tag}_g*.lc > "lc$tag.txt"
            hebkgmap spec "$TMP/he_screen$tag.fits" "$ehk" "$gti" "$dt" "spec$tag.txt" 0 255 "he_bkg_spec$tag"
            hebkgmap lc "$TMP/he_screen$tag.fits" "$ehk" "$gti" "$dt" "lc$tag.txt" $PILO $PIHI "he_bkg_lc$tag"
        done
    ) > "$D/chain.log" 2>&1 && touch "$D/DONE" || { echo "FAILED $X (see $D/chain.log)"; status=1; }
    rm -f "$TMP"/he_pi.fits "$TMP"/he_screen*.fits
    echo "$X $(ls "$D" | wc -l) files"; date
done
exit $status
