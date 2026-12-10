#!/bin/bash
# The standard HE analysis of the HXMTSOFT deployed on the server (v2.07, CALDB of that deployment), one observation:
# the official spectrum, light curve and background of every exposure, as a user of the official software gets them.
# The calls and their parameters are those of the HE branch of the deployment's own pipeline script (pyHXMT/hpipeline
# of v2.07, read on 2026-12-10); what differs is said below.
#
#   bash official_job.sh <list> <line, from 0> [<out directory below ~/tuoyl, default official>] [<GTI directory>]
#   hep_sub -g hxmt -wt mid -m 6000 -n <lines> -o "<log>/%{ProcId}.out" -e "<log>/%{ProcId}.err" official_job.sh -argu <list> "%{ProcId}"
#
# A line of the list: an ObsID and the path of its level-1 directory (the one that holds the exposure directories
# <ObsID><nn>-<date>-<nn>-<nn>). For every exposure with HE events:
#
#   hepical     PI of the events, spikes removed
#   hegtigen    the official good time: ELV>10 && COR>8 && SAA_FLAG==0 && TN_SAA>300 && T_SAA>300 && ANG_DIST<=0.04
#   hescreen    the events in the good time
#   hespecgen   the spectrum of the 17 detectors that see the sky (0-15, 17) in one file, 256 PI channels
#   helcgen     their light curve, 1 s, PI 8-59 (26.6-101.7 keV, the bins the reports call 26-100 keV); as the pipeline
#               without dead-time correction (he_lc), and once more with it (he_lcdc, no background made for it)
#   hebkgmap    the background of the spectrum and of the light curve
#
# Differences from hpipeline: the light-curve band is given in PI, not in keV; the response is not made; the
# calibrated and screened events are not kept.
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
PILO=${OFFICIAL_LC_PILO:-8}; PIHI=${OFFICIAL_LC_PIHI:-59}    # PI channels of the light curve, both included
read -r OBS L1 < <(sed -n "$((LINE + 1))p" "$LIST")
[ -n "${OBS:-}" ] && [ -d "${L1:-/nonexistent}" ] || { echo "no such line or directory: '$OBS' '$L1'"; exit 2; }
source /hxmtfs/work/users/hxmtsoft/hxmtsoftv2.07/hxmtsoft_v2.07.sh
export PATH="/epfs/data/software/anaconda3/bin:$PATH"
hostname; date
latest() { ls $1 2>/dev/null | sort | tail -n 1; }
TMP=$(mktemp -d "$W/official_tmp.XXXXXX") || exit 1
trap 'rm -rf "$TMP"' EXIT
# no terminal in a batch job: the FTOOLS must not prompt; their parameter files go to the scratch directory of this job,
# not to ~/pfiles of the shared account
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
    { echo "evt $evt"; echo "ehk $ehk"; echo "HEADAS $HEADAS"; echo "CALDB $CALDB"; echo "expr $EXPR"; echo "lc PI $PILO-$PIHI"; which hepical hebkgmap; } > "$D/versions.txt"
    (
        set -e
        cd "$D"
        hepical evtfile="$evt" outfile="$TMP/he_pi.fits" minpulsewidth=54 maxpulsewidth=70 clobber=yes
        hegtigen hvfile="$hv" tempfile="$th" pmfile="$pm" outfile=he_gti.fits ehkfile="$ehk" defaultexpr=NONE expr="$EXPR" pmexpr="" clobber=yes history=yes
        for tag in "" _wide; do
            gti=he_gti.fits
            if [ -n "$tag" ]; then
                [ -n "$WIDE" ] && [ -r "$WIDE/$X.fits" ] || continue
                gti=$WIDE/$X.fits
            fi
            hescreen evtfile="$TMP/he_pi.fits" gtifile="$gti" outfile="$TMP/he_screen$tag.fits" userdetid="0-17" eventtype=1 anticoincidence=yes starttime=0 stoptime=0 minPI=0 maxPI=255 clobber=yes history=yes
            hespecgen evtfile="$TMP/he_screen$tag.fits" outfile="he_spec$tag" deadfile="$dt" userdetid="0-15,17" eventtype=1 starttime=0 stoptime=0 minPI=0 maxPI=255 clobber=yes history=yes
            helcgen evtfile="$TMP/he_screen$tag.fits" outfile="he_lc$tag" deadfile="$dt" userdetid="0-15,17" binsize=1 starttime=0 stoptime=0 minPI=$PILO maxPI=$PIHI deadcorr=no clobber=yes history=yes
            helcgen evtfile="$TMP/he_screen$tag.fits" outfile="he_lcdc$tag" deadfile="$dt" userdetid="0-15,17" binsize=1 starttime=0 stoptime=0 minPI=$PILO maxPI=$PIHI deadcorr=yes clobber=yes history=yes
            ls he_spec${tag}_g*.pha | sort -V > "spec$tag.txt"
            ls he_lc${tag}_g*.lc | sort -V > "lc$tag.txt"
            hebkgmap spec "$TMP/he_screen$tag.fits" "$ehk" "$gti" "$dt" "spec$tag.txt" 0 255 "he_bkg_spec$tag"
            hebkgmap lc "$TMP/he_screen$tag.fits" "$ehk" "$gti" "$dt" "lc$tag.txt" $PILO $PIHI "he_bkg_lc$tag"
        done
    ) > "$D/chain.log" 2>&1
    rc=$?    # not in an && list: there set -e of the subshell would be switched off
    if [ $rc -eq 0 ] && ls "$D"/he_bkg_spec* "$D"/he_bkg_lc* > /dev/null 2>&1; then touch "$D/DONE"; else echo "FAILED $X (see $D/chain.log)"; status=1; fi
    rm -f "$TMP"/he_pi.fits "$TMP"/he_screen*.fits
    rm -f "$D"/spec.txt "$D"/lc.txt "$D"/spec_wide.txt "$D"/lc_wide.txt      # the file-count quota of the account is tight
    echo "$X $(ls "$D" | wc -l) files"; date
done
echo "job end $status"
exit $status
