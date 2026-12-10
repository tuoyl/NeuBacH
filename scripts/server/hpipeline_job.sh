#!/bin/bash
# The standard HE analysis of an observation by the pipeline script of the deployment itself: hpipeline of HXMTSOFT
# v2.07 on the server, with its CALDB (user, 2026-12-10: "HXMT data processing has hpipeline, follow that").
#
#   bash hpipeline_job.sh <list> <line, from 0> [<out directory below ~/tuoyl, default hpipeline>]
#   (in batches: JOB=code/hpipeline_job.sh bash official_batches.sh <list> <name>)
#
# A line of the list: an ObsID and the path of its level-1 directory (the one that holds the exposure directories
# <ObsID><nn>-<date>-<nn>-<nn>). For every exposure with HE data:
#
#   hpipeline -i <exposure directory> -o <out>/<ObsID>/<exposure id> --HE_ONLY -p -b <out>/.../hpipeline_commands.sh \
#             --HE_LC_EMIN 27 27 --HE_LC_EMAX 250 101
#   bash <out>/.../hpipeline_commands.sh
#
# -b      hpipeline's basic use: it writes the shell script of all commands, which is then run as it is
# -p      it puts its own settings for a run without a terminal at the head of that script (PFILES in the output
#         directory, no prompts). Running directly with -e -p does not work in v2.07: it sets PFILES in its own
#         environment with a literal "$HEADAS" that nothing expands, and hepical finds no parameter file
#         (PIL_FILE_NOT_EXIST, test of 2026-12-11).
# light curves: its default band, 27-250 keV, and 27-101 keV, which its energy-to-channel rule turns into PI 8-59, the
#         21 bins the reports of this project call 26-100 keV. Bin 1 s (default). Nothing else is set: the good time,
#         the screening, the detectors, the response and the background are what hpipeline does by default.
#
# Kept: everything the commands write except the calibrated and the screened events (<stem>_HE_pi.fits,
# <stem>_HE_screen.fits: copies of archive data, GBs) and the temporary parameter directory, removed here after the run. Reads the archive, writes only below ~/tuoyl.
# An exposure whose level-1 files cannot be read is reported and skipped; nothing is worked around.
set -u
W=/hxmtfs/home/$(id -un)/tuoyl
LIST=$1; LINE=$2; OUT=$W/${3:-hpipeline}
read -r OBS L1 < <(sed -n "$((LINE + 1))p" "$LIST")
[ -n "${OBS:-}" ] && [ -d "${L1:-/nonexistent}" ] || { echo "no such line or directory: '${OBS:-}' '${L1:-}'"; echo "job end 2"; exit 2; }
set +u
source /hxmtfs/work/users/hxmtsoft/hxmtsoftv2.07/hxmtsoft_v2.07.sh
export PATH="/epfs/data/software/anaconda3/bin:$PATH"
set -u
hostname; date; which hpipeline
status=0
for E in "$L1"/"$OBS"[0-9][0-9]-*; do
    [ -d "$E/HE" ] || continue
    X=$(basename "$E"); D=$OUT/$OBS/$X
    [ -e "$D/DONE" ] && { echo "$X done"; continue; }
    miss=""
    for f in "$E"/HE/*HE-Evt_FFFFFF_V*_L1P.FITS "$E"/HE/*HE-HV_FFFFFF_V*_L1P.FITS "$E"/HE/*HE-PM_FFFFFF_V*_L1P.FITS "$E"/HE/*HE-DTime_FFFFFF_V*_L1P.FITS \
             "$E"/HE/*HE-TH_FFFFFF_V*_L1P.FITS "$E"/AUX/*_EHK_FFFFFF_V*_L1P.FITS; do [ -r "$f" ] || miss=1; done
    [ -z "$miss" ] || { echo "SKIP $X: a level-1 file is missing or not readable"; status=1; continue; }
    mkdir -p "$D" || exit 1
    { echo "input $E"; echo "HEADAS $HEADAS"; echo "CALDB $CALDB"; which hpipeline hepical hebkgmap; } > "$D/versions.txt"
    echo "hpipeline -i $E -o $D --HE_ONLY -p -b $D/hpipeline_commands.sh --HE_LC_EMIN 27 27 --HE_LC_EMAX 250 101" >> "$D/versions.txt"
    rm -f "$D/hpipeline_commands.sh"
    hpipeline -i "$E" -o "$D" --HE_ONLY -p -b "$D/hpipeline_commands.sh" --HE_LC_EMIN 27 27 --HE_LC_EMAX 250 101 > "$D/hpipeline.log" 2>&1
    rc=$?
    if [ $rc -eq 0 ] && [ -s "$D/hpipeline_commands.sh" ]; then bash "$D/hpipeline_commands.sh" > "$D/commands.log" 2>&1; rc=$?; else rc=9; fi
    rm -f "$D"/*_HE_screen.fits "$D"/*_HE_pi.fits
    rm -rf "$D"/*.pfiles.tmp
    if [ $rc -eq 0 ] && ls "$D"/*_HE_specbkg*.pha "$D"/*_HE_lcbkg_*_all.lc "$D"/*_HE_spec_g0.pha > /dev/null 2>&1; then touch "$D/DONE"; else echo "FAILED $X (exit $rc, see $D/hpipeline.log)"; status=1; fi
    echo "$X $(ls "$D" | wc -l) files"; date
done
echo "job end $status"
exit $status
