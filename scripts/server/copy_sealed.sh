#!/bin/bash
# Copies the SEALED reduced observations from the HXMT server (~/tuoyl/sealed) to this machine. Only for a sealed run of the
# scorecard that the user has agreed to (docs/harness.md section 5); copy_back.sh refuses this directory on purpose.
#   wsl -d Ubuntu -- bash copy_sealed.sh <list on the server> <destination directory, D:/NeuBacH/sealed>
# Needs the list without .txt plus .sha256 (sha256sum of all files, paths relative to that directory) on the server. One observation at a
# time: unpacked into <destination>/.part, checked against the checksums, then renamed; a rerun skips what is there.
# Never logs in by itself: without the shared connection it stops.
set -u
LIST=$1; DEST=$2; SUB=sealed
[ "$SUB" = sealed ] || { echo "this script copies the sealed set only"; exit 2; }
E="$(dirname "$0")/local.env"; [ -f "$E" ] && . "$E"
: "${NEUBACH_SERVER_ACCOUNT:?set NEUBACH_SERVER_ACCOUNT and NEUBACH_SERVER_HOST, or write them into scripts/server/local.env (not in the repository)}" "${NEUBACH_SERVER_HOST:?}"
H=$NEUBACH_SERVER_ACCOUNT@$NEUBACH_SERVER_HOST; SOCK=/tmp/neubach-ihep; R=/hxmtfs/home/$NEUBACH_SERVER_ACCOUNT/tuoyl/$SUB
SSH="ssh -n -S $SOCK -o BatchMode=yes -o ControlMaster=no -o PreferredAuthentications=none -o PubkeyAuthentication=no -o GSSAPIAuthentication=no $H"
up() { ssh -S $SOCK -O check $H >/dev/null 2>&1; }
up || { echo "NO CONNECTION"; exit 3; }
mkdir -p "$DEST/.part" || exit 1
TMP=$(mktemp -d); trap 'rm -rf "$TMP"' EXIT
$SSH "cat $LIST" > "$TMP/list" && $SSH "cat ${LIST%.txt}.sha256" > "$TMP/sums" || { echo "no list or checksums"; exit 1; }
n=0; new=0; bad=0; total=$(wc -l < "$TMP/list")
while read -r o; do
    n=$((n + 1))
    case "$o" in P[0-9]*) ;; *) echo "odd name $o"; exit 1 ;; esac
    [ -e "$DEST/$o/DONE" ] && continue
    up || { echo "CONNECTION LOST at $n/$total"; exit 3; }
    rm -rf "$DEST/.part/$o"                       # only a copy of ours that did not finish
    $SSH "tar cf - -C $R $o" | tar xf - -C "$DEST/.part" --no-same-owner --no-same-permissions
    grep "  $o/" "$TMP/sums" > "$TMP/one"
    want=$(wc -l < "$TMP/one"); have=$(find "$DEST/.part/$o" -type f 2>/dev/null | wc -l)
    if [ "$want" -gt 0 ] && [ "$want" = "$have" ] && (cd "$DEST/.part" && sha256sum --quiet -c "$TMP/one" > /dev/null 2>&1); then
        mv "$DEST/.part/$o" "$DEST/$o" && new=$((new + 1))
    else
        echo "BAD $o (files $have of $want)"; bad=$((bad + 1))
    fi
    [ $((n % 20)) = 0 ] && echo "$(date +%T) $n/$total"
done < "$TMP/list"
echo "END copied $new bad $bad present $(ls -d "$DEST"/P*/DONE 2>/dev/null | wc -l) of $total"
[ "$bad" = 0 ]
