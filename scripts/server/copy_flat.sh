#!/bin/bash
# Copies one flat directory below ~/tuoyl (the daily dose tables, hk) to this machine, inside WSL, through the connection
# the user opened, and checks every file against <list>.sha256 made on the server (sha256sum *, run in that directory).
#   wsl -d Ubuntu -- bash copy_flat.sh hk <checksum file on the server> <destination directory>
# Unpacked into <destination>.part and renamed when every file agrees. Never logs in by itself.
set -u
SUB=$1; SUMS=$2; DEST=$3
case "$SUB" in hk) ;; *) echo "not a flat table directory: $SUB"; exit 2 ;; esac
H=SERVER_ACCOUNT@SERVER_HOST; SOCK=/tmp/neubach-ihep; R=/hxmtfs/home/SERVER_ACCOUNT/tuoyl/$SUB
SSH="ssh -n -S $SOCK -o BatchMode=yes -o ControlMaster=no -o PreferredAuthentications=none -o PubkeyAuthentication=no -o GSSAPIAuthentication=no $H"
ssh -S $SOCK -O check $H >/dev/null 2>&1 || { echo "NO CONNECTION"; exit 3; }
[ -e "$DEST" ] && { echo "$DEST is there already"; exit 1; }
TMP=$(mktemp -d); trap 'rm -rf "$TMP"' EXIT
$SSH "cat $SUMS" > "$TMP/sums" || { echo "no checksums"; exit 1; }
rm -rf "$DEST.part"; mkdir -p "$DEST.part" || exit 1
$SSH "tar cf - -C $R ." | tar xf - -C "$DEST.part" --no-same-owner --no-same-permissions
want=$(wc -l < "$TMP/sums"); have=$(find "$DEST.part" -type f | wc -l)
if [ "$want" -gt 0 ] && [ "$want" = "$have" ] && (cd "$DEST.part" && sha256sum --quiet -c "$TMP/sums" > /dev/null 2>&1); then
    mv "$DEST.part" "$DEST" && echo "END $have files agree"
else
    echo "BAD files $have of $want"; exit 1
fi
