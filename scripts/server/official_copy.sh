#!/bin/sh
# Copies the kept outputs of the official chain (official_job.sh) of every finished exposure back from the server:
#   sh scripts/server/official_copy.sh [<server directory below ~/tuoyl, default official>] [<local directory, default D:/NeuBacH/official/server>]
# Only exposures with a DONE marker; everything is sent again each time (the outputs are small: about 0.5 MB an
# exposure). Uses the shared connection the user opened (scripts/server/connect.ps1). The remote part is
# official_tar.sh, sent on standard input (a remote command line with $ in it would be expanded on this side).
export MSYS_NO_PATHCONV=1
HERE=$(cd "$(dirname "$0")" && pwd -W)      # Git Bash: the Windows form of the path, for wslpath
. "$HERE/local.env"
SRC=${1:-official}; DST=${2:-D:/NeuBacH/official/server}
mkdir -p "$DST"
W=$(wsl -d Ubuntu wslpath -a "$DST"); T=$(wsl -d Ubuntu wslpath -a "$HERE/official_tar.sh")
wsl -d Ubuntu bash -c "ssh -S /tmp/neubach-ihep -o BatchMode=yes $NEUBACH_SERVER_ACCOUNT@$NEUBACH_SERVER_HOST 'bash -s $SRC' < '$T' 2>/dev/null | tar xf - -C '$W'"
echo "exposures here: $(ls -d "$DST"/*/*/ | wc -l), with DONE: $(ls "$DST"/*/*/DONE | wc -l)"
