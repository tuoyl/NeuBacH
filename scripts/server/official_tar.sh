# Runs on the server (sent on standard input by official_copy.sh): a tar stream of the finished exposures of ~/tuoyl/<$1>.
cd ~/tuoyl/"${1:-official}" || exit 1
for d in */*/; do [ -e "${d}DONE" ] && echo "$d"; done | tar cf - -T -
