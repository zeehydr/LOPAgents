#!/usr/bin/env bash
# Status of every job started with runjob.sh:  bash scripts/jobs/jobs.sh        (add a name to see the end of its log)
[ -d jobs ] || { echo "no jobs yet"; exit 0; }
if [ $# -ge 1 ]; then tail -n 15 "jobs/$1.log"; exit 0; fi
printf "%-24s %-9s %-22s %-10s %s\n" JOB STATE "WHEN" TOOK HOST
for st in $(ls -t jobs/*.status 2>/dev/null); do
  name=$(basename "$st" .status); line=$(cat "$st"); state=${line%% *}
  get() { echo "$line" | tr ' ' '\n' | grep "^$1=" | head -1 | cut -d= -f2-; }
  host=$(get host); pid=$(get pid)
  if [ "$state" = RUNNING ]; then
    when=$(get start)
    if [ "$host" = "$(hostname)" ] && ! kill -0 "$pid" 2>/dev/null; then state="DIED"; fi   # killed / reboot
    took="-"
  else
    when=$(get end); took=$(get took)
    [ "$state" = FAILED ] && state="FAILED($(get exit))"
  fi
  printf "%-24s %-9s %-22s %-10s %s\n" "$name" "$state" "$when" "$took" "$host"
done
echo "(DIED = no end recorded and the process is gone: killed or machine restarted.  Details: bash jobs.sh NAME)"
