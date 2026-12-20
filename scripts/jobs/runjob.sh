#!/usr/bin/env bash
# Start any long command in the background, safe from a closed browser/terminal, and get a clear end message.
#   bash scripts/jobs/runjob.sh NAME command [args ...]          start and return to the prompt
#   bash scripts/jobs/runjob.sh -f NAME command [args ...]       start and follow the log; returns to the prompt by itself
#                                                   when the job ends, printing DONE or FAILED (Ctrl+C only stops
#                                                   following, never the job)
# Each job writes jobs/NAME.log (all output) and jobs/NAME.status (RUNNING / DONE / FAILED, times, host, pid).
# See all jobs at any time with:  bash scripts/jobs/jobs.sh
set -u
FOLLOW=0
[ "${1:-}" = "-f" ] && { FOLLOW=1; shift; }
[ $# -ge 2 ] || { echo "usage: bash runjob.sh [-f] NAME command [args ...]"; exit 1; }
NAME=$1; shift
mkdir -p jobs
LOG="jobs/$NAME.log"; ST="jobs/$NAME.status"
if [ -f "$ST" ] && grep -q "^RUNNING" "$ST"; then
  pid=$(awk '{print $2}' "$ST" | cut -d= -f2); host=$(awk '{print $3}' "$ST" | cut -d= -f2)
  if [ "$host" = "$(hostname)" ] && kill -0 "$pid" 2>/dev/null; then
    echo "job '$NAME' is already running (pid $pid). Pick another name or wait."; exit 1
  fi
fi
CMD=$(printf '%q ' "$@")
nohup bash -c '
  NAME=$1; LOG=$2; ST=$3; CMD=$4; t0=$(date +%s)
  echo "RUNNING pid=$$ host=$(hostname) start=$(date "+%F_%T") cmd=$CMD" > "$ST"
  echo "=== $NAME started $(date "+%F %T") on $(hostname): $CMD" > "$LOG"
  bash -c "$CMD" >> "$LOG" 2>&1; rc=$?
  dt=$(( $(date +%s) - t0 )); dur="$((dt/3600))h$(( (dt%3600)/60 ))m$((dt%60))s"
  if [ $rc -eq 0 ]; then
    echo "=== $NAME DONE (finished OK) $(date "+%F %T"), took $dur" >> "$LOG"
    echo "DONE pid=$$ host=$(hostname) end=$(date "+%F_%T") took=$dur cmd=$CMD" > "$ST"
  else
    echo "=== $NAME FAILED (exit code $rc) $(date "+%F %T"), after $dur -- see the lines above" >> "$LOG"
    echo "FAILED pid=$$ host=$(hostname) end=$(date "+%F_%T") exit=$rc took=$dur cmd=$CMD" > "$ST"
  fi
' runjob "$NAME" "$LOG" "$ST" "$CMD" > /dev/null 2>&1 &
JPID=$!
sleep 0.5
echo "started job '$NAME' (pid $JPID). Log: $LOG   Status of all jobs: bash jobs.sh"
if [ $FOLLOW -eq 1 ]; then
  tail -n +1 --pid=$JPID -f "$LOG"
  echo; cut -d' ' -f1 "$ST" | sed "s/^/job '$NAME': /"
fi
