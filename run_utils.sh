#!/bin/bash
# Shared by the run scripts (source it): a run is started only where it is not finished and no other terminal is on
# it, so that overlapping commands can be started in several terminals.
#
#   if ! start_run "<name>" "<run dir>" <total steps> [<model prefix>]; then continue; fi
#   python3 src/train.py ...
#   end_run "<name>" "<run dir>"
#
# start_run skips (returns 1, with a message) a run that is finished, i.e. whose final model is saved with at least
# <total steps> (train_models/<model prefix><steps>.zip; the prefix is train_model_ for plain RL and
# train_model_step_ for the synthetic teacher's loop), and a run that another terminal is on. A run that was
# interrupted starts again from step 0, after its directory is moved to <group dir>/_old/<run id>_<date>_<time> (its
# csv files would otherwise be appended to). RERUN=1 does the same with finished runs.
RERUN=${RERUN:-0}

# The most steps of a saved final model of the run, 0 if it has none
saved_steps() {
  local prefix=${2:-train_model_} steps=0 file number
  for file in "$1"/train_models/"$prefix"*.zip; do
    number=${file##*/"$prefix"}; number=${number%.zip}
    if [[ "$number" =~ ^[0-9]+$ ]] && [ "$number" -gt "$steps" ]; then steps=$number; fi
  done
  echo $steps
}

# A run is claimed with the directory <run dir>.lock (mkdir is atomic), which holds the pid of the script that is on
# it. The lock of a script that is gone (killed, or the machine restarted) is taken over.
current_lock=""
claim_run() {
  local lock="$1.lock" owner
  mkdir -p "$(dirname "$1")"
  if ! mkdir "$lock" 2> /dev/null; then
    owner=$(cat "$lock/pid" 2> /dev/null)
    if [ -n "$owner" ] && kill -0 "$owner" 2> /dev/null; then return 1; fi
    # (mv is atomic too: of two scripts that find the same dead lock, one takes it over)
    mv "$lock" "$lock.dead.$$" 2> /dev/null && rm -rf "$lock.dead.$$"
    mkdir "$lock" 2> /dev/null || return 1
  fi
  echo $$ > "$lock/pid"
  current_lock="$lock"
}
release_run() { if [ -n "$current_lock" ]; then rm -rf "$current_lock"; current_lock=""; fi; }
# Ctrl+C stops the script, not only the run it is on, and frees that run
trap release_run EXIT
trap 'exit 130' INT TERM

start_run() {
  local name=$1 run_dir=$2 total_steps=$3 prefix=${4:-train_model_} steps old_dir
  steps=$(saved_steps "$run_dir" "$prefix")
  if [ "$RERUN" != "1" ] && [ "$steps" -ge "$total_steps" ]; then
    echo "$name already done, skipping"
    return 1
  fi
  if [ "$RERUN" != "1" ] && [ "$steps" -gt 0 ]; then
    echo "$name: $run_dir holds a finished run of $steps steps, fewer than the $total_steps asked: skipping." \
         "Give the longer runs their own GROUP_NAME, or set RERUN=1 to replace it."
    return 1
  fi
  if ! claim_run "$run_dir"; then
    echo "$name is running in another terminal, skipping (if it is not: rm -r $run_dir.lock)"
    return 1
  fi
  if [ -d "$run_dir" ]; then
    old_dir="$(dirname "$run_dir")/_old/$(basename "$run_dir")_$(date +%Y-%m-%d_%H%M%S)"
    mkdir -p "$(dirname "$old_dir")" && mv "$run_dir" "$old_dir"
    echo "$name: the earlier run in $run_dir was moved to $old_dir"
  fi
}

end_run() {
  if [ ! -d "$2" ]; then
    echo "WARNING: $1 did not log to $2: the skipping of finished runs looks in the wrong directory"
  fi
  release_run
}
