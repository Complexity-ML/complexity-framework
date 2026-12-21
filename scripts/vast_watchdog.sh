#!/bin/bash
# Stop this Vast.ai instance when a training run is dead or stuck, so a crashed
# GPU never leaves 8 idle GPUs billing all night.
#
#   scripts/vast_watchdog.sh /workspace/train.log [STALL_MINUTES]
#
# Stops the instance when either:
#   * the training launcher (torchrun) has exited: crash or end of run. It
#     waits EXIT_GRACE_MINUTES (default 15) first, so the checkpoint sync can
#     upload the last checkpoint;
#   * the run is frozen: the log has not changed AND no GPU has been busy for
#     STALL_MINUTES (default 30). A long evaluation keeps the GPUs busy, so
#     it does not count as frozen;
#   * the log contains the launcher's final "[error] training failed" line.
#   * the log contains "[publish] done": the run finished and was published,
#     nothing is left to do (the disk, with every checkpoint, is kept).
#
# Self-stop uses the documented Vast mechanism: inside every instance the
# environment provides CONTAINER_ID and CONTAINER_API_KEY, and
#   vastai stop instance "$CONTAINER_ID" --api-key "$CONTAINER_API_KEY"
# stops this instance (GPU billing stops; only disk storage keeps billing).
# DRY_RUN=1 only prints what it would do.
set -uo pipefail

LOG="${1:?usage: vast_watchdog.sh LOG [STALL_MINUTES]}"
STALL_MINUTES="${2:-${STALL_MINUTES:-30}}"
EXIT_GRACE_MINUTES="${EXIT_GRACE_MINUTES:-15}"
PROCESS_PATTERN="${PROCESS_PATTERN:-[t]orchrun}"
GPU_BUSY_PERCENT="${GPU_BUSY_PERCENT:-5}"
POLL_SECONDS="${POLL_SECONDS:-60}"

stop_instance() {
  local reason="$1"
  echo "[watchdog] $(date -u +%FT%TZ) stopping instance: $reason"
  if [[ "${DRY_RUN:-0}" == 1 ]]; then
    echo "[watchdog] DRY_RUN=1, not stopping"
    exit 0
  fi
  pkill -INT -f "torchrun.*nproc_[p]er_node" 2>/dev/null
  sleep 30
  if [[ -n "${CONTAINER_ID:-}" && -n "${CONTAINER_API_KEY:-}" ]] && command -v vastai >/dev/null; then
    vastai stop instance "$CONTAINER_ID" --api-key "$CONTAINER_API_KEY"
  else
    echo "[watchdog] cannot self-stop: need vastai CLI, CONTAINER_ID and CONTAINER_API_KEY" >&2
    exit 1
  fi
  exit 0
}

if [[ -n "${CONTAINER_ID:-}" ]] && ! command -v vastai >/dev/null; then
  echo "[watchdog] installing vastai CLI"
  "${PYTHON:-python}" -m pip install -q vastai || echo "[watchdog] vastai install failed" >&2
fi

gpu_busy() {
  command -v nvidia-smi >/dev/null || return 1
  nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits 2>/dev/null \
    | awk -v limit="$GPU_BUSY_PERCENT" '$1 + 0 > limit { busy = 1 } END { exit !busy }'
}

echo "[watchdog] watching $LOG (frozen after ${STALL_MINUTES} min, exit grace ${EXIT_GRACE_MINUTES} min)"
last_activity=$(date +%s)
seen_process=0
exited_at=0
while true; do
  sleep "$POLL_SECONDS"
  now=$(date +%s)
  if [[ -f "$LOG" ]]; then
    if grep -aq "^\[publish\] done" "$LOG"; then
      stop_instance "run finished and published"
    fi
    if grep -aq "^\[error\] training failed\|^\[error\] no best or final checkpoint" "$LOG"; then
      stop_instance "training failed"
    fi
    log_time=$(stat -c %Y "$LOG" 2>/dev/null || stat -f %m "$LOG")
    (( log_time > last_activity )) && last_activity=$log_time
  fi
  gpu_busy && last_activity=$now

  if pgrep -f "$PROCESS_PATTERN" >/dev/null; then
    seen_process=1
    exited_at=0
  elif (( seen_process )); then
    (( exited_at )) || { exited_at=$now; echo "[watchdog] $(date -u +%FT%TZ) training process exited"; }
    if (( now - exited_at > EXIT_GRACE_MINUTES * 60 )); then
      stop_instance "training process exited"
    fi
  fi

  if (( now - last_activity > STALL_MINUTES * 60 )); then
    stop_instance "frozen: no log change and idle GPUs for $(( (now - last_activity) / 60 )) min"
  fi
done
