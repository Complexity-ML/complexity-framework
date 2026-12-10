#!/bin/bash
# Stop this Vast.ai instance when a training run is dead or stuck, so a crashed
# GPU never leaves 8 idle GPUs billing all night.
#
#   scripts/vast_watchdog.sh /workspace/train.log [STALL_MINUTES]
#
# Stops the instance when either:
#   * the log has not changed for STALL_MINUTES (default 20): a hung rank,
#     or a crash after which the launcher is sitting idle;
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
STALL_MINUTES="${2:-${STALL_MINUTES:-20}}"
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

echo "[watchdog] watching $LOG (stall ${STALL_MINUTES} min)"
while true; do
  sleep "$POLL_SECONDS"
  if [[ ! -f "$LOG" ]]; then
    continue
  fi
  if grep -aq "^\[publish\] done" "$LOG"; then
    stop_instance "run finished and published"
  fi
  if grep -aq "^\[error\] training failed\|^\[error\] no best or final checkpoint" "$LOG"; then
    stop_instance "training failed"
  fi
  age=$(( $(date +%s) - $(stat -c %Y "$LOG" 2>/dev/null || stat -f %m "$LOG") ))
  if (( age > STALL_MINUTES * 60 )); then
    stop_instance "no log progress for $((age / 60)) min"
  fi
done
