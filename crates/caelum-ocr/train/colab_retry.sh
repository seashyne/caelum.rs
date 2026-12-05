#!/usr/bin/env bash
# Retry `colab run` while Colab has no capacity for the requested accelerator.
#
#   ./colab_retry.sh --gpu L4 --keep --timeout 0 --session somtum colab_run.py --corpus 60000
#   ./colab_retry.sh --attempts 10 --delay 90 --gpu L4 ...
#
# Colab answers HTTP 503 at allocation when the accelerator pool is empty
# (L4 and G4 go in and out through the day; T4 is almost always there). The
# whole `colab run` is retried, because the failure happens before the script
# starts, so nothing has been uploaded or trained yet. Any other failure is
# passed straight through: a run that died mid-training must not be restarted
# silently, and `--keep` may have left a session to inspect.
#
# Wrapper options come first and are the only ones this script reads; the
# rest is handed to `colab run` verbatim.
set -uo pipefail

usage() {
    awk 'NR > 1 && /^#/ { sub(/^# ?/, ""); print; next } NR > 1 { exit }' "$0"
    exit "${1:-2}"
}

attempts=6
delay=45
while [ $# -gt 0 ]; do
    case "$1" in
        --attempts) attempts="${2:?--attempts needs a number}"; shift 2 ;;
        --delay)    delay="${2:?--delay needs seconds}"; shift 2 ;;
        -h|--help)  usage 0 ;;
        *)          break ;;
    esac
done
[ $# -ge 1 ] || usage

log="${COLAB_RETRY_LOG:-/tmp/colab-retry.log}"
: > "$log"

for ((i = 1; i <= attempts; i++)); do
    echo "[retry] attempt $i/$attempts: colab run $*" >&2
    colab run "$@" 2>&1 | tee -a "$log"
    code=${PIPESTATUS[0]}
    if ! grep -q "HTTP 503" "$log"; then
        exit "$code"
    fi
    if ((i == attempts)); then
        echo "[retry] no capacity after $attempts attempts; try --gpu T4 or wait" >&2
        exit 1
    fi
    echo "[retry] no capacity, sleeping ${delay}s" >&2
    sleep "$delay"
    : > "$log"
done
