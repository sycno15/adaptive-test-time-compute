#!/usr/bin/env bash
set -Eeuo pipefail

PROJECT_DIR="${PROJECT_DIR:-${HOME}/Project}"
PYTHON_BIN="${PROJECT_DIR}/.venv/bin/python"
SMOKE_CONFIG="configs/qwen35_4b.yaml"
OVERNIGHT_CONFIG="configs/qwen35_4b_overnight.yaml"
LOG_DIR="${PROJECT_DIR}/logs"

mkdir -p "${LOG_DIR}"
cd "${PROJECT_DIR}"
exec >>"${LOG_DIR}/run_4b_overnight.log" 2>&1

step() {
    printf '[%s] %s\n' "$(date -Is)" "$1"
    printf 'step=%s\n' "$1" >"${LOG_DIR}/run_4b_overnight.status"
}

step "waiting_for_current_4b_pilot"
while pgrep -u "$(id -u)" -f '[a]daptive_compute collect --config configs/qwen35_4b.yaml --overwrite' >/dev/null; do
    sleep 30
done

step "training_current_4b_pilot"
"${PYTHON_BIN}" -u -m adaptive_compute train --config "${SMOKE_CONFIG}"

step "evaluating_current_4b_pilot"
"${PYTHON_BIN}" -u -m adaptive_compute evaluate --config "${SMOKE_CONFIG}" --calibration

step "preparing_overnight_data"
"${PYTHON_BIN}" -u -m adaptive_compute prepare --config "${OVERNIGHT_CONFIG}" --overwrite

step "collecting_overnight_response_banks"
"${PYTHON_BIN}" -u -m adaptive_compute collect --config "${OVERNIGHT_CONFIG}"

step "training_overnight_controller"
"${PYTHON_BIN}" -u -m adaptive_compute train --config "${OVERNIGHT_CONFIG}"

step "evaluating_overnight_results"
"${PYTHON_BIN}" -u -m adaptive_compute evaluate --config "${OVERNIGHT_CONFIG}" --calibration

step "complete"
printf '[%s] Overnight 4B workflow complete.\n' "$(date -Is)"
