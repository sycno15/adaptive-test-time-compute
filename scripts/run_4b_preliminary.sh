#!/usr/bin/env bash
set -Eeuo pipefail

PROJECT_DIR="${PROJECT_DIR:-${HOME}/Project}"
PYTHON_BIN="${PROJECT_DIR}/.venv/bin/python"
FEASIBILITY_CONFIG="configs/qwen35_4b_feasibility.yaml"
PRELIMINARY_CONFIG="configs/qwen35_4b_preliminary.yaml"
LOG_DIR="${PROJECT_DIR}/logs"

mkdir -p "${LOG_DIR}"
cd "${PROJECT_DIR}"
exec >>"${LOG_DIR}/run_4b_preliminary.log" 2>&1

step() {
    printf '[%s] %s\n' "$(date -Is)" "$1"
    printf 'step=%s\n' "$1" >"${LOG_DIR}/run_4b_preliminary.status"
}

step "waiting_for_feasibility_collection"
while pgrep -u "$(id -u)" -f '[a]daptive_compute collect --config configs/qwen35_4b_feasibility.yaml --overwrite' >/dev/null; do
    sleep 30
done

step "training_feasibility_controller"
"${PYTHON_BIN}" -u -m adaptive_compute train --config "${FEASIBILITY_CONFIG}"

step "evaluating_feasibility_run"
"${PYTHON_BIN}" -u -m adaptive_compute evaluate --config "${FEASIBILITY_CONFIG}" --calibration

step "preparing_preliminary_data"
"${PYTHON_BIN}" -u -m adaptive_compute prepare --config "${PRELIMINARY_CONFIG}" --overwrite

step "collecting_preliminary_response_banks"
"${PYTHON_BIN}" -u -m adaptive_compute collect --config "${PRELIMINARY_CONFIG}"

step "training_preliminary_controller"
"${PYTHON_BIN}" -u -m adaptive_compute train --config "${PRELIMINARY_CONFIG}"

step "evaluating_preliminary_results"
"${PYTHON_BIN}" -u -m adaptive_compute evaluate --config "${PRELIMINARY_CONFIG}" --calibration

step "complete"
printf '[%s] Preliminary 4B workflow complete.\n' "$(date -Is)"
