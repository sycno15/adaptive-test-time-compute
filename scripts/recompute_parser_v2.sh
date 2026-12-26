#!/usr/bin/env bash
set -Eeuo pipefail

PROJECT_DIR="${PROJECT_DIR:-${HOME}/Project}"
PYTHON_BIN="${PROJECT_DIR}/.venv/bin/python"
LOG_DIR="${PROJECT_DIR}/logs"

mkdir -p "${LOG_DIR}"
cd "${PROJECT_DIR}"
exec >>"${LOG_DIR}/recompute_parser_v2.log" 2>&1

step() {
    printf '[%s] %s\n' "$(date -Is)" "$1"
    printf 'step=%s\n' "$1" >"${LOG_DIR}/recompute_parser_v2.status"
}

for pair in \
    "pilot:configs/qwen35_4b_feasibility.yaml" \
    "preliminary:configs/qwen35_4b_preliminary.yaml"; do
    name="${pair%%:*}"
    config="${pair#*:}"
    step "reparse_${name}"
    "${PYTHON_BIN}" -u -m adaptive_compute reparse --config "${config}"
    step "train_${name}"
    "${PYTHON_BIN}" -u -m adaptive_compute train --config "${config}"
    step "evaluate_${name}"
    "${PYTHON_BIN}" -u -m adaptive_compute evaluate --config "${config}" --calibration
done

step "complete"
printf '[%s] Parser-v2 recompute complete.\n' "$(date -Is)"
