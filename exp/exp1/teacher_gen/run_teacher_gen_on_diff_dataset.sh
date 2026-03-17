#!/usr/bin/env bash
set -euo pipefail

CONFIG_DIR="exp/exp1/configs"
TOP_K="${1:-0}"

if ! [[ "$TOP_K" =~ ^[0-9]+$ ]]; then
  echo "[ERROR] TOP_K must be a non-negative integer, got: $TOP_K" >&2
  exit 1
fi

if [[ ! -d "$CONFIG_DIR" ]]; then
  echo "[ERROR] config dir not found: $CONFIG_DIR" >&2
  exit 1
fi

shopt -s nullglob
configs=("$CONFIG_DIR"/*.yml "$CONFIG_DIR"/*.yaml)
shopt -u nullglob

if [[ ${#configs[@]} -eq 0 ]]; then
  echo "[ERROR] no config files found in: $CONFIG_DIR" >&2
  exit 1
fi

if [[ "$TOP_K" -gt 0 ]]; then
  configs=("${configs[@]:0:$TOP_K}")
fi

echo "[INFO] run ${#configs[@]} config(s) from $CONFIG_DIR (TOP_K=$TOP_K)"

for cfg in "${configs[@]}"; do
  echo "[RUN] $cfg"
  python core/teacher_gen/run_teacher_gen.py --config "$cfg" --concurrency 20 --resume
done

echo "[DONE] all configs finished"
