#!/usr/bin/env bash

ROOT="$HOME/AV-AND"
PY="$ROOT/.venv_manifest/bin/python"
SCRIPT="$ROOT/scripts/03_avand_cpu_pipeline.py"
LOG_DIR="$ROOT/outputs/logs"

mkdir -p "$LOG_DIR"

if [ -x "$PY" ] && [ -f "$SCRIPT" ]; then
    cd "$ROOT"
    "$PY" "$SCRIPT" --stage all --max-workers 0       2>&1 | tee "$LOG_DIR/full_cpu_run.log"
else
    echo "Не найден Python или pipeline:"
    echo "Python: $PY"
    echo "Script: $SCRIPT"
fi
