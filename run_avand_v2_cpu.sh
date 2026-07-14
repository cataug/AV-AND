#!/usr/bin/env bash

ROOT="$HOME/AV-AND"
PY="$ROOT/.venv_manifest/bin/python"
SCRIPT="$ROOT/scripts/04_avand_v2_cpu.py"
LOG_DIR="$ROOT/outputs/v2/logs"

mkdir -p "$LOG_DIR"

if [ ! -x "$PY" ]; then
    echo "Не найден Python: $PY"
elif [ ! -f "$SCRIPT" ]; then
    echo "Не найден v2 pipeline: $SCRIPT"
elif [ ! -f "$ROOT/scripts/03_avand_cpu_pipeline.py" ]; then
    echo "Не найден v1 core: $ROOT/scripts/03_avand_cpu_pipeline.py"
else
    cd "$ROOT"
    AVAND_BLAS_THREADS=1 "$PY" "$SCRIPT" \
      --stage all \
      --max-workers 0 \
      2>&1 | tee "$LOG_DIR/full_v2_cpu_run.log"
fi
