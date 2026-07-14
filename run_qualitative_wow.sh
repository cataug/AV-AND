#!/usr/bin/env bash

ROOT="$HOME/AV-AND"
PY="$ROOT/.venv_manifest/bin/python"
SCRIPT="$ROOT/scripts/06_make_qualitative_wow.py"
LOG_DIR="$ROOT/outputs/qualitative_wow"

mkdir -p "$LOG_DIR"

if [ ! -x "$PY" ]; then
    echo "Не найден Python: $PY"
elif [ ! -f "$SCRIPT" ]; then
    echo "Не найден скрипт: $SCRIPT"
elif ! "$PY" -c 'import numpy, matplotlib' >/dev/null 2>&1; then
    echo "В .venv_manifest не импортируется matplotlib."
    echo "Проверь: $PY -c 'import matplotlib; print(matplotlib.__version__)'"
else
    cd "$ROOT"
    "$PY" "$SCRIPT" --protocol group --dpi 260       2>&1 | tee "$LOG_DIR/qualitative_run.log"
fi
