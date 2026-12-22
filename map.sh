#!/usr/bin/env bash
# 히트맵(2D PNG) + 3D 인터랙티브 HTML 생성 도우미
# 사용: ./map.sh [points.csv] [추가 옵션...]
#   예: ./map.sh
#       ./map.sh data/points.csv --ap-pos data/ap_pos.csv
set -euo pipefail

cd "$(dirname "$0")"

PTS="${1:-data/points.csv}"
shift || true

if [ ! -f "$PTS" ]; then
    echo "없음: $PTS  (./log.sh로 먼저 측정해)"
    exit 1
fi

exec .venv/bin/python host/heatmap.py "$PTS" -o out/plots --step 0.5 --html "$@"
