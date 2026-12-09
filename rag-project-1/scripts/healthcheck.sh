#!/usr/bin/env bash
# Day 21: Linux/Shell — 服务健康检查，cron 或部署后验证用
set -euo pipefail
URL="${1:-http://127.0.0.1:8000/health}"
for i in 1 2 3 4 5; do
  if curl -fsS "$URL" | grep -q '"ok"'; then echo "healthy: $URL"; exit 0; fi
  echo "retry $i..."; sleep 2
done
echo "unhealthy: $URL" >&2; exit 1
