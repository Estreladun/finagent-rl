#!/usr/bin/env bash
# Run on Mac to create a clean, secret-free source tarball (<5MB) for Hengyuan Cloud (/hy-tmp).
set -euo pipefail

PROJECT_DIR="$(cd -- "$(dirname -- "$0")/../../.." && pwd -P)"
OUT_TAR="${1:-$PROJECT_DIR/../finagent_hengyuanyun.tar.gz}"

cd "$PROJECT_DIR"
COPYFILE_DISABLE=1 tar -czf "$OUT_TAR" \
  --exclude='.env*' \
  --exclude='node_modules' \
  --exclude='backend/venv' \
  --exclude='backend/.venv' \
  --exclude='backend/logs/*' \
  --exclude='backend/data' \
  --exclude='backend/runs' \
  --exclude='backend/models' \
  --exclude='dist' \
  --exclude='.next' \
  --exclude='.wrangler' \
  --exclude='*.log' \
  --exclude='__pycache__' \
  --exclude='.DS_Store' \
  .

ls -lh "$OUT_TAR"
echo "打包完成：$OUT_TAR"
