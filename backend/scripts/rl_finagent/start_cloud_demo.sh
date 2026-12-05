#!/usr/bin/env bash
# Launch vLLM (E2 7B model) + FIRE Bridge + Web Workbench directly on Hengyuan Cloud!
set -euo pipefail

WORK_ROOT="$(cd -- "$(dirname -- "$0")/../../.." && pwd -P)"
BACKEND_DIR="$WORK_ROOT/backend"
DATA_DISK="${DATA_DISK:-/hy-tmp}"
DEFAULT_MODEL="$DATA_DISK/models/qwen7b_standard_e2_step_rpo_merged"
if [ ! -d "$DEFAULT_MODEL" ] && [ -d "$DATA_DISK/models/qwen7b_fast_e2_step_rpo_merged" ]; then
  DEFAULT_MODEL="$DATA_DISK/models/qwen7b_fast_e2_step_rpo_merged"
fi
MODEL_DIR="${1:-$DEFAULT_MODEL}"
FRONTEND_PORT="${FRONTEND_PORT:-6006}"

# Ensure Node >= 22.13 is available on Linux server (installs portable Node 22.14 into /hy-tmp/node22 if missing)
if ! command -v node >/dev/null 2>&1 || ! node -e 'const [M,m]=process.versions.node.split(".").map(Number);process.exit(M>22||(M===22&&m>=13)?0:1)' 2>/dev/null; then
  NODE_DIR="$DATA_DISK/node22"
  if [ ! -x "$NODE_DIR/bin/node" ]; then
    echo "[cloud_demo] downloading portable Node v22.14.0-linux-x64 to $NODE_DIR ..."
    mkdir -p "$NODE_DIR"
    curl -LsSf https://npmmirror.com/mirrors/node/v22.14.0/node-v22.14.0-linux-x64.tar.xz \
      | tar -xJ --strip-components=1 -C "$NODE_DIR"
  fi
  export PATH="$NODE_DIR/bin:$PATH"
fi

if [ ! -f "$WORK_ROOT/node_modules/vinext/dist/cli.js" ]; then
  echo "[cloud_demo] installing frontend node_modules ..."
  cd "$WORK_ROOT"
  npm install --registry=https://registry.npmmirror.com
fi

# Start vLLM if not already listening on 8001
if ! curl -sf http://127.0.0.1:8001/health >/dev/null 2>&1; then
  echo "[cloud_demo] starting vLLM with $MODEL_DIR on port 8001 ..."
  nohup "$BACKEND_DIR/.venv/bin/vllm" serve "$MODEL_DIR" \
    --served-model-name "Mint-Cu" \
    --host 127.0.0.1 \
    --port 8001 \
    --dtype bfloat16 \
    --max-model-len 16384 \
    --gpu-memory-utilization 0.85 \
    --enable-auto-tool-choice \
    --tool-call-parser hermes \
    > "$BACKEND_DIR/logs/vllm_demo.log" 2>&1 &
  for i in $(seq 1 120); do
    curl -sf http://127.0.0.1:8001/health >/dev/null 2>&1 && break
    sleep 3
  done
fi

# Launch bridge + frontend with zero-key local demo config
cd "$WORK_ROOT"
FIRE_AGENT_ENV_FILE="$WORK_ROOT/.env.cloud_demo" \
FIRE_AGENT_BRIDGE_CONFIG="$BACKEND_DIR/configs/qa/demo_local_finagent.yaml" \
FIRE_AGENT_FRONTEND_PORT="$FRONTEND_PORT" \
./start_latest_finagent.sh

SAMPLE_FILING="$(ls "$BACKEND_DIR/data/docfinqa"*/filings/*.txt 2>/dev/null | head -n 1 || true)"
echo ""
echo "=================================================================="
echo "云端 Demo 已启动！请在 Mac 本地终端执行以下 SSH 隧道命令后打开浏览器："
echo "  ssh -CNg -L ${FRONTEND_PORT}:127.0.0.1:${FRONTEND_PORT} -p <恒源云SSH端口> root@<恒源云SSH地址>"
echo "浏览器访问：http://localhost:${FRONTEND_PORT}/?view=workbench"
if [ -n "$SAMPLE_FILING" ]; then
  echo "示例测试财报路径（可直接复制进提问框测试多轮检索+计算）：$SAMPLE_FILING"
fi
echo "=================================================================="
