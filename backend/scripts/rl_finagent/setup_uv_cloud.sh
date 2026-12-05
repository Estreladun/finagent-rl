#!/usr/bin/env bash
# Run on Hengyuan Cloud (/hy-tmp/finagent) to configure uv + Python 3.11 + vLLM + PEFT cleanly.
set -euo pipefail

WORK_ROOT="$(cd -- "$(dirname -- "$0")/../../.." && pwd -P)"
DATA_DISK="${DATA_DISK:-/hy-tmp}"
mkdir -p "$DATA_DISK/uv_cache" "$DATA_DISK/hf_cache"

export UV_CACHE_DIR="$DATA_DISK/uv_cache"
export HF_HOME="$DATA_DISK/hf_cache"
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
export PIP_INDEX_URL="${PIP_INDEX_URL:-https://mirrors.aliyun.com/pypi/simple/}"
export UV_DEFAULT_INDEX="$PIP_INDEX_URL"
export PATH="$HOME/.local/bin:/usr/local/bin:$PATH"

if ! command -v uv >/dev/null 2>&1; then
  echo "[setup_uv] installing uv via Aliyun PyPI mirror ..."
  python3 -m pip install -i "$PIP_INDEX_URL" -q uv
fi

SYS_PY="$(command -v python3)"
cd "$WORK_ROOT/backend"
echo "[setup_uv] creating virtual environment with local $SYS_PY at $WORK_ROOT/backend/.venv ..."
uv venv .venv --python "$SYS_PY"

echo "[setup_uv] installing vLLM + LoRA post-training + FIRE Agent dependencies ..."
uv pip install --no-cache --python .venv/bin/python --index-url "$PIP_INDEX_URL" \
  "vllm>=0.7.3" \
  "peft>=0.13.0" \
  "accelerate>=1.1.0" \
  "datasets>=3.1.0" \
  "huggingface-hub>=0.26.0" \
  "modelscope>=1.20.0" \
  "hf_transfer>=0.1.8" \
  "aiohttp>=3.11.0" \
  "beautifulsoup4>=4.12.3" \
  "pandas>=2.2.0" \
  "akshare>=1.15.0" \
  "XlsxWriter>=3.2.0" \
  "tabulate>=0.9.0" \
  -e .

# Create a clean, secret-free cloud env file pointing Mint-Cu & FIRE Agent to local vLLM (port 8001)
cat > "$WORK_ROOT/.env.cloud_demo" <<'EOF'
FIRE_AGENT_MODEL=Mint-Cu
FIRE_AGENT_API_KEY=local-vllm-key
FIRE_AGENT_BASE_URL=http://127.0.0.1:8001/v1
FIRE_AGENT_MODEL_MAX_TOKENS=2048
FIRE_AGENT_MODEL_TEMPERATURE=0
FIRE_AGENT_MINT_CU_MODEL=Mint-Cu
FIRE_AGENT_MINT_CU_API_KEY=local-vllm-key
FIRE_AGENT_MINT_CU_BASE_URL=http://127.0.0.1:8001/v1
FIRE_AGENT_MINT_CU_MAX_TOKENS=2048
FIRE_AGENT_CONTEXT_COMPRESSION_MODE=deterministic
FIRE_AGENT_SEC_USER_AGENT=fire-agent-research research@example.com
FIRE_AGENT_BRIDGE_URL=http://127.0.0.1:4182
FIRE_AGENT_BRIDGE_TOKEN=finagent-local-bridge-token-2026
EOF

.venv/bin/python -c "import torch, transformers, peft, vllm, fire_agent; print('CUDA available:', torch.cuda.is_available(), 'Device:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
echo "[setup_uv] 环境就绪！"
