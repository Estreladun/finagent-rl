#!/usr/bin/env bash
set -euo pipefail
APP_DIR="$(cd -- "$(dirname -- "$0")" && pwd -P)"
BACKEND_DIR="$APP_DIR/backend"
ENV_FILE="${FIRE_AGENT_ENV_FILE:-$APP_DIR/.env.local_mintcu}"
BRIDGE_CONFIG="${FIRE_AGENT_BRIDGE_CONFIG:-$BACKEND_DIR/configs/qa/fin_deepsearch_sft.yaml}"
BRIDGE_PORT="${FIRE_AGENT_BRIDGE_PORT:-4182}"
FRONTEND_PORT="${FIRE_AGENT_FRONTEND_PORT:-3000}"
LOG_DIR="$BACKEND_DIR/logs"
CHECK_ONLY=false
if [ "${1:-}" = "--check" ]; then
  CHECK_ONLY=true
elif [ "$#" -gt 0 ]; then
  echo "用法：$0 [--check]" >&2
  exit 2
fi
resolve_python() {
  local candidate
  for candidate in \
    "${FIRE_AGENT_PYTHON_EXECUTABLE:-${FIRE_AGENT_PYTHON:-}}" \
    "$BACKEND_DIR/.venv/bin/python" \
    "$BACKEND_DIR/venv/bin/python" \
    "${HOME}/.local/share/uv/python/"*/bin/python3.12 \
    "$(command -v python3 || true)"; do
    [ -n "$candidate" ] && [ -x "$candidate" ] || continue
    if "$candidate" -c 'import sys; sys.exit(sys.version_info < (3, 10))' >/dev/null 2>&1; then
      printf '%s\n' "$candidate"
      return 0
    fi
  done
  return 1
}
resolve_node() {
  local candidate
  for candidate in \
    "${FIRE_AGENT_NODE_EXECUTABLE:-}" \
    "$(command -v node || true)" \
    "${HOME}/.cache/codex-runtimes/codex-primary-runtime/dependencies/node/bin/node" \
    "/Applications/ChatGPT.app/Contents/Resources/cua_node/bin/node"; do
    [ -n "$candidate" ] && [ -x "$candidate" ] || continue
    if "$candidate" -e 'const [major, minor] = process.versions.node.split(".").map(Number); process.exit(major > 22 || (major === 22 && minor >= 13) ? 0 : 1)' >/dev/null 2>&1; then
      printf '%s\n' "$candidate"
      return 0
    fi
  done
  return 1
}
PYTHON_BIN="$(resolve_python)" || {
  echo "缺少 Python >= 3.10。可用 FIRE_AGENT_PYTHON_EXECUTABLE 指定本机解释器。" >&2
  exit 1
}
NODE_BIN="$(resolve_node)" || {
  echo "缺少 Node >= 22.13。可用 FIRE_AGENT_NODE_EXECUTABLE 指定本机 Node。" >&2
  exit 1
}
printf '项目：%s\n配置：%s\nPython：%s\nNode：%s\n' "$APP_DIR" "$ENV_FILE" "$PYTHON_BIN" "$NODE_BIN"
[ -f "$ENV_FILE" ] || { echo "配置文件不存在：$ENV_FILE" >&2; exit 1; }
[ -f "$APP_DIR/node_modules/vinext/dist/cli.js" ] || {
  echo "前端依赖不完整：缺少 node_modules/vinext/dist/cli.js。" >&2
  exit 1
}
"$PYTHON_BIN" - "$ENV_FILE" <<'PY_CHECK'
import importlib.util
import sys
from pathlib import Path
values = {}
for raw in Path(sys.argv[1]).read_text(encoding="utf-8").splitlines():
    line = raw.strip()
    if line and not line.startswith("#") and "=" in line:
        key, value = line.split("=", 1)
        values[key.strip()] = value.strip().strip("\"'")
if not (values.get("FIRE_AGENT_BRIDGE_TOKEN") or values.get("FIRE_AGENT_API_KEY")):
    raise SystemExit("配置缺少 FIRE_AGENT_BRIDGE_TOKEN 或 FIRE_AGENT_API_KEY。")
modules = {"aiohttp": "aiohttp", "dotenv": "python-dotenv", "yaml": "PyYAML", "json_repair": "json_repair"}
missing = [package for module, package in modules.items() if importlib.util.find_spec(module) is None]
if missing:
    raise SystemExit("后端依赖尚未安装：" + ", ".join(missing) + "。详见 启动必看.md。")
print("基础依赖与 bridge 配置检查通过；没有调用模型或外部服务。")
PY_CHECK
if [ "$CHECK_ONLY" = true ]; then
  exit 0
fi
# Existing listeners are stopped only after all preflight checks pass.
for port in "$BRIDGE_PORT" "$FRONTEND_PORT"; do
  if command -v lsof >/dev/null 2>&1; then
    pids="$(lsof -tiTCP:"$port" -sTCP:LISTEN 2>/dev/null || true)"
    if [ -n "$pids" ]; then
      kill $pids 2>/dev/null || true
    fi
  elif command -v fuser >/dev/null 2>&1; then
    fuser -k "${port}/tcp" >/dev/null 2>&1 || true
  fi
done
sleep 1
mkdir -p "$LOG_DIR"
cd "$BACKEND_DIR"
nohup "$PYTHON_BIN" bridge/fire_agent_bridge.py \
  --host 127.0.0.1 --port "$BRIDGE_PORT" --env-file "$ENV_FILE" --config "$BRIDGE_CONFIG" \
  > "$LOG_DIR/latest-finagent-bridge.log" 2>&1 &
sleep 3
cd "$APP_DIR"
FIRE_AGENT_BRIDGE_URL="http://127.0.0.1:$BRIDGE_PORT" nohup "$NODE_BIN" --env-file="$ENV_FILE" \
  node_modules/vinext/dist/cli.js dev --port "$FRONTEND_PORT" \
  > "$LOG_DIR/latest-finagent-dev.log" 2>&1 &
sleep 3
lsof -nP -iTCP:"$BRIDGE_PORT" -sTCP:LISTEN 2>/dev/null || true
lsof -nP -iTCP:"$FRONTEND_PORT" -sTCP:LISTEN 2>/dev/null || true
printf '工作台：http://localhost:%s/?view=workbench\n日志：%s\n' "$FRONTEND_PORT" "$LOG_DIR"
