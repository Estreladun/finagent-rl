#!/usr/bin/env bash
# End-to-end stage-resumable 7B Financial Agent SFT + Process-Verified Step-RPO pipeline on 1x A100.
set -euo pipefail

WORK_ROOT="$(cd -- "$(dirname -- "$0")/../../.." && pwd -P)"
BACKEND_DIR="$WORK_ROOT/backend"
PY="$BACKEND_DIR/.venv/bin/python"
VLLM_BIN="$BACKEND_DIR/.venv/bin/vllm"

DATA_DISK="${DATA_DISK:-/hy-tmp}"
export HF_HOME="${HF_HOME:-$DATA_DISK/hf_cache}"
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
export FIRE_AGENT_ENV_FILE="$WORK_ROOT/.env.cloud_demo"
export FIRE_AGENT_CONTEXT_COMPRESSION_MODE="deterministic"
export FIRE_AGENT_FINAL_TOOL_CHOICE="${FIRE_AGENT_FINAL_TOOL_CHOICE:-auto}"
export PYTHONUNBUFFERED=1

# Configure FinanceBench LLM-as-judge automatically when DEEPSEEK_API_KEY is available
if [ -n "${DEEPSEEK_API_KEY:-}" ] && [ -z "${FIRE_AGENT_FINANCEBENCH_JUDGE_API_KEY:-}" ]; then
  export FIRE_AGENT_FINANCEBENCH_JUDGE_MODEL="${DEEPSEEK_MODEL:-deepseek-chat}"
  export FIRE_AGENT_FINANCEBENCH_JUDGE_BASE_URL="${DEEPSEEK_BASE_URL:-https://api.deepseek.com}"
  export FIRE_AGENT_FINANCEBENCH_JUDGE_API_KEY="$DEEPSEEK_API_KEY"
  export FIRE_AGENT_FINANCEBENCH_JUDGE_TEMPERATURE="0"
  export FIRE_AGENT_FINANCEBENCH_JUDGE_MAX_TOKENS="512"
fi

BASE_MODEL_REPO="${BASE_MODEL_REPO:-Qwen/Qwen2.5-7B-Instruct}"
TEACHER_MODEL_REPO="${TEACHER_MODEL_REPO:-Qwen/Qwen2.5-32B-Instruct-AWQ}"
BASE_MODEL_DIR="$DATA_DISK/models/Qwen2.5-7B-Instruct"
TEACHER_MODEL_DIR="$DATA_DISK/models/Qwen2.5-32B-Instruct-AWQ"

# PROFILE:
# - standard : full scale (1200 SFT, 2000 RL x K=6, official 922 DocFinQA + 150 FinanceBench, ~7.5-9h on 1x A100-40G)
# - balanced : recommended 1x A100-40G main run (800 SFT, 1200 RL x K=6, official 922 DocFinQA + 150 FinanceBench, ~4.5-5.5h)
# - fast     : compact run (320 SFT, 600 RL x K=6, 300 DocFinQA + 150 FinanceBench, ~2.5h)
# - smoke    : sanity check (16 SFT, 24 RL x K=4, 20 DocFinQA + 20 FinanceBench, ~20m)
PROFILE="${PROFILE:-standard}"
if [ "$PROFILE" = "smoke" ]; then
  SFT_COUNT=16; RL_COUNT=24; VAL_COUNT=10; TEST_COUNT=20; K_ROLLOUTS=4; FB_LIMIT=20
elif [ "$PROFILE" = "fast" ]; then
  SFT_COUNT=320; RL_COUNT=600; VAL_COUNT=100; TEST_COUNT=300; K_ROLLOUTS=6; FB_LIMIT=0
elif [ "$PROFILE" = "balanced" ]; then
  SFT_COUNT=800; RL_COUNT=600; VAL_COUNT=200; TEST_COUNT=0; K_ROLLOUTS=4; FB_LIMIT=0
else
  SFT_COUNT=1200; RL_COUNT=2000; VAL_COUNT=200; TEST_COUNT=0; K_ROLLOUTS=6; FB_LIMIT=0
fi

RUN_DIR="${RUN_DIR:-$DATA_DISK/runs/qwen7b_${PROFILE}}"
DATA_DIR="${DATA_DIR:-$BACKEND_DIR/data/docfinqa_${PROFILE}}"

mkdir -p "$DATA_DISK/models" "$RUN_DIR/logs" "$RUN_DIR/eval" "$RUN_DIR/rollouts"

VLLM_PID=""
stop_vllm() {
  if [ -n "${VLLM_PID:-}" ] && kill -0 "$VLLM_PID" 2>/dev/null; then
    echo "[vllm] stopping pid=$VLLM_PID ..."
    kill "$VLLM_PID" 2>/dev/null || true
    sleep 3
    kill -9 "$VLLM_PID" 2>/dev/null || true
    wait "$VLLM_PID" 2>/dev/null || true
  fi
  pkill -9 -f "vllm.entrypoints.openai.api_server" 2>/dev/null || true
  pkill -9 -f "bin/vllm serve" 2>/dev/null || true
  fuser -k 8001/tcp 2>/dev/null || true
  VLLM_PID=""
  for _ in $(seq 1 15); do
    if ! curl -sf http://127.0.0.1:8001/health >/dev/null 2>&1; then
      break
    fi
    sleep 1
  done
  sleep 2
}
trap stop_vllm EXIT

start_vllm() {
  local model_path="$1"
  local served_name="$2"
  local extra_flags="${3:-}"
  stop_vllm
  echo "[vllm] starting $served_name from $model_path ..."
  nohup "$VLLM_BIN" serve "$model_path" \
    --served-model-name "$served_name" \
    --host 127.0.0.1 \
    --port 8001 \
    --dtype bfloat16 \
    --max-model-len 16384 \
    --gpu-memory-utilization 0.88 \
    --enable-auto-tool-choice \
    --tool-call-parser hermes \
    $extra_flags \
    > "$RUN_DIR/logs/vllm_${served_name}.log" 2>&1 &
  VLLM_PID=$!

  for i in $(seq 1 120); do
    if curl -sf http://127.0.0.1:8001/health >/dev/null 2>&1; then
      echo "[vllm] $served_name ready on 127.0.0.1:8001 (waited $((i*3))s)"
      return 0
    fi
    if ! kill -0 "$VLLM_PID" 2>/dev/null; then
      echo "[vllm] process exited prematurely! Tail of log:" >&2
      tail -n 40 "$RUN_DIR/logs/vllm_${served_name}.log" >&2
      exit 1
    fi
    sleep 3
  done
  echo "[vllm] timed out waiting for healthcheck" >&2
  exit 1
}

cd "$BACKEND_DIR"

# ==============================================================================
# Stage 0: Download datasets & Qwen2.5-7B-Instruct + Prepare Splits
# ==============================================================================
if [ ! -f "$DATA_DIR/manifest.json" ]; then
  DATASET_ARG="kensho/DocFinQA"
  if [ -f "$DATA_DISK/raw_datasets/DocFinQA/train.parquet" ]; then
    DATASET_ARG="$DATA_DISK/raw_datasets/DocFinQA"
  fi
  echo "=== [Stage 0] Preparing DocFinQA & FinanceBench-150 (source=$DATASET_ARG) ==="
  "$PY" scripts/rl_finagent/prepare_docfinqa.py \
    --dataset_name "$DATASET_ARG" \
    --output_dir "$DATA_DIR" \
    --financebench_repo "$BACKEND_DIR/data/financebench_repo" \
    --sft_count "$SFT_COUNT" \
    --rl_count "$RL_COUNT" \
    --val_count "$VAL_COUNT" \
    --test_count "$TEST_COUNT"
  # Reclaim ~6GB HuggingFace Arrow cache once deduplicated local filings are written
  rm -rf "$HF_HOME/datasets" "$BACKEND_DIR/data/financebench_repo/.git" 2>/dev/null || true
fi

if [ ! -f "$BASE_MODEL_DIR/config.json" ] && [ ! -f "$DATA_DISK/models/qwen7b_${PROFILE}_e1_merged/config.json" ]; then
  echo "=== [Stage 0] Downloading $BASE_MODEL_REPO to $BASE_MODEL_DIR ==="
  if [ -x "$BACKEND_DIR/.venv/bin/modelscope" ]; then
    "$BACKEND_DIR/.venv/bin/modelscope" download --model "$BASE_MODEL_REPO" --local_dir "$BASE_MODEL_DIR"
  else
    "$BACKEND_DIR/.venv/bin/huggingface-cli" download "$BASE_MODEL_REPO" --local-dir "$BASE_MODEL_DIR"
  fi
fi

# ==============================================================================
# Stage 1: E0 Base Model Evaluation (DocFinQA + FinanceBench-150)
# ==============================================================================
if [ ! -f "$RUN_DIR/eval/e0_docfinqa_test.jsonl.summary.json" ] || { [ -f "$DATA_DIR/financebench_150.jsonl" ] && [ ! -f "$RUN_DIR/eval/e0_financebench_150.jsonl.summary.json" ]; }; then
  echo "=== [Stage 1] Evaluating E0 Base Model ==="
  start_vllm "$BASE_MODEL_DIR" "qwen7b-e0"
  if [ ! -f "$RUN_DIR/eval/e0_docfinqa_test.jsonl.summary.json" ]; then
    "$PY" scripts/rl_finagent/sample_rollouts_async.py \
      --bench docfinqa \
      --infile "$DATA_DIR/test.jsonl" \
      --outfile "$RUN_DIR/eval/e0_docfinqa_test.jsonl" \
      --model "qwen7b-e0" \
      --temperature 0.0 \
      --max_workers 24
  fi
  if [ -f "$DATA_DIR/financebench_150.jsonl" ] && [ ! -f "$RUN_DIR/eval/e0_financebench_150.jsonl.summary.json" ]; then
    "$PY" scripts/rl_finagent/sample_rollouts_async.py \
      --bench financebench \
      --infile "$DATA_DIR/financebench_150.jsonl" \
      --outfile "$RUN_DIR/eval/e0_financebench_150.jsonl" \
      --model "qwen7b-e0" \
      --temperature 0.0 \
      --limit "$FB_LIMIT" \
      --max_workers 24
  fi
  stop_vllm
fi

# ==============================================================================
# Stage 2: Teacher Trajectory Generation for E1 SFT Warmup (Zero API Key Needed!)
# Uses DeepSeek API if DEEPSEEK_API_KEY is exported; otherwise uses local 32B-AWQ on A100!
# ==============================================================================
if [ ! -f "$RUN_DIR/sft_turns.jsonl" ]; then
  echo "=== [Stage 2] Synthesizing Process-Verified Teacher SFT Trajectories ==="
  if [ -n "${DEEPSEEK_API_KEY:-}" ]; then
    echo "[Stage 2] Using DeepSeek API teacher (tool_choice=required for zero empty turns) ..."
    FIRE_AGENT_ACTION_TOOL_CHOICE=required "$PY" scripts/rl_finagent/sample_rollouts_async.py \
      --bench docfinqa \
      --infile "$DATA_DIR/sft_seed.jsonl" \
      --outfile "$RUN_DIR/rollouts/teacher_sft_raw.jsonl" \
      --model "${DEEPSEEK_MODEL:-deepseek-chat}" \
      --base_url "${DEEPSEEK_BASE_URL:-https://api.deepseek.com}" \
      --api_key "$DEEPSEEK_API_KEY" \
      --temperature 0.2 \
      --max_workers 16
  else
    echo "[Stage 2] No DEEPSEEK_API_KEY set -> Using free local Qwen2.5-32B-Instruct-AWQ teacher on A100!"
    if [ ! -f "$TEACHER_MODEL_DIR/config.json" ]; then
      "$BACKEND_DIR/.venv/bin/huggingface-cli" download "$TEACHER_MODEL_REPO" \
        --local-dir "$TEACHER_MODEL_DIR"
    fi
    GPU_MEM_GB="$("$PY" -c 'import torch; print(int(torch.cuda.get_device_properties(0).total_memory // (1024**3)) if torch.cuda.is_available() else 80)')"
    if [ "$GPU_MEM_GB" -lt 55 ]; then
      echo "[Stage 2] Detected ${GPU_MEM_GB}GB GPU (A100-40G mode) -> enabling --enforce-eager for 32B-AWQ teacher"
      start_vllm "$TEACHER_MODEL_DIR" "qwen32b-teacher" "--quantization awq_marlin --max-model-len 12288 --enforce-eager"
      TEACHER_WORKERS=8
    else
      start_vllm "$TEACHER_MODEL_DIR" "qwen32b-teacher" "--quantization awq_marlin"
      TEACHER_WORKERS=24
    fi
    "$PY" scripts/rl_finagent/sample_rollouts_async.py \
      --bench docfinqa \
      --infile "$DATA_DIR/sft_seed.jsonl" \
      --outfile "$RUN_DIR/rollouts/teacher_sft_raw.jsonl" \
      --model "qwen32b-teacher" \
      --temperature 0.2 \
      --max_workers "$TEACHER_WORKERS"
    stop_vllm
  fi

  "$PY" scripts/rl_finagent/build_step_dpo_dataset.py \
    --mode sft \
    --infile "$RUN_DIR/rollouts/teacher_sft_raw.jsonl" \
    --outfile "$RUN_DIR/sft_turns.jsonl"
  # Reclaim 19.3GB 32B-AWQ teacher disk space if free space on DATA_DISK is < 35GB
  FREE_GB="$(df -BG "$DATA_DISK" | awk 'NR==2 {gsub("G","",$4); print $4+0}')"
  if [ "${FREE_GB:-100}" -lt 35 ] && [ -d "$TEACHER_MODEL_DIR" ]; then
    echo "[disk_guard] Free disk ${FREE_GB}GB < 35GB -> removing one-time teacher weights $TEACHER_MODEL_DIR"
    rm -rf "$TEACHER_MODEL_DIR"
  fi
fi

# ==============================================================================
# Stage 3: E1 Multi-Turn Episode LoRA SFT + Merge + Evaluation
# ==============================================================================
E1_MERGED="$DATA_DISK/models/qwen7b_${PROFILE}_e1_merged"
if [ ! -f "$E1_MERGED/config.json" ]; then
  echo "=== [Stage 3] Training E1 Episode LoRA SFT ==="
  stop_vllm
  "$PY" scripts/rl_finagent/train_post_training.py \
    --stage sft \
    --model_path "$BASE_MODEL_DIR" \
    --train_file "$RUN_DIR/sft_turns.jsonl" \
    --output_dir "$RUN_DIR/e1_sft" \
    --epochs 2 \
    --lr 3e-5 \
    --lora_r 16 \
    --lora_alpha 32 \
    --grad_accum 8
  "$PY" scripts/rl_finagent/merge_lora.py \
    --base_model "$BASE_MODEL_DIR" \
    --adapter_dir "$RUN_DIR/e1_sft/adapter" \
    --output_dir "$E1_MERGED"
  FREE_GB="$(df -BG "$DATA_DISK" | awk 'NR==2 {gsub("G","",$4); print $4+0}')"
  if [ "${FREE_GB:-100}" -lt 25 ] && [ -d "$BASE_MODEL_DIR" ]; then
    echo "[disk_guard] Free disk ${FREE_GB}GB < 25GB -> removing redundant base copy $BASE_MODEL_DIR (E1 merged & adapter kept)"
    rm -rf "$BASE_MODEL_DIR"
  fi
fi

if [ ! -f "$RUN_DIR/eval/e1_docfinqa_test.jsonl.summary.json" ]; then
  echo "=== [Stage 3b] Evaluating E1 Model ==="
  start_vllm "$E1_MERGED" "qwen7b-e1"
  "$PY" scripts/rl_finagent/sample_rollouts_async.py \
    --bench docfinqa \
    --infile "$DATA_DIR/test.jsonl" \
    --outfile "$RUN_DIR/eval/e1_docfinqa_test.jsonl" \
    --model "qwen7b-e1" \
    --temperature 0.0 \
    --max_workers 24
  if [ -f "$DATA_DIR/financebench_150.jsonl" ]; then
    "$PY" scripts/rl_finagent/sample_rollouts_async.py \
      --bench financebench \
      --infile "$DATA_DIR/financebench_150.jsonl" \
      --outfile "$RUN_DIR/eval/e1_financebench_150.jsonl" \
      --model "qwen7b-e1" \
      --temperature 0.0 \
      --limit "$FB_LIMIT" \
      --max_workers 24
  fi
fi

# ==============================================================================
# Stage 4: E2 Group Rollout (K=6) + Process-Verified Step-RPO + Merge + Eval
# ==============================================================================
if [ ! -f "$RUN_DIR/step_rpo_pairs.jsonl" ]; then
  echo "=== [Stage 4a] Sampling K=${K_ROLLOUTS} Group Rollouts on ${RL_COUNT} RL Prompts ==="
  if ! curl -sf http://127.0.0.1:8001/health >/dev/null 2>&1; then
    start_vllm "$E1_MERGED" "qwen7b-e1"
  fi
  "$PY" scripts/rl_finagent/sample_rollouts_async.py \
    --bench docfinqa \
    --infile "$DATA_DIR/rl_prompts.jsonl" \
    --outfile "$RUN_DIR/rollouts/e1_group_k6.jsonl" \
    --model "qwen7b-e1" \
    --k_rollouts "$K_ROLLOUTS" \
    --limit "$RL_COUNT" \
    --temperature 0.8 \
    --max_workers 32
  stop_vllm

  "$PY" scripts/rl_finagent/build_step_dpo_dataset.py \
    --mode step_rpo \
    --infile "$RUN_DIR/rollouts/e1_group_k6.jsonl" \
    --outfile "$RUN_DIR/step_rpo_pairs.jsonl" \
    --max_pairs_per_prompt 3
fi

E2_MERGED="$DATA_DISK/models/qwen7b_${PROFILE}_e2_step_rpo_merged"
if [ ! -f "$E2_MERGED/config.json" ]; then
  echo "=== [Stage 4b] Training E2 Process-Verified Step-RPO ==="
  stop_vllm
  "$PY" scripts/rl_finagent/train_post_training.py \
    --stage step_rpo \
    --model_path "$E1_MERGED" \
    --train_file "$RUN_DIR/step_rpo_pairs.jsonl" \
    --output_dir "$RUN_DIR/e2_step_rpo" \
    --epochs 1 \
    --lr 8e-6 \
    --beta 0.2 \
    --nll_alpha 0.2 \
    --lora_r 16 \
    --lora_alpha 32 \
    --grad_accum 8
  "$PY" scripts/rl_finagent/merge_lora.py \
    --base_model "$E1_MERGED" \
    --adapter_dir "$RUN_DIR/e2_step_rpo/adapter" \
    --output_dir "$E2_MERGED"
  FREE_GB="$(df -BG "$DATA_DISK" | awk 'NR==2 {gsub("G","",$4); print $4+0}')"
  if [ "${FREE_GB:-100}" -lt 20 ] && [ -d "$E1_MERGED" ]; then
    echo "[disk_guard] Free disk ${FREE_GB}GB < 20GB -> removing intermediate $E1_MERGED (E1 adapter & E2 merged kept)"
    rm -rf "$E1_MERGED"
  fi
fi

if [ ! -f "$RUN_DIR/eval/e2_docfinqa_test.jsonl.summary.json" ]; then
  echo "=== [Stage 4c] Evaluating E2 Step-RPO Model ==="
  start_vllm "$E2_MERGED" "Mint-Cu"
  "$PY" scripts/rl_finagent/sample_rollouts_async.py \
    --bench docfinqa \
    --infile "$DATA_DIR/test.jsonl" \
    --outfile "$RUN_DIR/eval/e2_docfinqa_test.jsonl" \
    --model "Mint-Cu" \
    --temperature 0.0 \
    --max_workers 24
  if [ -f "$DATA_DIR/financebench_150.jsonl" ]; then
    "$PY" scripts/rl_finagent/sample_rollouts_async.py \
      --bench financebench \
      --infile "$DATA_DIR/financebench_150.jsonl" \
      --outfile "$RUN_DIR/eval/e2_financebench_150.jsonl" \
      --model "Mint-Cu" \
      --temperature 0.0 \
      --limit "$FB_LIMIT" \
      --max_workers 24
  fi
  stop_vllm
fi

# ==============================================================================
# Stage 5: Summarize E0 / E1 / E2 Table & Package Artifacts for Mac Download
# ==============================================================================
"$PY" scripts/rl_finagent/summarize_results.py --runs_dir "$RUN_DIR"
cp -f "$RUN_DIR/sft_turns.stats.json" "$RUN_DIR/report/" 2>/dev/null || true
cp -f "$RUN_DIR/step_rpo_pairs.stats.json" "$RUN_DIR/report/" 2>/dev/null || true

EXPORT_TAR="$DATA_DISK/finagent_7b_results_and_adapters.tar.gz"
tar -czf "$EXPORT_TAR" \
  -C "$RUN_DIR" \
  report eval e1_sft/adapter e1_sft/training_log.json e2_step_rpo/adapter e2_step_rpo/training_log.json step_rpo_pairs.stats.json
ls -lh "$EXPORT_TAR"
echo "=================================================================="
echo "全流程训练与评测完成！"
echo "汇总报告：$RUN_DIR/report/summary.md"
echo "回传 Mac 压缩包：$EXPORT_TAR"
echo "最终合并模型目录：$E2_MERGED"
echo "=================================================================="
