# FinAgent-RL: Multi-Turn Process-Verified Step-RPO for 7B Financial Agents

**Single-GPU (1x A100-40GB) Agentic Post-Training of `Qwen2.5-7B-Instruct` on Long-Context SEC Filing Numerical Reasoning.**

On the **complete official DocFinQA test set (N = 922)** and **out-of-distribution FinanceBench (N = 150)** — **1,072 test tasks in total** — our two-stage **Episode LoRA SFT + Process-Verified Step-RPO** pipeline boosts `Qwen2.5-7B-Instruct` DocFinQA accuracy from **11.28% -> 40.46% (+29.18 pp, 3.59x)**, lifts **Process-Verified Accuracy** from **11.06% -> 40.35% (+29.29 pp)**, cuts average execution steps by **59.1%** (`9.17 -> 3.75`), and improves OOD FinanceBench-150 accuracy from **44.00% -> 46.00%** with zero catastrophic forgetting.

---

## Key Results (N = 1,072 Full Official Benchmarks)

| Stage | DocFinQA Acc (N=922) | Process-Verified (%) | Calc Grounded (%) | Used Calc (%) | Natural Final (%) | Real Tool Err (%) | Avg Steps | FinanceBench-150 OOD (%) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **E0: Base Qwen2.5-7B-Instruct** | 11.28% | 11.06% | 81.89% | 47.72% | 28.63% | 3.25% | 9.17 | 44.00% |
| **E1: Episode LoRA SFT** (247 verified ep) | 10.09% | 9.98% | 80.15% | 21.58% | 21.58% | 3.15% | 9.25 | **46.67%** |
| **E2: Process-Verified Step-RPO** (665 pairs) | **40.46%** | **40.35%** | **97.18%** | **92.52%** | **91.54%** | **2.82%** | **3.75** | 46.00% |
| **Gain (E2 vs E0 Base)** | **+29.18 pp** | **+29.29 pp** | **+15.29 pp** | **+44.80 pp** | **+62.91 pp** | **-0.43 pp** | **-59.1%** | **+2.00 pp** |

> Full metrics, fairness checks (0 fallback wins across all 3 stages), and 186 error-to-verified case studies are documented in [`results/experiment_report.md`](results/experiment_report.md).

![Benchmark Comparison & Efficiency](docs/assets/benchmark_comparison.png)

---

## Why This Project Matters (Algorithmic & Systems Highlights)

1. **Diagnosing & Fixing Multi-Turn SFT Exposure Bias with On-Policy Step-RPO**:
   - Pure off-policy SFT (`E1`, 247 process-verified teacher episodes) dramatically improved single-turn tool protocol (`FinanceBench-150` natural finish jumped `43.33% -> 99.33%`), yet suffered multi-turn exposure bias and `<tool_call>` repetition collapse on long SEC filings (`DocFinQA Acc = 10.09%`).
   - Sampling `K=4` on-policy rollouts from `E1` on `600` filing-disjoint RL prompts mined **665 matched-prefix divergence pairs** (`658/665` right at step 0 initial retrieval), where a `process_verified` winning action is contrasted directly against `E1`'s own failing action.
   - Training **Process-Verified Step-RPO** (`L = L_DPO(beta=0.2) + 0.2 * L_NLL(chosen)`) for just **1 epoch (84 updates, 28 minutes on 1x A100-40GB)** cured `<tool_call>` collapse and lifted DocFinQA accuracy by **+30.37 pp** (`10.09% -> 40.46%`) while keeping `99.7%` (`372/373`) of correct answers fully process-verified.

2. **Deterministic Zero-LLM Financial Environment & Verifier**:
   - [`filing_reader.py`](backend/src/fire_agent/tool_layers/filing_reader.py): Local deterministic BM25 SEC filing search (`search_filing`) and contiguous table/footnote chunk reader (`read_chunks`), eliminating web latency and non-determinism during multi-turn RL rollouts.
   - [`evaluators/docfinqa.py`](backend/src/fire_agent/evaluators/docfinqa.py): Deterministic financial number parser (handling currency symbols, accounting negatives, percentage/decimal alignment, 1.5% tolerance) plus **Process Verification** (`is_correct` AND `used_filing_reader` AND `calc_grounded` AND `natural_final`).

3. **Single-GPU 40GB Memory Engineering (`< 24 GB` Peak VRAM on 12k Contexts)**:
   - [`train_post_training.py`](backend/scripts/rl_finagent/train_post_training.py): **Completion-only hidden-state slicing** slices transformer backbone hidden states to assistant completion positions *before* projecting through `lm_head`, cutting peak logit VRAM by >80% (E1 peak `23.33 GB`, E2 peak `21.15 GB`).
   - **Zero-Extra-VRAM Reference Log-Probs**: Precomputes exact E1 reference log-probabilities via PEFT `model.disable_adapter()` in `torch.no_grad()`, eliminating the need to keep a second 7B reference model in GPU memory.
   - **Qwen2.5 Native Tool-Call Alignment**: Normalizes OpenAI stringified `tool_calls[].function.arguments` into Python dicts prior to `tokenizer.apply_chat_template(..., tools=tools)` to prevent Jinja `tojson` double-escaping.

![Training Convergence Curves](docs/assets/training_curves.png)

---

## System Architecture

```mermaid
flowchart LR
    A["DocFinQA Filing-Disjoint Split\n(SFT 800 | RL 600 | Test 922)"] --> B["Stage 2: Teacher Sampling\n(tool_choice=required -> 247 Verified Ep / 1,056 Turns)"]
    B --> C["Stage 3 (E1): Episode LoRA SFT\n(Completion-Only Slicing, 23.3GB VRAM)"]
    C --> D["Stage 4a: On-Policy K=4 Rollouts\n(2,400 Episodes -> 665 Matched-Prefix Pairs)"]
    D --> E["Stage 4b (E2): Process-Verified Step-RPO\n(DPO beta=0.2 + 0.2 NLL, disable_adapter ref, 21.2GB VRAM)"]
    E --> F["Stage 4c: Full Evaluation\n(DocFinQA-922 + FinanceBench-150 OOD)"]
    E --> G["Live Web Workbench Demo\n(vLLM + Bridge + Evidence Ledger UI)"]
```

---

## Live E2 Workbench Demo

Running our merged `E2` Qwen2.5-7B Step-RPO checkpoint locally on vLLM behind the interactive financial research workbench (5 seconds end-to-end: structured planning -> `filing_reader` search across a 305-chunk SEC filing -> `calculator(455/7)` -> exact answer `65` with 2 audited evidence entries):

| SEC Filing Query | Live E2 Process-Verified Trajectory & Answer |
| :---: | :---: |
| ![Query](docs/assets/demo_query_sec_filing.jpg) | ![Verified Trace](docs/assets/demo_e2_verified_trace.jpg) |

---

## Repository Structure

```text
finagent-rl/
├── backend/
│   ├── configs/qa/
│   │   ├── docfinqa.yaml                  # Multi-turn SEC filing QA config (filing_reader + calculator)
│   │   ├── demo_docfinqa_bridge.yaml      # Bridge-compatible config for live E2 Web Workbench
│   │   └── financebench.yaml              # OOD FinanceBench-150 evidence-provided QA config
│   ├── src/fire_agent/
│   │   ├── tool_layers/filing_reader.py   # Deterministic local BM25 SEC filing search & chunk reader
│   │   ├── benchmarks/docfinqa.py         # DocFinQA runner & filing materializer
│   │   ├── evaluators/docfinqa.py         # Numeric tolerance + process-verification evaluator
│   │   ├── runtime.py                     # Multi-turn ReAct runtime & tool_choice compatibility
│   │   └── llm.py                         # OpenAI-compatible client (vLLM & DeepSeek API)
│   ├── bridge/fire_agent_bridge.py        # SSE streaming bridge for Web Workbench
│   └── scripts/rl_finagent/
│       ├── prepare_docfinqa.py            # Filing-disjoint SFT/RL/Val/Test split builder
│       ├── sample_rollouts_async.py       # Concurrent crash-safe rollout & eval runner
│       ├── build_step_dpo_dataset.py      # Qwen2.5 tool-call normalizer & Step-RPO pair miner
│       ├── train_post_training.py         # Completion-sliced LoRA SFT & Step-RPO trainer
│       ├── merge_lora.py                  # LoRA-to-base merger for vLLM serving
│       ├── summarize_results.py           # E0 / E1 / E2 Markdown & CSV aggregator
│       ├── run_7b_pipeline.sh             # End-to-end stage-resumable 7B RL pipeline
│       └── start_cloud_demo.sh            # One-command vLLM + Bridge + Web UI launcher
├── results/
│   ├── experiment_report.md               # Detailed 1,072-task report, case studies & limitations
│   ├── summary.md / summary.csv           # Raw E0 / E1 / E2 benchmark comparison tables
│   ├── sft_turns.stats.json               # Stage 2 process-verification filtering stats
│   ├── step_rpo_pairs.stats.json          # Stage 4a divergence step & pair mining stats
│   ├── e1_sft_training_log.json           # Full 264-step E1 SFT training log
│   └── e2_step_rpo_training_log.json      # Full 84-step E2 Step-RPO training log
├── docs/assets/                           # Benchmark charts, training curves & live E2 Demo captures
└── app/                                   # Interactive Next/vinext financial research workbench UI
```

---

## Reproducing the Full Experiment (1x A100-40GB)

```bash
# 1. Setup isolated Python 3.11 environment via uv (vLLM + PEFT + FIRE Agent)
bash backend/scripts/rl_finagent/setup_uv_cloud.sh

# 2. Export teacher / FinanceBench-judge API key (DeepSeek) and launch balanced profile
export DEEPSEEK_API_KEY="your-deepseek-api-key"
PROFILE=balanced bash backend/scripts/rl_finagent/run_7b_pipeline.sh 2>&1 | tee pipeline_balanced.log

# 3. Launch live Web Workbench Demo with the trained E2 checkpoint
FIRE_AGENT_FINAL_TOOL_CHOICE=auto FIRE_AGENT_DISABLE_THINKING_FIELDS=1 \
bash backend/scripts/rl_finagent/start_cloud_demo.sh /path/to/qwen7b_balanced_e2_step_rpo_merged
```

> **Note on LoRA Checkpoints**: Trained `E1` and `E2` LoRA adapters (`~160 MB` each, exceeding GitHub's 100 MB single-file limit) are excluded from Git history via `.gitignore` and can be reproduced deterministically using the scripts above.

---

## Acknowledgements

The base financial agent runtime, SSE bridge, and interactive web workbench UI build upon the open-source **FIRE Agent / Mint Finance Agent** framework. Our contributions extend it with the deterministic `filing_reader` SEC tool layer, DocFinQA benchmark & process-verification evaluator, zero-empty-turn Qwen2.5 trajectory pipeline, single-GPU memory-efficient Episode SFT + Process-Verified Step-RPO post-training stack, and full 1,072-task empirical evaluation.
