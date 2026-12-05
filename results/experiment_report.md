# finagent-rl: Full-Scale Experimental Report (N = 1,072)

## 1. Executive Summary

We post-train `Qwen2.5-7B-Instruct` on long-context SEC financial filing reasoning using a two-stage multi-turn agentic pipeline (**Episode LoRA SFT -> Process-Verified Step-RPO**) on a single NVIDIA A100-40GB GPU.

Evaluated on the **complete unmodified official test sets** of **DocFinQA (N = 922)** and **FinanceBench (N = 150, out-of-distribution)** — 1,072 test tasks in total:

- **DocFinQA Official Accuracy (N = 922)** rises from **11.28% (E0 Base)** and **10.09% (E1 Episode LoRA SFT)** to **40.46% (E2 Process-Verified Step-RPO)** (+29.18 pp over Base, +30.37 pp over SFT, **3.59x** Base accuracy).
- **Process-Verified Accuracy** (exact numerical match AND local SEC filing retrieval AND calculator grounding AND natural `final_answer` termination) rises from **11.06% (E0)** and **9.98% (E1)** to **40.35% (E2)** (+29.29 pp). Over **99.7%** (`372/373`) of E2's correct answers are fully process-verified.
- **Execution Reliability & Latency**: Natural termination jumps from **28.63% -> 91.54%** (+62.91 pp), calculator adoption jumps from **47.72% -> 92.52%**, and average action steps drop from **9.17 -> 3.75 (-59.1%)** with zero tool-call bloat (`2.01` avg tool calls/task).
- **OOD Retention (FinanceBench-150, 150/150 graded by `deepseek-chat`)**: Improves from **44.00% (E0)** to **46.67% (E1)** and holds at **46.00% (E2)** (+2.00 pp over Base), while native `final_answer` termination jumps from **43.33% -> 99.33%**, confirming zero catastrophic forgetting.

---

## 2. Complete Quantitative Results

### 2.1 Primary Benchmark Table

| Stage | DocFinQA N | DocFinQA Acc (%) | Strict Natural Acc (%) | Process-Verified (%) | Calc Grounded (%) | Used Calc (%) | Natural Final (%) | Real Tool Err (%) | Avg Steps | Avg Tool Calls | FinanceBench-150 Acc (%) | FB Avg Judge Score | FB Natural Final (%) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **E0: Base Qwen2.5-7B-Instruct** | 922 | 11.28 (104) | 11.28 (104) | 11.06 (102) | 81.89 | 47.72 | 28.63 | 3.25* | 9.17 | 2.07 | 44.00 (66/150) | 0.4867 | 43.33 |
| **E1: Episode LoRA SFT** | 922 | 10.09 (93) | 10.09 (93) | 9.98 (92) | 80.15 | 21.58 | 21.58 | 3.15 | 9.25 | 2.00 | **46.67** (70/150) | **0.5067** | **99.33** |
| **E2: Process-Verified Step-RPO** | 922 | **40.46 (373)** | **40.46 (373)** | **40.35 (372)** | **97.18** | **92.52** | **91.54** | **2.82** | **3.75** | 2.01 | 46.00 (69/150) | 0.5033 | **99.33** |

> **Measurement Integrity Note (\*)**:
> 1. **Zero fallback asymmetry**: Across all three stages (`E0`, `E1`, `E2`), `DocFinQA Acc` equals `Strict Natural Acc` (`104/104`, `93/93`, `373/373`). Not a single `terminal_fallback` episode produced a correct answer in E1 (0/710) or E2 (0/78), ensuring 100% apples-to-apples fairness between E0, E1, and E2.
> 2. **Tool error accounting**: On E0 DocFinQA, `summary.csv` reports raw `docfinqa_tool_err_pct = 71.80%` because `vllm 0.6.3.post1` rejected `tool_choice="required"` on E0's post-step-10 `terminal_summary` fallback call (652 episodes). Excluding that fallback HTTP 400 error, actual in-trajectory tool execution error episodes are **3.25% (E0) -> 3.15% (E1) -> 2.82% (E2)**, reported as `Real Tool Err (%)` above.

### 2.2 Stage-by-Stage Data & Training Diagnostics

| Pipeline Stage | Details & Primary Log Metrics | Hardware Cost (1x A100-40G) |
| --- | --- | --- |
| **Stage 0: Filing-Disjoint Split** | Train split partitioned with zero filing overlap between SFT pool (800), RL pool (600), and official Test (922); FinanceBench-150 loaded unmodified. | < 1 min |
| **Stage 2: Teacher Rollouts & Filtering** | `deepseek-chat` with `tool_choice="required"` (zero empty turns): `800` episodes -> `249` process-verified -> `247` kept (`dropped_empty_action=0`, `dropped_no_final=0`, `dropped_error_obs=2`) -> **`1,056` clean SFT turns** (`247` valid `final_answer` turns). | ~25 min (API) |
| **Stage 3: E1 Episode LoRA SFT** | LoRA `r=16, alpha=32` on all 7 attention+MLP linear projections, completion-only hidden-state slicing, `2` epochs, `lr=3e-5`, `grad_accum=8`, `264` updates. `nll_loss`: `0.742 -> 0.0233`. Peak VRAM: **`23.33 GB`**. | `5,289s` (~1.47 h) |
| **Stage 4a: On-Policy Group Rollouts** | `E1` sampled at `T=0.8`, `K=4` on `600` RL prompts (`2,400` episodes). Matched-prefix mining found `226/600` mixed-outcome prompts (`37.67%` effective group ratio) yielding **`665` Step-RPO preference pairs** (`658` at divergence action index `0`, `7` at index `1`). | ~1.5 h |
| **Stage 4b: E2 Process-Verified Step-RPO** | Objective `L = L_DPO(beta=0.2) + 0.2 * L_NLL(chosen)` with length-normalized completion log-probs and reference-free `disable_adapter()` precomputation. `1` epoch, `lr=8e-6`, `grad_accum=8`, `84` updates. `rpo_loss`: `0.8375 -> 0.7313`; `reward_margin`: `0.0 -> +0.0184`; `pair_acc`: `0.0% -> 100.0%`. Peak VRAM: **`21.15 GB`**. | `1,691s` (~28 min) |

---

## 3. Why SFT Alone Failed on Multi-Turn Execution & Why Step-RPO Unlocked +30.37 pp

A striking finding of this study is the non-monotonic `E0 -> E1 -> E2` trajectory (`11.28% -> 10.09% -> 40.46%`):

1. **What E1 SFT succeeded at**: On single-turn OOD `FinanceBench-150`, E1 boosted native `final_answer` reliability from `43.33% -> 99.33%` and accuracy from `44.00% -> 46.67%`. On DocFinQA, `filing_reader` usage reached `100.0%`.
2. **Where off-policy E1 SFT broke down**: Trained for 2 epochs to `nll_loss = 0.0233` on only 247 teacher episodes, E1 exhibited classic **multi-turn exposure bias and `<tool_call>` token degeneration** whenever an initial retrieval returned unfamiliar table chunks (see Case Studies below). Consequently, `Used Calculator` fell from `47.72% -> 21.58%` and `Natural Final` fell to `21.58%`.
3. **How on-policy Step-RPO cured it in 28 minutes (84 updates)**:
   - Sampling `K=4` rollouts directly from `E1` exposed `E1`'s exact failure modes on its own prefix distribution.
   - Pairing `process_verified` winning step-0 / step-1 actions against `E1`'s degenerate or wrong-query actions (`658/665` pairs at step 0) directly penalized `<tool_call>` collapse and rewarded targeted filing queries + calculator handoff.
   - The `0.2 * NLL(chosen)` RPO anchor prevented likelihood displacement and preserved valid Hermes `<tool_call>` JSON syntax (`2.82%` real tool error rate).

---

## 4. Qualitative Case Studies (E0 & E1 Failure -> E2 Process-Verified Success)

All three examples below are taken verbatim from `eval/e{0,1,2}_docfinqa_test.jsonl` (186 total financial calculation tasks where both E0 and E1 failed while E2 passed full process verification):

### Case 1 (`docfinqa_test_00023`): Segment Revenue Share Calculation
- **Question**: *In 2015 what was the percent of the total operating revenues associated with agriculture products?*
- **Gold Answer**: `16.4%`
- **E0 (Base)**: Timed out after 10 steps (`""`, `natural_final=False`).
- **E1 (LoRA SFT)**: Collapsed into repeated `<tool_call>` degeneration (`natural_final=False`).
- **E2 (Step-RPO)**:
  1. `filing_reader_search_filing(query="operating revenues agriculture products 2015", top_k=6)`
  2. `calculator(expression="3581/21813*100", precision=2)` -> `16.42`
  3. `final_answer(answer="16.42%")` (**Correct + Process-Verified**)

### Case 2 (`docfinqa_test_00032`): Equity Compensation Valuation with Unit Scaling
- **Question**: *What is the total value of securities issued and approved by security holders (in millions)?*
- **Gold Answer**: `31.3`
- **E0 (Base)**: Timed out after 10 steps (`""`).
- **E1 (LoRA SFT)**: Degenerated into repeated `<tool_call>` tokens.
- **E2 (Step-RPO)**:
  1. `filing_reader_search_filing(query="securities issued and approved by security holders total value millions", top_k=6)`
  2. `calculator(expression="766801 * 40.85 / 1000000")` -> `31.32382085`
  3. `final_answer(answer="$31.32 million")` (**Correct + Process-Verified**)

### Case 3 (`docfinqa_test_00031`): Balance-Sheet Obligation Ratio
- **Question**: *What percent of total contractual obligations is categorized as long term debt?*
- **Gold Answer**: `45.10%`
- **E0 (Base)**: Timed out after 10 steps (`""`).
- **E1 (LoRA SFT)**: Degenerated into repeated `<tool_call>` tokens.
- **E2 (Step-RPO)**:
  1. `filing_reader_search_filing(query="contractual obligations long-term debt total", top_k=6)`
  2. `calculator(expression="460.1/1020.1*100", precision=2)` -> `45.10`
  3. `final_answer(answer="45.1%")` (**Correct + Process-Verified**)

---

## 5. Limitations & Future Work

1. **Cross-Language & Tool-Schema Specialization**: Because E1 SFT converged to low loss (`0.0233`) exclusively on English SEC filings with the 2-tool `docfinqa.yaml` schema (`filing_reader`, `calculator`), prompting E2 in Chinese with a 5-tool schema during live workbench testing triggered token repetition. Mixing 10%–20% general bilingual chat and multi-tool replay data into Stage 3 SFT and using 1 epoch (or lower LR) before Step-RPO is a direct next step to retain bilingual general-tool fluency.
2. **Iterative Online Step-RPO**: Running a second on-policy sampling + Step-RPO round from `E2` (with deeper `read_chunks` multi-hop supervision) is expected to push DocFinQA accuracy further beyond 50% on 7B models.
