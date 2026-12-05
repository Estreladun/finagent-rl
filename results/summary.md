# FIRE-Agent Qwen2.5-7B Multi-Turn SFT + Process-Verified Step-RPO Results

| Stage | DocFinQA N | DocFinQA Acc (%) | Process-Verified (%) | Calc Grounded (%) | Natural Final (%) | Tool Err (%) | Avg Tool Calls | FB Judged | FinanceBench-150 Acc (%) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| E0_Base_Qwen2.5-7B | 922 | 11.28 | 11.06 | 81.89 | 28.63 | 71.8 | 2.07 | 150/150 | 44.0 |
| E1_Episode_LoRA_SFT | 922 | 10.09 | 9.98 | 80.15 | 21.58 | 3.25 | 2.0 | 150/150 | 46.67 |
| E2_Process_Step_RPO | 922 | 40.46 | 40.35 | 97.18 | 91.54 | 2.82 | 2.01 | 150/150 | 46.0 |
