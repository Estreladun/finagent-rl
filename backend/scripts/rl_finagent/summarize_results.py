#!/usr/bin/env python3
"""Generate clean Markdown + CSV comparison tables across E0 (Base), E1 (Episode SFT), and E2 (Step-RPO)."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any, Dict, List


def _load_metrics(log_path: Path) -> Dict[str, Any]:
    rows: List[Dict[str, Any]] = []
    if not log_path.exists():
        return {}
    with log_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    if not rows:
        return {}
    n = len(rows)
    acc = sum(1 for r in rows if (r.get("score") or {}).get("is_correct")) / n
    proc = sum(1 for r in rows if (r.get("score") or {}).get("process_verified")) / n
    calc = sum(1 for r in rows if (r.get("score") or {}).get("calc_grounded")) / n
    nat = sum(1 for r in rows if ((r.get("stats") or {}).get("context") or {}).get("natural_final", r.get("status") == "success")) / n
    steps = sum(int((r.get("stats") or {}).get("tool_calls") or 0) for r in rows) / n
    err_rate = sum(1 for r in rows if int((r.get("score") or {}).get("error_steps") or 0) > 0) / n
    judged = sum(1 for r in rows if (r.get("score") or {}).get("score") is not None)
    return {
        "samples": n,
        "judged_samples": judged,
        "accuracy_pct": round(100.0 * acc, 2),
        "process_verified_pct": round(100.0 * proc, 2),
        "calc_grounded_pct": round(100.0 * calc, 2),
        "natural_final_pct": round(100.0 * nat, 2),
        "tool_error_episode_pct": round(100.0 * err_rate, 2),
        "avg_tool_calls": round(steps, 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize E0 / E1 / E2 evaluation results.")
    parser.add_argument("--runs_dir", default="runs/qwen7b_finagent_rl")
    args = parser.parse_args()

    root = Path(args.runs_dir).expanduser().resolve()
    stages = [
        ("E0_Base_Qwen2.5-7B", root / "eval" / "e0_docfinqa_test.jsonl", root / "eval" / "e0_financebench_150.jsonl"),
        ("E1_Episode_LoRA_SFT", root / "eval" / "e1_docfinqa_test.jsonl", root / "eval" / "e1_financebench_150.jsonl"),
        ("E2_Process_Step_RPO", root / "eval" / "e2_docfinqa_test.jsonl", root / "eval" / "e2_financebench_150.jsonl"),
    ]

    records: List[Dict[str, Any]] = []
    for name, df_path, fb_path in stages:
        df_m = _load_metrics(df_path)
        fb_m = _load_metrics(fb_path)
        if not df_m and not fb_m:
            continue
        records.append(
            {
                "stage": name,
                "docfinqa_n": df_m.get("samples", 0),
                "docfinqa_acc_pct": df_m.get("accuracy_pct", "-"),
                "docfinqa_process_verified_pct": df_m.get("process_verified_pct", "-"),
                "docfinqa_calc_grounded_pct": df_m.get("calc_grounded_pct", "-"),
                "docfinqa_natural_final_pct": df_m.get("natural_final_pct", "-"),
                "docfinqa_tool_err_pct": df_m.get("tool_error_episode_pct", "-"),
                "docfinqa_avg_tool_calls": df_m.get("avg_tool_calls", "-"),
                "financebench_judged": f"{fb_m.get('judged_samples', 0)}/{fb_m.get('samples', 0)}" if fb_m else "-",
                "financebench_150_acc_pct": fb_m.get("accuracy_pct", "-"),
            }
        )

    report_dir = root / "report"
    report_dir.mkdir(parents=True, exist_ok=True)
    csv_path = report_dir / "summary.csv"
    md_path = report_dir / "summary.md"

    if records:
        fieldnames = list(records[0].keys())
        with csv_path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(records)

        md_lines = [
            "# FIRE-Agent Qwen2.5-7B Multi-Turn SFT + Process-Verified Step-RPO Results",
            "",
            "| Stage | DocFinQA N | DocFinQA Acc (%) | Process-Verified (%) | Calc Grounded (%) | Natural Final (%) | Tool Err (%) | Avg Tool Calls | FB Judged | FinanceBench-150 Acc (%) |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for r in records:
            md_lines.append(
                f"| {r['stage']} | {r['docfinqa_n']} | {r['docfinqa_acc_pct']} | {r['docfinqa_process_verified_pct']} | "
                f"{r['docfinqa_calc_grounded_pct']} | {r['docfinqa_natural_final_pct']} | "
                f"{r['docfinqa_tool_err_pct']} | {r['docfinqa_avg_tool_calls']} | "
                f"{r['financebench_judged']} | {r['financebench_150_acc_pct']} |"
            )
        md_text = "\n".join(md_lines) + "\n"
        md_path.write_text(md_text, encoding="utf-8")
        print(md_text)
        print(f"[summarize_results] saved {csv_path} and {md_path}")


if __name__ == "__main__":
    main()
