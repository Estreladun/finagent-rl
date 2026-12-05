#!/usr/bin/env python3
"""Concurrent multi-turn rollout & evaluation runner for FIRE Agent on DocFinQA / FinanceBench.

Supports:
- K=1 deterministic greedy evaluation (temperature=0.0) for E0 / E1 / E2 benchmarks.
- K>1 stochastic group rollout sampling (e.g. K=6, temperature=0.8) for Step-RPO pair mining.
- Automatic crash-safe resume by `(sample_id, rollout_idx)`.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import replace
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

BACKEND_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = BACKEND_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from fire_agent.benchmark_config import (  # noqa: E402
    agent_settings_from_config,
    load_benchmark_config,
    prompt_settings_from_config,
    tool_settings_from_config,
    tools_from_config,
)
from fire_agent.benchmarks import RUNNER_REGISTRY  # noqa: E402
from fire_agent.config import ModelSettings, load_fire_agent_env  # noqa: E402
from fire_agent.evaluators import get_evaluator  # noqa: E402
from fire_agent.llm import OpenAICompatibleChatModel  # noqa: E402
from fire_agent.runtime import FIREAgent  # noqa: E402
from fire_agent.schemas import AgentConfig  # noqa: E402
from fire_agent.tool_families import build_default_tool_registry  # noqa: E402


def _load_done_keys(outfile: Path) -> Set[Tuple[int, int]]:
    done: Set[Tuple[int, int]] = set()
    if not outfile.exists():
        return done
    with outfile.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
                t_idx = int(row["task_index"])
                r_idx = int(row.get("rollout_idx", 0))
                if row.get("status") in {"success", "max_steps", "empty_final_answer", "protocol_no_answer"}:
                    done.add((t_idx, r_idx))
            except Exception:
                continue
    return done


def _build_agent_factory(
    *,
    bench_config_path: Path,
    model_name: str,
    base_url: str,
    api_key: str,
    temperature: float,
    max_tokens: int,
    max_steps_override: int | None,
):
    cfg_dict = load_benchmark_config(bench_config_path)
    agent_cfg = agent_settings_from_config(cfg_dict)
    prompt_cfg = prompt_settings_from_config(cfg_dict)
    enabled_tools = tools_from_config(cfg_dict)
    tool_settings = tool_settings_from_config(cfg_dict)

    def _factory() -> FIREAgent:
        settings = ModelSettings(
            model=model_name,
            api_key=api_key,
            base_url=base_url,
            timeout_seconds=120,
            max_tokens=max_tokens,
            temperature=temperature,
            thinking_enabled=None,
            extra_body={},
        )
        chat_model = OpenAICompatibleChatModel(settings)
        config = AgentConfig(
            max_steps=max_steps_override or int(agent_cfg.get("max_steps", 8)),
            max_tool_calls_per_round=int(agent_cfg.get("max_tool_calls_per_round", 2)),
            model_name=model_name,
            allow_paid_tools=False,
            tool_timeout_seconds=int(agent_cfg.get("tool_timeout_seconds", 30)),
            context_compression_mode="deterministic",
            benchmark_system_prompt=str(prompt_cfg.get("system_constraints") or ""),
            benchmark_planning_prompt=str(prompt_cfg.get("planning_constraints") or ""),
            tool_prompt_constraints=dict(prompt_cfg.get("tool_constraints") or {}),
        )
        registry = build_default_tool_registry(enabled_tools=enabled_tools, tool_settings=tool_settings)
        return FIREAgent(model=chat_model, auxiliary_model=None, config=config, tools=registry)

    return _factory


def main() -> None:
    parser = argparse.ArgumentParser(description="Run concurrent multi-turn rollouts or evaluation.")
    parser.add_argument("--bench", default="docfinqa", choices=["docfinqa", "financebench"])
    parser.add_argument("--bench_config", default=None)
    parser.add_argument("--infile", required=True)
    parser.add_argument("--outfile", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--base_url", default="http://127.0.0.1:8001/v1")
    parser.add_argument("--api_key", default="EMPTY")
    parser.add_argument("--k_rollouts", type=int, default=1)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max_tokens", type=int, default=1536)
    parser.add_argument("--max_steps", type=int, default=None)
    parser.add_argument("--max_workers", type=int, default=24)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--resume", action="store_true", default=True)
    args = parser.parse_args()

    load_fire_agent_env()
    os.environ["FIRE_AGENT_CONTEXT_COMPRESSION_MODE"] = "deterministic"
    if args.bench == "financebench":
        # Ensure FinanceBench LLM-as-judge is always configured and pre-warmed (no silent score=None)
        if not os.getenv("FIRE_AGENT_FINANCEBENCH_JUDGE_API_KEY") and not os.getenv("FIRE_AGENT_JUDGE_API_KEY"):
            ds_key = os.getenv("DEEPSEEK_API_KEY", "").strip()
            if ds_key:
                os.environ["FIRE_AGENT_FINANCEBENCH_JUDGE_MODEL"] = os.getenv("DEEPSEEK_MODEL", "deepseek-chat")
                os.environ["FIRE_AGENT_FINANCEBENCH_JUDGE_BASE_URL"] = os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com")
                os.environ["FIRE_AGENT_FINANCEBENCH_JUDGE_API_KEY"] = ds_key
            else:
                os.environ["FIRE_AGENT_FINANCEBENCH_JUDGE_MODEL"] = args.model
                os.environ["FIRE_AGENT_FINANCEBENCH_JUDGE_BASE_URL"] = args.base_url
                os.environ["FIRE_AGENT_FINANCEBENCH_JUDGE_API_KEY"] = args.api_key or "EMPTY"
        os.environ.setdefault("FIRE_AGENT_FINANCEBENCH_JUDGE_TEMPERATURE", "0")
        os.environ.setdefault("FIRE_AGENT_FINANCEBENCH_JUDGE_MAX_TOKENS", "512")

    bench_cfg_path = (
        Path(args.bench_config)
        if args.bench_config
        else BACKEND_ROOT / "configs" / "qa" / f"{args.bench}.yaml"
    )
    infile = Path(args.infile).expanduser().resolve()
    outfile = Path(args.outfile).expanduser().resolve()
    outfile.parent.mkdir(parents=True, exist_ok=True)

    runner_cls = RUNNER_REGISTRY[args.bench]
    dummy_runner = runner_cls(infile, outfile, agent=None)  # type: ignore[arg-type]
    records = dummy_runner.load_records()
    if args.limit > 0:
        records = records[: args.limit]

    evaluator = get_evaluator(dummy_runner.evaluator)
    if args.bench == "financebench" and hasattr(evaluator, "_ensure_model"):
        # Pre-warm judge model on main thread to avoid multi-thread initialization race
        judge_model = evaluator._ensure_model()
        judge_name = os.getenv("FIRE_AGENT_FINANCEBENCH_JUDGE_MODEL") or os.getenv("FIRE_AGENT_JUDGE_MODEL")
        if judge_model is None:
            raise RuntimeError(
                "FinanceBench judge model failed to initialize! Set FIRE_AGENT_FINANCEBENCH_JUDGE_* or DEEPSEEK_API_KEY."
            )
        print(f"[sample_rollouts] FinanceBench judge initialized: model={judge_name}", flush=True)
    factory = _build_agent_factory(
        bench_config_path=bench_cfg_path,
        model_name=args.model,
        base_url=args.base_url,
        api_key=args.api_key,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        max_steps_override=args.max_steps,
    )

    done_keys = _load_done_keys(outfile) if args.resume else set()
    jobs: List[Tuple[int, int, Dict[str, Any]]] = []
    for t_idx, rec in enumerate(records):
        for r_idx in range(args.k_rollouts):
            if (t_idx, r_idx) not in done_keys:
                jobs.append((t_idx, r_idx, rec))

    print(
        f"[sample_rollouts] bench={args.bench} records={len(records)} k={args.k_rollouts} "
        f"already_done={len(done_keys)} pending={len(jobs)} workers={args.max_workers} temp={args.temperature}",
        flush=True,
    )

    tls = threading.local()
    write_lock = threading.Lock()
    started = time.time()
    completed = 0
    correct_so_far = 0
    proc_verified_so_far = 0
    nat_final_so_far = 0
    judged_so_far = 0
    log_interval = 5 if len(jobs) <= 60 else (15 if len(jobs) <= 300 else 25)

    def _run_one(item: Tuple[int, int, Dict[str, Any]]) -> Dict[str, Any]:
        t_idx, r_idx, rec = item
        if not hasattr(tls, "agent"):
            tls.agent = factory()
            tls.runner = runner_cls(infile, outfile, agent=tls.agent)
        ctx = tls.runner.materialize_context(rec, t_idx)
        res = tls.agent.run(ctx)
        log = res.to_task_log()
        log["rollout_idx"] = r_idx
        log["sample_id"] = rec.get("sample_id") or f"{args.bench}_{t_idx:05d}"
        log["episode_id"] = f"{args.bench}/{t_idx}/r{r_idx}"
        log["score"] = evaluator.evaluate(log)
        return log

    if jobs:
        with outfile.open("a", encoding="utf-8") as handle:
            with ThreadPoolExecutor(max_workers=args.max_workers) as pool:
                futures = [pool.submit(_run_one, job) for job in jobs]
                for fut in as_completed(futures):
                    row = fut.result()
                    with write_lock:
                        handle.write(json.dumps(row, ensure_ascii=False) + "\n")
                        handle.flush()
                        completed += 1
                        sc = row.get("score") or {}
                        if sc.get("is_correct"):
                            correct_so_far += 1
                        if sc.get("process_verified"):
                            proc_verified_so_far += 1
                        if sc.get("score") is not None:
                            judged_so_far += 1
                        if ((row.get("stats") or {}).get("context") or {}).get("natural_final", row.get("status") == "success"):
                            nat_final_so_far += 1
                        if completed == 1 or completed % log_interval == 0 or completed == len(jobs):
                            elapsed = max(0.1, time.time() - started)
                            rate = completed / elapsed
                            eta_s = (len(jobs) - completed) / max(rate, 1e-6)
                            acc_pct = 100.0 * correct_so_far / completed
                            nat_pct = 100.0 * nat_final_so_far / completed
                            extra_str = (
                                f"proc={100.0 * proc_verified_so_far / completed:.1f}% nat={nat_pct:.1f}%"
                                if args.bench == "docfinqa"
                                else f"judged={judged_so_far}/{completed} nat={nat_pct:.1f}%"
                            )
                            print(
                                f"[sample_rollouts:{args.bench}] {completed}/{len(jobs)} ({100.0 * completed / len(jobs):.1f}%) "
                                f"acc={acc_pct:.2f}% {extra_str} speed={rate:.2f} ep/s elapsed={elapsed:.0f}s eta={eta_s:.0f}s",
                                flush=True,
                            )

    # Write deterministic summary file when k_rollouts == 1
    all_rows: List[Dict[str, Any]] = []
    with outfile.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                all_rows.append(json.loads(line))
    summary = dummy_runner.aggregate(all_rows)
    summary_path = outfile.with_suffix(outfile.suffix + ".summary.json")
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[sample_rollouts] summary saved to {summary_path}:\n{json.dumps(summary, indent=2, ensure_ascii=False)}")


if __name__ == "__main__":
    main()
