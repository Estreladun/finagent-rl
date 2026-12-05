from __future__ import annotations

import math
import re
from typing import Any, Dict, List, Optional, Tuple

from .common import JsonRow, normalize_text
from .core import BaseEvaluator, _bench_extra
from .new_benchmarks import _unwrap_runtime_final_answer, _visible_result_content

_NUM_RE = re.compile(r"[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?|\.\d+")
_PERCENT_HINT_RE = re.compile(r"(?:\bpercent(?:age)?\b|\brate\b|\bmargin\b|\bgrowth\b|\bchange\b|\bratio\b|\breturn\b|%)", re.I)
_PROGRAM_OP_RE = re.compile(r"\b(?:add|subtract|multiply|divide|exp|greater|table_sum|table_average|table_max|table_min)\s*\(")


def parse_financial_number(raw: Any) -> Tuple[Optional[float], bool]:
    """Parse a single financial scalar and whether it carried an explicit % sign."""
    text = str(raw or "").strip()
    if not text:
        return None, False
    has_pct = "%" in text or "percent" in text.lower()
    accounting_neg = bool(re.fullmatch(r"\(\s*\$?\s*[\d,]+(?:\.\d+)?\s*%?\s*\)", text))
    cleaned = text.replace("$", "").replace("€", "").replace("£", "").replace("¥", "")
    matches = _NUM_RE.findall(cleaned)
    if not matches:
        return None, has_pct
    # Use the leading numeric atom when concise, or last atom after '=' if formula shown.
    target = matches[-1] if "=" in cleaned else matches[0]
    try:
        val = float(target.replace(",", ""))
    except ValueError:
        return None, has_pct
    if accounting_neg and val > 0:
        val = -val
    if not math.isfinite(val):
        return None, has_pct
    return val, has_pct


def numeric_equivalent(
    pred_val: float,
    pred_has_pct: bool,
    gold_val: float,
    gold_has_pct: bool,
    question: str = "",
    rel_tol: float = 0.015,
    abs_tol: float = 0.02,
) -> bool:
    """Compare financial scalars with standard 1.5% tolerance and %/decimal alignment."""
    def _close(a: float, b: float, custom_abs: float = abs_tol) -> bool:
        diff = abs(a - b)
        if diff <= custom_abs:
            return True
        denom = max(abs(b), 1e-6)
        return (diff / denom) <= rel_tol

    if _close(pred_val, gold_val, custom_abs=0.15 if gold_has_pct else abs_tol):
        return True

    # Align decimal (0.1428) vs percentage points (14.28%) when unambiguous.
    pct_context = gold_has_pct or pred_has_pct or bool(_PERCENT_HINT_RE.search(question))
    if pct_context:
        if gold_has_pct and not pred_has_pct and abs(pred_val) <= 2.5 and abs(gold_val) > 1.0:
            if _close(pred_val * 100.0, gold_val, custom_abs=0.15):
                return True
        if not gold_has_pct and pred_has_pct and abs(gold_val) <= 2.5:
            if _close(pred_val / 100.0, gold_val, custom_abs=0.002):
                return True
        if not gold_has_pct and not pred_has_pct and abs(gold_val) <= 1.5 and abs(pred_val) > 1.5:
            if _close(pred_val / 100.0, gold_val, custom_abs=0.002):
                return True
    return False


def _extract_calc_results_from_trajectory(trajectory: Any) -> List[float]:
    results: List[float] = []
    if not isinstance(trajectory, list):
        return results
    raw_re = re.compile(r"raw:\s*([-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)")
    for step in trajectory:
        if not isinstance(step, dict):
            continue
        calls = step.get("tool_calls") or []
        has_calc = any(
            isinstance(c, dict) and "calculator" in str(c.get("name") or c.get("native_name") or "").lower()
            for c in calls
        )
        if not has_calc:
            continue
        obs = str(step.get("obs") or "")
        for m in raw_re.finditer(obs):
            try:
                val = float(m.group(1))
                if math.isfinite(val):
                    results.append(val)
            except ValueError:
                continue
    return results


def _trajectory_stats(trajectory: Any) -> Dict[str, Any]:
    used_reader = False
    used_calc = False
    error_steps = 0
    action_steps = 0
    if isinstance(trajectory, list):
        for step in trajectory:
            if not isinstance(step, dict) or step.get("name") != "action":
                continue
            action_steps += 1
            calls = step.get("tool_calls") or []
            for call in calls:
                if not isinstance(call, dict):
                    continue
                cname = str(call.get("name") or call.get("native_name") or "").lower()
                if "filing_reader" in cname or "reader" in cname:
                    used_reader = True
                if "calculator" in cname:
                    used_calc = True
            obs = str(step.get("obs") or "").lower()
            if (
                step.get("error")
                or "[policy." in obs
                or "status=error" in obs
                or "status=timeout" in obs
                or "status=blocked" in obs
                or '"status":"error"' in obs
                or "status: error" in obs
            ):
                error_steps += 1
    return {
        "action_steps": action_steps,
        "used_filing_reader": used_reader,
        "used_calculator": used_calc,
        "error_steps": error_steps,
    }


class DocFinQAEvaluator(BaseEvaluator):
    """Deterministic numeric + process-verification evaluator for DocFinQA."""

    name = "docfinqa_numeric_and_process"

    def evaluate(self, task_log: JsonRow) -> JsonRow:
        extra = _bench_extra(task_log)
        raw_gold = task_log.get("golden_answer")
        if raw_gold in (None, ""):
            raw_gold = extra.get("golden_answer") or extra.get("answer") or ""
        gold_str = str(raw_gold).strip()
        question = str(extra.get("question") or task_log.get("question") or "")
        program = str(extra.get("program") or "")

        visible = _visible_result_content(task_log)
        unwrapped = _unwrap_runtime_final_answer(visible) or visible
        pred_str = str(unwrapped or "").strip()

        traj = task_log.get("trajectory") or task_log.get("agent_trajectory") or []
        t_stats = _trajectory_stats(traj)
        calc_values = _extract_calc_results_from_trajectory(traj)
        requires_calc = bool(_PROGRAM_OP_RE.search(program)) if program else True

        norm_gold = normalize_text(gold_str)
        norm_pred = normalize_text(pred_str)

        is_correct = False
        match_mode = "mismatch"

        if norm_gold in {"yes", "no"}:
            pred_tokens = re.findall(r"\b(?:yes|no)\b", norm_pred)
            if pred_tokens and pred_tokens[0] == norm_gold:
                is_correct = True
                match_mode = "boolean_exact"
            requires_calc = False
        else:
            gold_val, gold_pct = parse_financial_number(gold_str)
            pred_val, pred_pct = parse_financial_number(pred_str)
            if gold_val is not None and pred_val is not None:
                if numeric_equivalent(pred_val, pred_pct, gold_val, gold_pct, question=question):
                    is_correct = True
                    match_mode = "numeric_tolerance"
            elif norm_gold and norm_gold == norm_pred:
                is_correct = True
                match_mode = "string_exact"

        calc_grounded = False
        if not requires_calc:
            calc_grounded = True
        elif calc_values:
            pred_val, pred_pct = parse_financial_number(pred_str)
            if pred_val is not None:
                for cv in calc_values:
                    if numeric_equivalent(cv, False, pred_val, pred_pct, question=question):
                        calc_grounded = True
                        break

        stats_ctx = ((task_log.get("stats") or {}).get("context") or {}) if isinstance(task_log.get("stats"), dict) else {}
        natural_final = bool(stats_ctx.get("natural_final", task_log.get("status") == "success"))
        process_verified = bool(is_correct and t_stats["used_filing_reader"] and calc_grounded and natural_final)

        reward = 0.0
        if is_correct:
            reward += 0.75
        if is_correct and calc_grounded:
            reward += 0.15
        elif t_stats["used_calculator"] and requires_calc:
            reward += 0.03
        if t_stats["used_filing_reader"]:
            reward += 0.05
        if natural_final and t_stats["error_steps"] == 0:
            reward += 0.05
        reward = round(min(1.0, max(0.0, reward - 0.02 * min(3, t_stats["error_steps"]))), 4)

        return {
            "evaluator": self.name,
            "judgement": "correct" if is_correct else "incorrect",
            "score": 1.0 if is_correct else 0.0,
            "is_correct": is_correct,
            "process_verified": process_verified,
            "composite_reward": reward,
            "match_mode": match_mode,
            "calc_grounded": calc_grounded,
            "requires_calc": requires_calc,
            "used_filing_reader": t_stats["used_filing_reader"],
            "used_calculator": t_stats["used_calculator"],
            "action_steps": t_stats["action_steps"],
            "error_steps": t_stats["error_steps"],
            "natural_final": natural_final,
            "golden_answer": gold_str,
            "extracted_prediction": pred_str[:200],
        }
