#!/usr/bin/env python3
"""Build Qwen2.5-aligned SFT turn rows and Process-Verified Step-RPO preference pairs.

Crucial correctness fixes built in:
1. Normalizes OpenAI `tool_call["function"]["arguments"]` from JSON string -> Python dict so
   Qwen2.5's Jinja chat_template (`{{ tool_call.arguments | tojson }}`) NEVER double-escapes arguments!
2. Filters SFT episodes strictly by `process_verified=True` (answer exact + used filing_reader +
   calculator result grounds final answer + natural finish), blocking lucky teacher guesses.
3. Extracts matched-prefix Step-RPO pairs at the exact divergence turn `t*` between `process_verified`
   winning rollouts and failed rollouts on the same prompt, prioritizing clean calculator/query fixes.
"""

from __future__ import annotations

import argparse
import copy
import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple


def _parse_args_to_dict(raw_args: Any) -> Optional[Dict[str, Any]]:
    if raw_args is None:
        return {}
    if isinstance(raw_args, dict):
        return copy.deepcopy(raw_args)
    if isinstance(raw_args, str):
        text = raw_args.strip()
        if not text:
            return {}
        try:
            parsed = json.loads(text)
            return parsed if isinstance(parsed, dict) else None
        except Exception:
            return None
    return None


def normalize_qwen_message(msg: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Normalize a single chat message so Qwen2.5 Jinja template renders native tool_calls cleanly."""
    role = str(msg.get("role") or "").strip()
    if role not in {"system", "user", "assistant", "tool"}:
        return None
    content = msg.get("content")
    content_str = content if isinstance(content, str) else ("" if content is None else str(content))
    out: Dict[str, Any] = {"role": role, "content": content_str}

    if role == "tool":
        tc_id = str(msg.get("tool_call_id") or "").strip()
        if tc_id:
            out["tool_call_id"] = tc_id

    if role == "assistant":
        tcs = msg.get("tool_calls")
        if isinstance(tcs, list) and tcs:
            norm_calls: List[Dict[str, Any]] = []
            for idx, call in enumerate(tcs):
                if not isinstance(call, dict):
                    return None
                fn = call.get("function")
                if not isinstance(fn, dict):
                    return None
                name = str(fn.get("name") or "").strip()
                args_dict = _parse_args_to_dict(fn.get("arguments"))
                if not name or args_dict is None:
                    return None
                norm_calls.append(
                    {
                        "id": str(call.get("id") or f"call_{idx}"),
                        "type": "function",
                        "function": {"name": name, "arguments": args_dict},
                    }
                )
            out["tool_calls"] = norm_calls
    return out


def normalize_turn(turn: Dict[str, Any], default_tools: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    in_msgs = turn.get("input_messages")
    out_msg = turn.get("output_message")
    if not isinstance(in_msgs, list) or not in_msgs or not isinstance(out_msg, dict):
        return None
    norm_in: List[Dict[str, Any]] = []
    for m in in_msgs:
        nm = normalize_qwen_message(m)
        if nm is None:
            return None
        norm_in.append(nm)
    norm_out = normalize_qwen_message(out_msg)
    if norm_out is None:
        return None
    if not norm_out.get("content") and not norm_out.get("tool_calls"):
        return None
    tools = turn.get("tools") if isinstance(turn.get("tools"), list) else default_tools
    return {
        "type": str(turn.get("type") or "action"),
        "input_messages": norm_in,
        "output_message": norm_out,
        "tools": tools,
        "observations": turn.get("observations") or [],
        "include_in_sft": bool(turn.get("include_in_sft", True)),
    }


def _turn_has_error_obs(turn: Dict[str, Any]) -> bool:
    for obs in turn.get("observations") or []:
        if not isinstance(obs, dict):
            continue
        status = str(obs.get("status") or "").lower()
        content = str(obs.get("content") or "").lower()
        if (
            status in {"error", "timeout", "blocked"}
            or "[policy." in content
            or "status=error" in content
            or "invalid expression" in content
        ):
            return True
    return False


def _action_signature(out_msg: Dict[str, Any]) -> str:
    tcs = out_msg.get("tool_calls") or []
    if not tcs:
        return f"text:{str(out_msg.get('content') or '').strip()[:120]}"
    sigs = []
    for c in tcs:
        fn = c.get("function") or {}
        sigs.append(
            f"{fn.get('name')}:{json.dumps(fn.get('arguments') or {}, sort_keys=True, ensure_ascii=False)}"
        )
    return "|".join(sigs)


def _is_valid_final_turn(turn: Dict[str, Any]) -> bool:
    if turn.get("type") != "final":
        return False
    out_msg = turn.get("output_message") or {}
    tcs = out_msg.get("tool_calls") or []
    return any(
        isinstance(c, dict) and str((c.get("function") or {}).get("name") or "") == "final_answer"
        for c in tcs
    )


def _is_empty_action_turn(turn: Dict[str, Any]) -> bool:
    if turn.get("type") != "action":
        return False
    out_msg = turn.get("output_message") or {}
    tcs = out_msg.get("tool_calls") or []
    return len(tcs) == 0


def build_sft_dataset(infile: Path, outfile: Path) -> Dict[str, Any]:
    episodes_seen = 0
    episodes_process_verified = 0
    episodes_kept = 0
    turns_written = 0
    final_turns_written = 0
    dropped_unverified = 0
    dropped_error_obs = 0
    dropped_empty_action = 0
    dropped_no_final = 0
    outfile.parent.mkdir(parents=True, exist_ok=True)

    with infile.open("r", encoding="utf-8") as src, outfile.open("w", encoding="utf-8") as dst:
        for line in src:
            if not line.strip():
                continue
            row = json.loads(line)
            episodes_seen += 1
            score = row.get("score") or {}
            if score.get("process_verified"):
                episodes_process_verified += 1
            # Strictly require exact answer + natural final + verified tool/calc grounding
            if not (score.get("process_verified") and score.get("natural_final")):
                dropped_unverified += 1
                continue
            raw_turns = row.get("turns") or []
            default_tools = row.get("tools") or []
            clean_turns: List[Dict[str, Any]] = []
            valid_episode = True
            for t in raw_turns:
                if not t.get("include_in_sft", True):
                    continue
                if _turn_has_error_obs(t):
                    dropped_error_obs += 1
                    valid_episode = False
                    break
                nt = normalize_turn(t, default_tools)
                if nt is None:
                    valid_episode = False
                    break
                if _is_empty_action_turn(nt):
                    dropped_empty_action += 1
                    valid_episode = False
                    break
                clean_turns.append(nt)
            if not valid_episode:
                continue
            if len(clean_turns) < 2 or not _is_valid_final_turn(clean_turns[-1]):
                dropped_no_final += 1
                continue

            episodes_kept += 1
            ep_id = str(row.get("episode_id") or row.get("sample_id"))
            for step_idx, nt in enumerate(clean_turns):
                record = {
                    "episode_id": ep_id,
                    "sample_id": row.get("sample_id"),
                    "step_index": step_idx,
                    "turn_type": nt["type"],
                    "messages": nt["input_messages"],
                    "target": nt["output_message"],
                    "tools": nt["tools"],
                }
                dst.write(json.dumps(record, ensure_ascii=False) + "\n")
                turns_written += 1
                if nt["type"] == "final":
                    final_turns_written += 1

    stats = {
        "mode": "sft_export",
        "episodes_seen": episodes_seen,
        "episodes_process_verified": episodes_process_verified,
        "episodes_kept": episodes_kept,
        "turns_written": turns_written,
        "final_turns_written": final_turns_written,
        "dropped_unverified": dropped_unverified,
        "dropped_error_obs": dropped_error_obs,
        "dropped_empty_action": dropped_empty_action,
        "dropped_no_final": dropped_no_final,
    }
    stats_path = outfile.with_suffix(".stats.json")
    stats_path.write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[build_sft] {json.dumps(stats, indent=2)}", flush=True)
    return stats


def _find_divergence_pair(
    win_turns: List[Dict[str, Any]],
    lose_turns: List[Dict[str, Any]],
) -> Optional[Tuple[int, Dict[str, Any], Dict[str, Any]]]:
    """Locate the earliest action/final step where winning and losing trajectories diverge."""
    win_actions = [t for t in win_turns if t["type"] in {"action", "final"}]
    lose_actions = [t for t in lose_turns if t["type"] in {"action", "final"}]
    if not win_actions or not lose_actions:
        return None

    limit = min(len(win_actions), len(lose_actions))
    for idx in range(limit):
        w_t = win_actions[idx]
        l_t = lose_actions[idx]
        if _action_signature(w_t["output_message"]) != _action_signature(l_t["output_message"]):
            # Never choose an error-producing or empty no-tool action turn as chosen
            if _turn_has_error_obs(w_t) or _is_empty_action_turn(w_t):
                return None
            return idx, w_t, l_t
    return None


def build_step_rpo_pairs(
    infile: Path,
    outfile: Path,
    max_pairs_per_prompt: int = 3,
) -> Dict[str, Any]:
    by_task: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
    with infile.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                row = json.loads(line)
                by_task[int(row["task_index"])].append(row)

    prompts_total = len(by_task)
    prompts_mixed = 0
    pairs_written = 0
    div_step_hist: Dict[str, int] = defaultdict(int)
    loser_type_hist: Dict[str, int] = defaultdict(int)
    outfile.parent.mkdir(parents=True, exist_ok=True)

    with outfile.open("w", encoding="utf-8") as dst:
        for t_idx, rollouts in sorted(by_task.items()):
            winners = [
                r for r in rollouts
                if (r.get("score") or {}).get("process_verified")
                and (r.get("score") or {}).get("natural_final")
                and not any(_turn_has_error_obs(t) for t in (r.get("turns") or []))
            ]
            # Fallback to exact correct + natural final if strict process_verified had 0 hits
            if not winners:
                winners = [
                    r for r in rollouts
                    if (r.get("score") or {}).get("is_correct")
                    and (r.get("score") or {}).get("natural_final")
                    and not any(_turn_has_error_obs(t) for t in (r.get("turns") or []))
                ]
            # Losers include wrong answers AND non-process-verified / non-natural-final trajectories
            losers = [
                r for r in rollouts
                if not (r.get("score") or {}).get("is_correct")
                or not (r.get("score") or {}).get("natural_final")
                or not (r.get("score") or {}).get("process_verified")
            ]
            winner_ids = {id(w) for w in winners}
            losers = [r for r in losers if id(r) not in winner_ids]
            if not winners or not losers:
                continue

            prompts_mixed += 1
            # Sort winners by fewest steps (concise verified solver); losers by wrong-answer first, then lowest reward
            winners.sort(key=lambda r: (int((r.get("score") or {}).get("action_steps") or 99), -float((r.get("score") or {}).get("composite_reward") or 0)))
            losers.sort(
                key=lambda r: (
                    1 if (r.get("score") or {}).get("is_correct") else 0,
                    1 if (r.get("score") or {}).get("natural_final") else 0,
                    float((r.get("score") or {}).get("composite_reward") or 0.0),
                )
            )

            seen_sigs: set[Tuple[str, str]] = set()
            prompt_pairs = 0
            for w in winners:
                w_tools = w.get("tools") or []
                w_turns = [
                    nt for t in (w.get("turns") or [])
                    if t.get("include_in_sft", True) and (nt := normalize_turn(t, w_tools)) is not None
                ]
                if not w_turns or not _is_valid_final_turn(w_turns[-1]):
                    continue
                for l in losers:
                    if prompt_pairs >= max_pairs_per_prompt:
                        break
                    l_tools = l.get("tools") or w_tools
                    l_turns = [nt for t in (l.get("turns") or []) if (nt := normalize_turn(t, l_tools)) is not None]
                    found = _find_divergence_pair(w_turns, l_turns)
                    if found is None:
                        continue
                    div_idx, w_step, l_step = found
                    sig = (_action_signature(w_step["output_message"]), _action_signature(l_step["output_message"]))
                    if sig in seen_sigs:
                        continue
                    seen_sigs.add(sig)
                    l_score = l.get("score") or {}
                    loser_kind = (
                        "wrong_answer"
                        if not l_score.get("is_correct")
                        else ("non_natural_final" if not l_score.get("natural_final") else "unverified_process")
                    )
                    pair_row = {
                        "task_index": t_idx,
                        "sample_id": w.get("sample_id"),
                        "divergence_action_idx": div_idx,
                        "loser_kind": loser_kind,
                        "messages": w_step["input_messages"],
                        "tools": w_step["tools"],
                        "chosen": w_step["output_message"],
                        "rejected": l_step["output_message"],
                        "chosen_reward": (w.get("score") or {}).get("composite_reward", 1.0),
                        "rejected_reward": l_score.get("composite_reward", 0.0),
                    }
                    dst.write(json.dumps(pair_row, ensure_ascii=False) + "\n")
                    prompt_pairs += 1
                    pairs_written += 1
                    div_step_hist[str(div_idx)] += 1
                    loser_type_hist[loser_kind] += 1
                if prompt_pairs >= max_pairs_per_prompt:
                    break

    stats = {
        "mode": "step_rpo_pairs",
        "prompts_total": prompts_total,
        "prompts_with_mixed_outcomes": prompts_mixed,
        "effective_group_ratio": round(prompts_mixed / max(1, prompts_total), 4),
        "pairs_written": pairs_written,
        "divergence_step_histogram": dict(div_step_hist),
        "loser_kind_histogram": dict(loser_type_hist),
    }
    stats_path = outfile.with_suffix(".stats.json")
    stats_path.write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[build_step_rpo] {json.dumps(stats, indent=2)}", flush=True)
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Build SFT turns or Step-RPO pairs from rollout logs.")
    parser.add_argument("--mode", required=True, choices=["sft", "step_rpo"])
    parser.add_argument("--infile", required=True)
    parser.add_argument("--outfile", required=True)
    parser.add_argument("--max_pairs_per_prompt", type=int, default=3)
    args = parser.parse_args()

    in_path = Path(args.infile).expanduser().resolve()
    out_path = Path(args.outfile).expanduser().resolve()
    if args.mode == "sft":
        build_sft_dataset(in_path, out_path)
    else:
        build_step_rpo_pairs(in_path, out_path, max_pairs_per_prompt=args.max_pairs_per_prompt)


if __name__ == "__main__":
    main()
