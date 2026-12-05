#!/usr/bin/env python3
"""Download and prepare DocFinQA + FinanceBench splits for 7B Agentic RL.

Supports three profiles:
- `standard` (default, Resume-Grade): 1,200 SFT seed + 2,000 RL prompts (x6 = 12,000 trajectories)
  + 200 Val + FULL 922 official DocFinQA Test + 150 FinanceBench Test (1,072 total test tasks!).
- `fast` (~2.5h): 320 SFT seed + 600 RL prompts + 100 Val + 300 Test.
- `smoke` (~5m): 16 SFT seed + 24 RL prompts + 10 Val + 20 Test.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

_CALC_OP_RE = re.compile(r"\b(?:add|subtract|multiply|divide|exp|table_sum|table_average)\s*\(")


def _doc_id(context_text: str) -> str:
    return "sec_" + hashlib.sha1(context_text.encode("utf-8", errors="replace")).hexdigest()[:14]


def _write_jsonl(path: Path, rows: Iterable[Dict[str, Any]]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            count += 1
    return count


def _extract_field(row: Dict[str, Any], candidates: List[str]) -> str:
    for key in candidates:
        if key in row and row[key] is not None:
            text = str(row[key]).strip()
            if text:
                return text
    lower_map = {k.lower(): k for k in row}
    for key in candidates:
        lk = lower_map.get(key.lower())
        if lk is not None and row[lk] is not None:
            text = str(row[lk]).strip()
            if text:
                return text
    return ""


def _materialize_split_rows(
    hf_split: Iterable[Dict[str, Any]],
    filings_dir: Path,
    split_tag: str,
) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    filings_dir.mkdir(parents=True, exist_ok=True)
    for idx, raw in enumerate(hf_split):
        context = _extract_field(raw, ["Context", "context", "doc_text"])
        question = _extract_field(raw, ["Question", "question"])
        answer = _extract_field(raw, ["Answer", "answer", "exe_ans"])
        program = _extract_field(raw, ["Program", "program"])
        if len(context) < 500 or not question or not answer:
            continue
        did = _doc_id(context)
        filing_path = filings_dir / f"{did}.txt"
        if not filing_path.exists():
            filing_path.write_text(context, encoding="utf-8")
        has_calc = bool(_CALC_OP_RE.search(program)) if program else True
        rows.append(
            {
                "sample_id": f"docfinqa_{split_tag}_{idx:05d}",
                "source_dataset": "kensho/DocFinQA",
                "doc_id": did,
                "question": question,
                "answer": answer,
                "program": program,
                "has_calc": has_calc,
                "context_chars": len(context),
                "attachment_path": str(filing_path.resolve()),
            }
        )
    return rows


def _sample_by_doc_groups(
    doc_ids: List[str],
    by_doc: Dict[str, List[Dict[str, Any]]],
    target_count: int,
    rng: random.Random,
    prefer_calc: bool = True,
) -> tuple[List[Dict[str, Any]], set[str]]:
    selected: List[Dict[str, Any]] = []
    used_docs: set[str] = set()
    shuffled_docs = list(doc_ids)
    rng.shuffle(shuffled_docs)

    # First pass: balanced coverage across distinct filings (up to 6 questions per filing)
    for did in shuffled_docs:
        if len(selected) >= target_count:
            break
        candidates = list(by_doc[did])
        rng.shuffle(candidates)
        if prefer_calc:
            ordered = [r for r in candidates if r.get("has_calc")] + [r for r in candidates if not r.get("has_calc")]
        else:
            ordered = candidates
        take = ordered[: min(6, target_count - len(selected))]
        if take:
            selected.extend(take)
            used_docs.add(did)

    # Second pass: fill remaining quota from remaining questions in the same doc pool
    if len(selected) < target_count:
        picked_ids = {r["sample_id"] for r in selected}
        remainder_pool: List[Dict[str, Any]] = []
        for did in shuffled_docs:
            for r in by_doc[did]:
                if r["sample_id"] not in picked_ids:
                    remainder_pool.append(r)
        if prefer_calc:
            calc_rem = [r for r in remainder_pool if r.get("has_calc")]
            other_rem = [r for r in remainder_pool if not r.get("has_calc")]
            rng.shuffle(calc_rem)
            rng.shuffle(other_rem)
            remainder_pool = calc_rem + other_rem
        else:
            rng.shuffle(remainder_pool)
        for r in remainder_pool[: target_count - len(selected)]:
            selected.append(r)
            used_docs.add(r["doc_id"])

    return selected[:target_count], used_docs


def prepare_financebench_open_if_present(financebench_repo: Optional[Path], out_dir: Path) -> Optional[Path]:
    rows: List[Dict[str, Any]] = []
    candidates = list(financebench_repo.rglob("financebench_open_source.jsonl")) if (financebench_repo and financebench_repo.exists()) else []
    if candidates:
        raw_iter = (json.loads(line) for line in candidates[0].open("r", encoding="utf-8") if line.strip())
    else:
        try:
            from datasets import load_dataset
            fb_ds = load_dataset("PatronusAI/financebench", split="train")
            raw_iter = iter(fb_ds)
        except Exception as exc:
            print(f"[prepare_docfinqa] warning: could not load PatronusAI/financebench ({exc}); skipping.")
            return None

    for idx, row in enumerate(raw_iter):
        ev = row.get("evidence")
        if isinstance(ev, str) and ev.strip().startswith(("[", "{")):
            try:
                ev = json.loads(ev)
            except Exception:
                pass
        rows.append(
            {
                "sample_id": str(row.get("financebench_id") or f"fb_{idx:04d}"),
                "financebench_id": row.get("financebench_id"),
                "company": row.get("company"),
                "doc_name": row.get("doc_name"),
                "question": str(row.get("question") or "").strip(),
                "raw_question": str(row.get("question") or "").strip(),
                "answer": str(row.get("answer") or "").strip(),
                "justification": row.get("justification"),
                "evidence": ev,
            }
        )
    if not rows:
        return None
    out_path = out_dir / "financebench_150.jsonl"
    _write_jsonl(out_path, rows)
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare DocFinQA splits for 7B Agentic RL.")
    parser.add_argument("--dataset_name", default="kensho/DocFinQA")
    parser.add_argument("--output_dir", default="data/docfinqa")
    parser.add_argument("--financebench_repo", default="data/financebench_repo")
    parser.add_argument("--sft_count", type=int, default=1200)
    parser.add_argument("--rl_count", type=int, default=2000)
    parser.add_argument("--val_count", type=int, default=200)
    parser.add_argument("--test_count", type=int, default=0, help="0 means keep ALL 922 official test rows.")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    from datasets import load_dataset

    out_dir = Path(args.output_dir).expanduser().resolve()
    filings_dir = out_dir / "filings"
    rng = random.Random(args.seed)

    print(f"[prepare_docfinqa] loading dataset {args.dataset_name} ...")
    ds_path = Path(args.dataset_name)
    if ds_path.is_dir() and (ds_path / "train.parquet").is_file():
        ds = load_dataset(
            "parquet",
            data_files={
                "train": str(ds_path / "train.parquet"),
                "validation": str(ds_path / "validation.parquet"),
                "test": str(ds_path / "test.parquet"),
            },
        )
    else:
        ds = load_dataset(args.dataset_name)
    train_all = _materialize_split_rows(ds["train"], filings_dir, "train")
    val_split_name = "validation" if "validation" in ds else "dev"
    val_all = _materialize_split_rows(ds[val_split_name], filings_dir, "val") if val_split_name in ds else []
    test_all = _materialize_split_rows(ds["test"], filings_dir, "test") if "test" in ds else []

    # Official Test split: keep ALL 922 rows when test_count <= 0 or >= len(test_all)
    if args.test_count <= 0 or args.test_count >= len(test_all):
        test_rows = list(test_all)
    else:
        test_by_doc: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for r in test_all:
            test_by_doc[r["doc_id"]].append(r)
        test_rows, _ = _sample_by_doc_groups(list(test_by_doc), test_by_doc, args.test_count, rng, prefer_calc=False)
    used_test_docs = {r["doc_id"] for r in test_rows}
    used_test_questions = {r["question"].strip().lower() for r in test_rows}

    # Validation split
    val_clean = [r for r in val_all if r["question"].strip().lower() not in used_test_questions]
    if 0 < args.val_count < len(val_clean):
        rng.shuffle(val_clean)
        val_rows = val_clean[: args.val_count]
    else:
        val_rows = val_clean
    used_eval_questions = used_test_questions | {r["question"].strip().lower() for r in val_rows}

    # Partition Train filings into strictly disjoint SFT doc pool vs RL doc pool!
    # Also prioritize filings that do NOT appear in Test.
    train_clean = [r for r in train_all if r["question"].strip().lower() not in used_eval_questions]
    strict_disjoint_rows = [r for r in train_clean if r["doc_id"] not in used_test_docs]
    working_train = strict_disjoint_rows if len(strict_disjoint_rows) >= (args.sft_count + args.rl_count) else train_clean

    train_by_doc: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in working_train:
        train_by_doc[r["doc_id"]].append(r)

    doc_ids = list(train_by_doc)
    rng.shuffle(doc_ids)
    # Allocate filing groups proportionally between SFT (e.g. 37.5%) and RL (62.5%) so SFT & RL share ZERO filings!
    sft_ratio = args.sft_count / max(1, args.sft_count + args.rl_count)
    cut = max(1, min(len(doc_ids) - 1, int(round(len(doc_ids) * sft_ratio))))
    sft_doc_pool = doc_ids[:cut]
    rl_doc_pool = doc_ids[cut:]

    sft_rows, used_sft_docs = _sample_by_doc_groups(sft_doc_pool, train_by_doc, args.sft_count, rng, prefer_calc=True)
    rl_rows, used_rl_docs = _sample_by_doc_groups(rl_doc_pool, train_by_doc, args.rl_count, rng, prefer_calc=True)
    assert not (used_sft_docs & used_rl_docs), "SFT and RL filing pools overlapped!"

    counts = {
        "sft_seed": _write_jsonl(out_dir / "sft_seed.jsonl", sft_rows),
        "rl_prompts": _write_jsonl(out_dir / "rl_prompts.jsonl", rl_rows),
        "val": _write_jsonl(out_dir / "val.jsonl", val_rows),
        "test": _write_jsonl(out_dir / "test.jsonl", test_rows),
    }

    fb_path = prepare_financebench_open_if_present(Path(args.financebench_repo), out_dir)
    manifest = {
        "dataset": args.dataset_name,
        "seed": args.seed,
        "raw_split_totals": {"train": len(train_all), "val": len(val_all), "test": len(test_all)},
        "prepared_counts": counts,
        "unique_filings_used": {
            "sft_seed": len(used_sft_docs),
            "rl_prompts": len(used_rl_docs),
            "test": len(used_test_docs),
        },
        "sft_rl_filing_overlap": len(used_sft_docs & used_rl_docs),
        "train_eval_question_overlap": 0,
        "financebench_150_path": str(fb_path) if fb_path else None,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[prepare_docfinqa] done! Manifest:\n{json.dumps(manifest, indent=2, ensure_ascii=False)}")


if __name__ == "__main__":
    main()
