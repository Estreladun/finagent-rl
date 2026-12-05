from __future__ import annotations

from typing import List

from ..aggregation import aggregate_task_logs
from .base import BenchmarkRunner
from .common import JsonRow, first_present, normalize_prompt_text


class DocFinQARunner(BenchmarkRunner):
    """Multi-turn financial filing retrieval + calculation benchmark runner."""

    bench_name = "docfinqa"
    description = "DocFinQA long-context SEC filing multi-step numerical reasoning with local filing_reader and calculator."
    task_family = "multiturn_qa"
    evaluator = "docfinqa"
    default_tools = ("filing_reader", "calculator")
    question_keys = ("question", "Question")
    answer_keys = ("answer", "Answer", "golden_answer")
    attachment_keys = ("attachment_path", "file_path")
    url_keys = ()
    sample_id_keys = ("sample_id", "id")

    def collect_attachments(self, record: JsonRow) -> List[str]:
        path = str(record.get("attachment_path") or record.get("file_path") or "").strip()
        return [path] if path else []

    def collect_urls(self, record: JsonRow, prompt: str) -> List[str]:
        del record, prompt
        return []

    def build_prompt(self, record: JsonRow, question: str) -> str:
        raw_q = normalize_prompt_text(question)
        filing_path = str(record.get("attachment_path") or record.get("file_path") or "").strip()
        return (
            "Solve the following SEC financial filing numerical reasoning question.\n"
            f"Local SEC filing path: {filing_path}\n\n"
            "Instructions:\n"
            "1. Use filing_reader_search_filing(file_path=..., query=...) to locate the exact financial tables, "
            "footnotes, and fiscal-year figures in the local SEC filing. If a table header or adjacent row spans "
            "chunk boundaries, call filing_reader_read_chunks(file_path=..., start_chunk=..., end_chunk=...).\n"
            "2. Check units carefully (e.g., in millions, in thousands, per share, percentage vs ratio) and record "
            "confirmed figures in task_state.\n"
            "3. Always use calculator(expression=...) for arithmetic, differences, growth rates, ratios, or averages; "
            "never compute multi-digit math mentally.\n"
            "4. Finish by calling final_answer with ONLY the concise requested number, percentage (include '%' when "
            "the question asks for a percentage/rate), or yes/no answer in final_answer.arguments.answer.\n\n"
            f"Question:\n{raw_q}"
        )

    def bench_extra(self, record: JsonRow) -> JsonRow:
        extra: JsonRow = {}
        for key in ("sample_id", "program", "doc_id", "attachment_path", "answer", "question"):
            val = record.get(key)
            if val not in (None, ""):
                extra[key] = val
        golden = first_present(record, self.answer_keys)
        if golden not in (None, ""):
            extra["golden_answer"] = golden
        return extra

    def aggregate(self, logs: List[JsonRow]) -> JsonRow:
        base = aggregate_task_logs(logs)
        if not logs:
            return base
        total = len(logs)
        proc_ok = sum(1 for row in logs if bool((row.get("score") or {}).get("process_verified")))
        calc_ok = sum(1 for row in logs if bool((row.get("score") or {}).get("calc_grounded")))
        nat_ok = sum(1 for row in logs if bool((row.get("score") or {}).get("natural_final")))
        avg_reward = sum(float((row.get("score") or {}).get("composite_reward") or 0.0) for row in logs) / total
        avg_steps = sum(int((row.get("score") or {}).get("action_steps") or 0) for row in logs) / total
        base["docfinqa_metrics"] = {
            "total": total,
            "process_verified_rate": round(proc_ok / total, 4),
            "calc_grounded_rate": round(calc_ok / total, 4),
            "natural_final_rate": round(nat_ok / total, 4),
            "avg_composite_reward": round(avg_reward, 4),
            "avg_action_steps": round(avg_steps, 2),
        }
        return base
