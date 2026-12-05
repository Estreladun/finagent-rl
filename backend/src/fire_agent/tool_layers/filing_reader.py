from __future__ import annotations

import math
import re
from collections import Counter, OrderedDict
from pathlib import Path
from typing import Any, Dict, List, Tuple

from ..schemas import ToolResult
from ..tools import ToolActionSpec, ToolFamily

_WORD_RE = re.compile(r"[a-z0-9]+(?:\.[0-9]+)?|[\u4e00-\u9fff]+", re.IGNORECASE)
_STOPWORDS = {
    "the", "and", "for", "with", "from", "that", "this", "what", "was", "were",
    "are", "is", "in", "of", "to", "on", "at", "by", "as", "an", "or", "be",
    "has", "had", "have", "its", "their", "which", "how", "much", "many",
    "between", "during", "ended", "year", "years", "company", "inc", "corp",
}


def _tokenize(text: str) -> List[str]:
    tokens = [tok.lower() for tok in _WORD_RE.findall(text)]
    return [tok for tok in tokens if tok not in _STOPWORDS and len(tok) > 1]


def _chunk_filing_text(text: str, target_chars: int = 1800, overlap_chars: int = 240) -> List[str]:
    """Split long SEC filings into table-preserving chunks."""
    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    paragraphs = re.split(r"\n{2,}", normalized)
    chunks: List[str] = []
    current: List[str] = []
    current_len = 0

    for para in paragraphs:
        para = para.strip()
        if not para:
            continue
        if len(para) > target_chars * 2:
            if current:
                chunks.append("\n\n".join(current))
                current = []
                current_len = 0
            lines = para.split("\n")
            buf: List[str] = []
            buf_len = 0
            for line in lines:
                if buf and buf_len + len(line) + 1 > target_chars:
                    chunks.append("\n".join(buf))
                    tail = buf[-3:] if len(buf) >= 3 else buf[-1:]
                    buf = list(tail)
                    buf_len = sum(len(x) + 1 for x in buf)
                buf.append(line)
                buf_len += len(line) + 1
            if buf:
                chunks.append("\n".join(buf))
            continue

        if current and current_len + len(para) + 2 > target_chars:
            joined = "\n\n".join(current)
            chunks.append(joined)
            tail_text = joined[-overlap_chars:] if len(joined) > overlap_chars else ""
            current = [tail_text, para] if tail_text else [para]
            current_len = sum(len(x) + 2 for x in current)
        else:
            current.append(para)
            current_len += len(para) + 2

    if current:
        chunks.append("\n\n".join(current))
    return chunks or [normalized[:target_chars]]


class _IndexedFiling:
    def __init__(self, path: str, chunks: List[str]):
        self.path = path
        self.chunks = chunks
        self.doc_tokens: List[Counter[str]] = []
        self.doc_lens: List[int] = []
        self.df: Counter[str] = Counter()
        self.has_numbers: List[bool] = []
        self.has_table_markers: List[bool] = []

        for chunk in chunks:
            toks = _tokenize(chunk)
            counts = Counter(toks)
            self.doc_tokens.append(counts)
            self.doc_lens.append(max(1, len(toks)))
            for term in counts:
                self.df[term] += 1
            self.has_numbers.append(bool(re.search(r"\d{2,}", chunk)))
            self.has_table_markers.append(
                "|" in chunk or "\t" in chunk or bool(re.search(r"\b(?:20\d{2}|19\d{2})\b.*\b(?:20\d{2}|19\d{2})\b", chunk))
            )
        self.avgdl = sum(self.doc_lens) / max(1, len(self.doc_lens))

    def search(self, query: str, top_k: int = 4) -> List[Tuple[int, float]]:
        q_tokens = _tokenize(query)
        if not q_tokens:
            return [(idx, 0.0) for idx in range(min(top_k, len(self.chunks)))]

        n_docs = len(self.chunks)
        k1 = 1.5
        b = 0.75
        q_years = set(re.findall(r"\b(?:19|20)\d{2}\b", query))
        scores: List[Tuple[int, float]] = []

        for idx, counts in enumerate(self.doc_tokens):
            dl = self.doc_lens[idx]
            score = 0.0
            matched_terms = 0
            for term in q_tokens:
                tf = counts.get(term, 0)
                if tf <= 0:
                    continue
                matched_terms += 1
                df = self.df.get(term, 0)
                idf = math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
                denom = tf + k1 * (1.0 - b + b * dl / max(1.0, self.avgdl))
                score += idf * (tf * (k1 + 1.0)) / denom

            if score <= 0:
                continue
            if self.has_numbers[idx]:
                score *= 1.12
            if self.has_table_markers[idx]:
                score *= 1.15
            if q_years:
                year_hits = sum(1 for yr in q_years if yr in counts)
                if year_hits:
                    score *= 1.0 + 0.12 * year_hits
            if matched_terms >= 2:
                score *= 1.0 + 0.05 * min(matched_terms, 6)
            scores.append((idx, score))

        scores.sort(key=lambda pair: (-pair[1], pair[0]))
        return scores[:top_k]


class FilingReaderTool(ToolFamily):
    """Deterministic, zero-API local financial filing BM25 search and chunk reader."""

    name = "filing_reader"
    description = (
        "Search and read local financial filings or report text/PDF attachments with deterministic BM25 "
        "table-aware retrieval. Returns verbatim source chunks with chunk indices, units, and exact figures "
        "without LLM summarization distortion. Use search_filing to locate financial statements, footnotes, "
        "and metrics, and use read_chunks to inspect adjacent chunks when a table or note spans chunks."
    )
    paid = False
    parallel_safe = True
    default_action = "search_filing"
    actions = {
        "search_filing": ToolActionSpec(
            description=(
                "Search a local financial filing by metric keywords, table names, and years. "
                "Returns top matching verbatim chunks with [chunk_index/total_chunks]."
            ),
            required=["file_path", "query"],
            optional=["top_k"],
            parameters={
                "type": "object",
                "properties": {
                    "file_path": {
                        "type": "string",
                        "description": "Local file path from Available resources / task attachments.",
                    },
                    "query": {
                        "type": "string",
                        "description": "Targeted financial metric, statement name, footnote topic, and fiscal years.",
                    },
                    "top_k": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": 6,
                        "description": "Number of matching chunks to return (default 4).",
                    },
                },
                "required": ["file_path", "query"],
                "additionalProperties": False,
            },
        ),
        "read_chunks": ToolActionSpec(
            description=(
                "Read contiguous chunks [start_chunk..end_chunk] (inclusive, 0-based, max 4 chunks) "
                "from a local filing to check table headers, units (millions/thousands), or adjacent rows."
            ),
            required=["file_path", "start_chunk"],
            optional=["end_chunk"],
            parameters={
                "type": "object",
                "properties": {
                    "file_path": {
                        "type": "string",
                        "description": "Local file path from Available resources / task attachments.",
                    },
                    "start_chunk": {
                        "type": "integer",
                        "minimum": 0,
                        "description": "0-based starting chunk index.",
                    },
                    "end_chunk": {
                        "type": "integer",
                        "minimum": 0,
                        "description": "0-based inclusive ending chunk index (defaults to start_chunk + 1, capped at 4 chunks).",
                    },
                },
                "required": ["file_path", "start_chunk"],
                "additionalProperties": False,
            },
        ),
    }

    _INDEX_CACHE: "OrderedDict[str, _IndexedFiling]" = OrderedDict()
    _MAX_CACHE_FILES = 64

    def reset_for_task(self) -> None:
        return None

    @classmethod
    def _load_indexed_filing(cls, file_path: str) -> _IndexedFiling:
        path = Path(file_path).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(f"Filing file not found: {file_path}")
        key = str(path)
        if key in cls._INDEX_CACHE:
            cls._INDEX_CACHE.move_to_end(key)
            return cls._INDEX_CACHE[key]

        if path.suffix.lower() == ".pdf":
            from pypdf import PdfReader

            reader = PdfReader(str(path))
            pages = [page.extract_text() or "" for page in reader.pages]
            text = "\n\n".join(pages)
        else:
            text = path.read_text(encoding="utf-8", errors="replace")

        chunks = _chunk_filing_text(text)
        indexed = _IndexedFiling(key, chunks)
        cls._INDEX_CACHE[key] = indexed
        while len(cls._INDEX_CACHE) > cls._MAX_CACHE_FILES:
            cls._INDEX_CACHE.popitem(last=False)
        return indexed

    def forward(self, action: str, arguments: Dict[str, Any], timeout: int = 30) -> ToolResult:
        del timeout
        file_path = str(arguments.get("file_path") or "").strip()
        if not file_path:
            return ToolResult(self.name, "local_filing", "error", action=action, error="Missing required file_path", paid=False)
        try:
            indexed = self._load_indexed_filing(file_path)
        except Exception as exc:
            return ToolResult(self.name, "local_filing", "error", action=action, error=str(exc), paid=False)

        total = len(indexed.chunks)
        if action == "read_chunks":
            try:
                start = max(0, int(arguments.get("start_chunk", 0)))
            except Exception:
                return ToolResult(self.name, "local_filing", "error", action=action, error="start_chunk must be an integer", paid=False)
            raw_end = arguments.get("end_chunk")
            end = start + 1 if raw_end is None else int(raw_end)
            if start >= total:
                return ToolResult(
                    self.name,
                    "local_filing",
                    "error",
                    action=action,
                    error=f"start_chunk {start} out of range (total_chunks={total})",
                    paid=False,
                )
            end = min(total - 1, max(start, min(end, start + 3)))
            blocks = [
                f"=== Chunk [{idx}/{total - 1}] ===\n{indexed.chunks[idx]}"
                for idx in range(start, end + 1)
            ]
            obs = f"Source: {Path(indexed.path).name} | Showing chunks {start}..{end} of {total} (0..{total - 1})\n\n" + "\n\n".join(blocks)
            return ToolResult(
                tool_family=self.name,
                provider="local_filing",
                status="success",
                action=action,
                observation=obs,
                confidence=0.9,
                paid=False,
                metadata={
                    "source": Path(indexed.path).name,
                    "source_url": f"file://{indexed.path}",
                    "chunk_range": [start, end],
                    "total_chunks": total,
                },
            )

        query = str(arguments.get("query") or "").strip()
        if not query:
            return ToolResult(self.name, "local_filing", "error", action="search_filing", error="query must not be empty", paid=False)
        top_k = min(6, max(1, int(arguments.get("top_k", 4) or 4)))
        hits = indexed.search(query, top_k=top_k)
        if not hits:
            obs = (
                f"No exact keyword matches in {Path(indexed.path).name} (total_chunks={total}) for query={query!r}. "
                "Try broader financial statement line-item terms (e.g., revenue, net income, operating income, total assets, debt, cash flows)."
            )
            return ToolResult(
                tool_family=self.name,
                provider="local_filing",
                status="success",
                action="search_filing",
                observation=obs,
                confidence=0.3,
                paid=False,
                metadata={"source": Path(indexed.path).name, "query": query, "result_count": 0, "total_chunks": total},
            )

        blocks = [
            f"=== Match #{rank} | Chunk [{idx}/{total - 1}] | score={score:.2f} ===\n{indexed.chunks[idx]}"
            for rank, (idx, score) in enumerate(hits, start=1)
        ]
        obs = (
            f"Source: {Path(indexed.path).name} | query={query!r} | top {len(hits)} of {total} chunks (0..{total - 1}). "
            "Use read_chunks(file_path, start_chunk, end_chunk) if you need the table header or adjacent rows.\n\n"
            + "\n\n".join(blocks)
        )
        return ToolResult(
            tool_family=self.name,
            provider="local_filing",
            status="success",
            action="search_filing",
            observation=obs,
            confidence=0.88,
            paid=False,
            metadata={
                "source": Path(indexed.path).name,
                "source_url": f"file://{indexed.path}",
                "query": query,
                "matched_chunks": [idx for idx, _ in hits],
                "result_count": len(hits),
                "total_chunks": total,
            },
        )
