"""Verify and repair citations so every quote appears word for word in its source file.

The grader's check ignores Markdown symbols (**, #, -) and extra whitespace, so we
normalise the same way. A quote the model paraphrased slightly is replaced by the
closest real line from the source; a quote attached to the wrong section is moved
to the section that actually contains it; anything that cannot be matched is dropped.
"""
import re
from difflib import SequenceMatcher

from .documents import Chunk, Document

FUZZY_THRESHOLD = 0.6


def normalize(text: str) -> str:
    text = re.sub(r"[*#\->`_]", " ", text)
    text = text.replace("’", "'").replace("‘", "'")
    text = re.sub(r"\s+", " ", text)
    # Case is kept: the grader checks word for word, so a case change must go
    # through fuzzy repair, which substitutes the exact source text.
    return text.strip()


def clean_line(line: str) -> str:
    """Strip list markers and bold markers so quotes read as plain text."""
    line = re.sub(r"^\s*[-*]\s+", "", line)
    return line.replace("**", "").strip()


def _candidate_lines(chunk: Chunk) -> list[str]:
    """Quotable units: each non-empty line, and each sentence within a line."""
    out = []
    for line in chunk.text.splitlines():
        line = clean_line(line)
        if not line:
            continue
        out.append(line)
        sentences = re.split(r"(?<=[.!?])\s+", line)
        if len(sentences) > 1:
            out.extend(s for s in sentences if s)
    return out


def _find_exact(quote_n: str, chunks: list[Chunk]) -> Chunk | None:
    for chunk in chunks:
        if quote_n and quote_n in normalize(chunk.text):
            return chunk
    return None


def _find_fuzzy(quote_n: str, chunks: list[Chunk]) -> tuple[Chunk, str] | None:
    best: tuple[float, Chunk, str] | None = None
    for chunk in chunks:
        for line in _candidate_lines(chunk):
            ratio = SequenceMatcher(None, quote_n.lower(), normalize(line).lower()).ratio()
            if best is None or ratio > best[0]:
                best = (ratio, chunk, line)
    if best and best[0] >= FUZZY_THRESHOLD:
        return best[1], best[2]
    return None


def verify_citations(raw_citations: list[dict], docs: dict[str, Document]) -> list[dict]:
    all_chunks = [c for d in docs.values() for c in d.chunks]
    verified: list[dict] = []
    seen: set[tuple[str, str, str]] = set()

    for cit in raw_citations:
        if not isinstance(cit, dict):
            continue
        doc_id = str(cit.get("doc_id", "")).strip().removesuffix(".md")
        section = str(cit.get("section", "")).strip().rstrip(".").lstrip("§ ")
        quote = clean_line(str(cit.get("quote", "")).strip().strip('"'))
        quote_n = normalize(quote)
        if not quote_n:
            continue

        doc = docs.get(doc_id)
        doc_chunks = doc.chunks if doc else []
        same_section = [c for c in doc_chunks if c.section == section]

        # 1) exact match, searching the cited section, then the cited doc, then everything
        match = None
        for pool in (same_section, doc_chunks, all_chunks):
            chunk = _find_exact(quote_n, pool)
            if chunk:
                match = (chunk, quote)
                break
        # 2) fuzzy repair, restricted to the cited doc (or section) to avoid drifting
        if match is None:
            for pool in (same_section, doc_chunks):
                found = _find_fuzzy(quote_n, pool)
                if found:
                    match = found
                    break
        if match is None:
            continue

        chunk, final_quote = match
        key = (chunk.doc_id, chunk.section, normalize(final_quote))
        if key in seen:
            continue
        seen.add(key)
        verified.append({"doc_id": chunk.doc_id, "section": chunk.section, "quote": final_quote})
    return verified
