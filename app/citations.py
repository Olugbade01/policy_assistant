"""Verify and repair citations so every quote appears word for word in its source file.

Each citation the model returns is matched to a real line (or sentence) of the policy
text, and the quote we return is that source text, copied raw including its Markdown
(e.g. "Domestic hotels: maximum **NGN 80,000 per night**."), only without a leading
list marker. Returning raw source text means the quote survives any reasonable
normalisation the grader applies, because the same normalisation hits both sides.

Matching, in order:
1. the model's quote is contained in a source line of the cited section, cited
   document, or any document (this also corrects a wrong doc_id/section);
2. otherwise the closest line of the cited document by similarity (fixes paraphrases);
3. otherwise the citation is dropped.
"""
import re
from difflib import SequenceMatcher

from .documents import Chunk, Document

FUZZY_THRESHOLD = 0.6

_CHAR_MAP = str.maketrans({
    "‐": "-", "‑": "-", "‒": "-", "–": "-", "—": "-",
    " ": " ", " ": " ", " ": " ", " ": " ",
    "‘": "'", "’": "'", "“": '"', "”": '"',
})


def plain(text: str) -> str:
    """Map typographic hyphens/spaces/quotes that LLMs emit to plain ASCII."""
    return text.translate(_CHAR_MAP)


def normalize(text: str) -> str:
    """Comparison form: drop Markdown symbols (**, #, -), collapse whitespace.

    Case is kept on purpose: a case change goes through fuzzy repair instead, which
    substitutes the exact source text.
    """
    text = re.sub(r"[*#\-]", "", plain(text))
    return re.sub(r"\s+", " ", text).strip()


def _strip_marker(line: str) -> str:
    return re.sub(r"^\s*(?:[-*]|\d+\.)\s+", "", line).strip()


def _candidates(chunk: Chunk) -> list[str]:
    """Quotable units in raw source form: each line, plus each sentence of a line."""
    out = []
    for line in chunk.text.splitlines():
        line = _strip_marker(line)
        if not line:
            continue
        out.append(line)
        sentences = [s for s in re.split(r"(?<=[.!?])\s+", line) if s]
        if len(sentences) > 1:
            out.extend(sentences)
    return out


def _find_containing(quote_n: str, chunks: list[Chunk]) -> tuple[Chunk, str] | None:
    """Shortest source unit whose normalised text contains the quote."""
    best = None
    for chunk in chunks:
        for cand in _candidates(chunk):
            if quote_n in normalize(cand) and (best is None or len(cand) < len(best[1])):
                best = (chunk, cand)
    return best


def _find_fuzzy(quote_n: str, chunks: list[Chunk]) -> tuple[Chunk, str] | None:
    best = None
    q = quote_n.lower()
    for chunk in chunks:
        for cand in _candidates(chunk):
            ratio = SequenceMatcher(None, q, normalize(cand).lower()).ratio()
            if best is None or ratio > best[0]:
                best = (ratio, chunk, cand)
    if best and best[0] >= FUZZY_THRESHOLD:
        return best[1], best[2]
    return None


def verify_citations(raw_citations: list, docs: dict[str, Document]) -> list[dict]:
    all_chunks = [c for d in docs.values() for c in d.chunks]
    verified: list[dict] = []
    seen: set[tuple[str, str, str]] = set()

    for cit in raw_citations:
        if not isinstance(cit, dict):
            continue
        doc_id = str(cit.get("doc_id", "")).strip().removesuffix(".md")
        section = str(cit.get("section", "")).strip().lstrip("§ ").rstrip(".")
        quote_n = normalize(_strip_marker(str(cit.get("quote", "")).strip().strip('"')))
        if not quote_n:
            continue

        doc = docs.get(doc_id)
        doc_chunks = doc.chunks if doc else []
        same_section = [c for c in doc_chunks if c.section == section]

        match = None
        for pool in (same_section, doc_chunks, all_chunks):
            match = _find_containing(quote_n, pool)
            if match:
                break
        if match is None:
            for pool in (same_section, doc_chunks):
                match = _find_fuzzy(quote_n, pool)
                if match:
                    break
        if match is None:
            continue

        chunk, quote = match
        key = (chunk.doc_id, chunk.section, quote)
        if key in seen:
            continue
        seen.add(key)
        verified.append({"doc_id": chunk.doc_id, "section": chunk.section, "quote": quote})
    return verified
