"""Load policy Markdown files and split them into one chunk per top-level section."""
import re
from dataclasses import dataclass
from pathlib import Path

SECTION_RE = re.compile(r"^##\s+(\d+)\.\s*(.+?)\s*$", re.MULTILINE)
TITLE_RE = re.compile(r"^#\s+(.+?)\s*$", re.MULTILINE)


@dataclass
class Chunk:
    doc_id: str
    doc_title: str
    section: str  # top-level section number, e.g. "4"
    heading: str  # e.g. "Accommodation"
    text: str  # raw section body (Markdown) as it appears in the file

    def embedding_text(self) -> str:
        # Title + heading give the embedding model the topic even when the body is terse.
        return f"{self.doc_title} - {self.heading}\n{self.text}"


@dataclass
class Document:
    doc_id: str
    title: str
    raw: str
    chunks: list[Chunk]


def parse_document(path: Path) -> Document:
    raw = path.read_text(encoding="utf-8")
    doc_id = path.stem
    title_match = TITLE_RE.search(raw)
    title = title_match.group(1) if title_match else doc_id

    chunks: list[Chunk] = []
    matches = list(SECTION_RE.finditer(raw))
    for i, m in enumerate(matches):
        end = matches[i + 1].start() if i + 1 < len(matches) else len(raw)
        body = raw[m.end():end].strip()
        chunks.append(Chunk(doc_id, title, m.group(1), m.group(2), body))
    return Document(doc_id, title, raw, chunks)


def load_documents(policies_dir: Path) -> dict[str, Document]:
    docs = {}
    for path in sorted(policies_dir.glob("*.md")):
        doc = parse_document(path)
        docs[doc.doc_id] = doc
    if not docs:
        raise RuntimeError(f"No policy documents found in {policies_dir}")
    return docs
