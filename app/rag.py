"""Retrieval-augmented answering: retrieve sections, ask the LLM, enforce the contract."""
import json
import logging
import time

from openai import (
    APIConnectionError,
    APITimeoutError,
    InternalServerError,
    OpenAI,
    OpenAIError,
    RateLimitError,
)

from . import config
from .citations import plain, verify_citations

RETRYABLE = (RateLimitError, APIConnectionError, APITimeoutError, InternalServerError)
from .documents import Chunk, load_documents
from .retriever import Retriever

log = logging.getLogger("policy_assistant")

SYSTEM_PROMPT = """You are the Kestrel Nova Ltd policy assistant. You answer employee questions \
using ONLY the policy excerpts supplied in the user message. You never use outside knowledge, \
general HR practice, or assumptions.

Rules:
1. If the excerpts contain the information needed, answer clearly and concisely in plain language. \
Address every part of the question. Do simple reasoning or arithmetic when the question applies a \
rule to a specific situation (e.g. compare an amount with a limit, compute a percentage), and state \
the rule you applied.
2. If the excerpts do NOT contain the information, set "answered" to false. Do not guess, do not \
offer related-but-different information as if it answered the question. A topic merely sounding \
related (e.g. "salary" or "office") is not enough.
3. If only part of a multi-part question is covered, answer the covered part, cite it, and say \
explicitly which part the documents do not cover.
3a. Stay within what was asked. Do not add facts about other situations or groups the question \
did not ask about.
3b. Never state a firmer conclusion than the policy does. If the policy says someone else decides, \
that something needs approval, or that it applies "where possible", say exactly that instead of \
giving a flat yes or no.
4. Every fact in the answer must be supported by a citation. Each citation has:
   - "doc_id": the document id shown in the excerpt header, e.g. "04_business_travel_policy"
   - "section": the section number shown in the excerpt header, e.g. "4"
   - "quote": a sentence or bullet copied EXACTLY, character for character, from that excerpt. \
Copy; do not paraphrase, shorten words, or change numbers.
   Cite only excerpts the answer actually relies on. If the answer uses several documents, cite each.
5. Respond with a single JSON object and nothing else:
{"answered": true|false, "answer": "<string>", "citations": [{"doc_id": "...", "section": "...", "quote": "..."}]}
When "answered" is false, "citations" must be []."""


class LLMError(RuntimeError):
    """The language model provider failed or returned unusable output."""


def format_context(chunks: list[Chunk]) -> str:
    parts = []
    for c in chunks:
        parts.append(
            f"[doc_id: {c.doc_id} | section: {c.section} | {c.doc_title} > {c.heading}]\n{c.text}"
        )
    return "\n\n---\n\n".join(parts)


class PolicyAssistant:
    def __init__(self):
        if not config.GROQ_API_KEY:
            raise RuntimeError("GROQ_API_KEY is not set. Copy .env.example to .env and add your key.")
        self.docs = load_documents(config.POLICIES_DIR)
        chunks = [c for d in self.docs.values() for c in d.chunks]
        self.retriever = Retriever(chunks, config.EMBEDDING_MODEL)
        self.client = OpenAI(
            api_key=config.GROQ_API_KEY,
            base_url=config.GROQ_BASE_URL,
            max_retries=0,  # retries are handled in _call_llm against a deadline
        )
        log.info("Indexed %d sections from %d documents", len(chunks), len(self.docs))

    def _call_llm(self, question: str, context: str) -> dict:
        """Call the model, retrying transient failures (rate limits, timeouts, 5xx,
        invalid JSON) while staying inside the per-request deadline."""
        deadline = time.monotonic() + config.REQUEST_DEADLINE_S
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"Policy excerpts:\n\n{context}\n\n=====\nQuestion: {question}"},
        ]
        attempt = 0
        while True:
            attempt += 1
            remaining = deadline - time.monotonic()
            if remaining < 3:
                raise LLMError("LLM did not respond within the time limit")
            try:
                resp = self.client.chat.completions.create(
                    model=config.LLM_MODEL,
                    temperature=0,
                    response_format={"type": "json_object"},
                    messages=messages,
                    timeout=min(config.LLM_TIMEOUT_S, remaining),
                )
                data = json.loads(resp.choices[0].message.content or "")
                if not isinstance(data, dict):
                    raise ValueError("not a JSON object")
                return data
            except RETRYABLE as exc:
                wait = self._retry_after(exc, attempt)
                log.warning("LLM attempt %d failed (%s); retrying in %.1fs",
                            attempt, exc.__class__.__name__, wait)
            except (json.JSONDecodeError, ValueError):
                wait = 0.5
                log.warning("LLM attempt %d returned invalid JSON; retrying", attempt)
            except OpenAIError as exc:  # auth, bad request, unknown model: not retryable
                raise LLMError(f"LLM provider error: {exc.__class__.__name__}") from exc
            if time.monotonic() + wait + 3 > deadline:
                raise LLMError("LLM provider unavailable (retries exhausted)")
            time.sleep(wait)

    @staticmethod
    def _retry_after(exc: Exception, attempt: int) -> float:
        response = getattr(exc, "response", None)
        header = response.headers.get("retry-after") if response is not None else None
        try:
            return min(float(header), 20.0)
        except (TypeError, ValueError):
            return min(2.0 ** attempt, 10.0)

    def ask(self, question: str) -> dict:
        hits = self.retriever.search(question, config.TOP_K)
        log.info("Retrieved: %s", ", ".join(f"{c.doc_id}#{c.section}({s:.2f})" for c, s in hits))
        context = format_context([c for c, _ in hits])

        data = self._call_llm(question, context)
        answered = data.get("answered") is True
        answer = plain(str(data.get("answer", ""))).strip()
        citations = verify_citations(data.get("citations") or [], self.docs) if answered else []

        if answered and not citations:
            # The model claimed an answer but gave no verifiable support. Under the
            # contract an uncited answer is not allowed, so treat it as a refusal.
            log.warning("Answer had no verifiable citations; refusing. Raw: %s", data)
            answered = False

        if not answered or not answer:
            return {
                "question": question,
                "answered": False,
                "answer": config.REFUSAL_ANSWER,
                "citations": [],
            }
        return {"question": question, "answered": True, "answer": answer, "citations": citations}
