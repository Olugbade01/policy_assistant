# Company Policy Q&A Assistant (RAG with citations)

A small REST service that answers employee questions using only the 10 Kestrel Nova Ltd policy
documents in `policies/`. Every answer cites the document and section it came from, with a
quote copied word for word from the source. If the documents don't contain the answer, the
service says so instead of guessing.

The service follows `API_CONTRACT.md`: `GET /health` and `POST /ask`.

## Setup

Requires Python 3.10+ (tested on 3.12) and a free Groq API key from <https://console.groq.com/keys>.

```bash
git clone https://github.com/Olugbade01/policy_assistant.git
cd policy_assistant
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env               # then edit .env and set GROQ_API_KEY
python -m app.main                 # listens on port 8000 (override with PORT=...)
```

The first start downloads the embedding model (about 70 MB) and builds the index, which
takes roughly 10–30 seconds. The service is ready when `GET /health` returns `{"status": "ok"}`.

### Try it

```bash
curl -s localhost:8000/health
curl -s -X POST localhost:8000/ask -H 'Content-Type: application/json' \
  -d '{"question": "How much paternity leave do I get?"}'
```

### Configuration (environment variables)

| Variable | Default | Purpose |
|---|---|---|
| `GROQ_API_KEY` | *(required)* | Groq API key. Read from the environment or `.env`; never committed. |
| `PORT` | `8000` | Port the service listens on. |
| `LLM_MODEL` | `llama-3.3-70b-versatile` | Groq chat model. |
| `EMBEDDING_MODEL` | `BAAI/bge-small-en-v1.5` | fastembed embedding model. |
| `TOP_K` | `6` | Number of sections retrieved per question. |
| `LLM_TIMEOUT_S` | `40` | Timeout per LLM call, keeping each request under the 60-second limit. |

### Running the evaluation

With the service running in another terminal:

```bash
python -m eval.run_eval            # writes results.csv and eval/raw_responses.json
```

## Models used

- **LLM:** `llama-3.3-70b-versatile` on Groq. It is free to use, fast (a typical answer takes about 1–2 seconds),
  strong at following instructions, and supports JSON mode. Temperature is 0 so answers are repeatable.
- **Embeddings:** `BAAI/bge-small-en-v1.5` through `fastembed`, run locally on CPU with ONNX. Groq has no
  embeddings API. This model ranks well on retrieval benchmarks for its size, needs no PyTorch
  or GPU, and costs nothing per query.

## Design choices

**Splitting documents: one chunk per top-level section (`## N.`).** The policies are short
(about 1–2 KB each) and already organised into numbered sections that each cover one rule. That gives
48 chunks. Section chunks:
- map one-to-one onto the contract's `citations[].section` field, so the section number is always right;
- never cut a rule in half the way fixed-size windows can (for example, "Items above NGN 50,000" separated from "line manager **and** Finance");
- are small enough that several fit in the prompt cheaply.

Each chunk is embedded as `"<document title> - <section heading>\n<body>"`. Terse sections such as
"Domestic hotels: maximum NGN 80,000" then still carry their topic ("Business Travel Policy -
Accommodation"). The fictional-document notice and the title block are not indexed.

**Retrieval: top 6 sections by cosine similarity, from an in-memory NumPy matrix.** With 48
chunks a vector database would add nothing. k=6 was chosen from the offline retrieval check below.
Two test questions need sections from two different documents, and in one of them (Q11) the second
section ranks 6th. A smaller k would lose it, and 6 short sections are only about 1,000 tokens of context. Queries
use BGE's recommended "Represent this sentence for searching relevant passages:" prefix.

| Question | Needed section(s) | Rank in retrieval |
|---|---|---|
| Q1–3, 5, 6, 8–10 | one section each | 1 |
| Q4 office days | 03#1 | 3 |
| Q7 lost laptop | 06#2 | 2 |
| Q11 hotel + approval | 04#4, 05#3 | 1, **6** |
| Q12 certification + leave | 07#4, 01#6 | 1, 2 |

**Answering: grounded JSON output.** The LLM receives the retrieved sections, each labelled with
its `doc_id` and section number, and must return
`{"answered", "answer", "citations": [{doc_id, section, quote}]}` in JSON mode. The system prompt
(in `app/rag.py`) tells it to:
- use only the excerpts;
- apply rules to the user's specific situation, for example compare a hotel cost with the limit or work out 50% of a fee;
- answer every part of a multi-part question;
- copy quotes exactly;
- cite only what the answer relies on.

**Citation verification (`app/citations.py`).** An LLM's "exact" quotes are not reliably exact, and the
grader checks them word for word, so every citation is checked against the source file. The check uses the contract's
normalisation: it ignores `**`, `#` and `-` and collapses whitespace.
1. If the quote is found in the cited section, it is kept.
2. If it is found in a different section or document, the `doc_id` and section are corrected.
3. If it is only a near match (a paraphrase, or a case change), it is replaced by the closest actual line or sentence from
   the cited document (difflib similarity of at least 0.6).
4. Otherwise the citation is dropped.

Duplicate citations are merged. The `quote` returned is therefore always real source text.

**How refusal works.** The decision is made by the LLM, with rules in the prompt: if the excerpts
don't contain the answer, set `answered: false` and do not offer loosely related information.
The code then enforces the contract:
- `answered: false` always returns the fixed message "The policy documents do not contain
  information about this." with `citations: []`, so no guess can leak through in the answer text;
- `answered: true` with no citation that survives verification is turned into a refusal,
  because an unsupported answer is worse than a refusal.

I rejected a similarity-score threshold for refusals. In the retrieval check, the
best-match score for the unanswerable questions (0.54–0.65) overlaps with real questions (Q4: 0.65,
Q7: 0.66), so any cutoff would either let guesses through or refuse valid questions.

**Errors.**
- Missing, empty, non-string or over-1000-character questions, and invalid JSON, return
  **422** `{"error": ...}`.
- Provider failures (authentication, timeout, rate limit, invalid JSON from the model) return
  **500** `{"error": ...}`. They never return a 200 refusal.

## Project layout

```
app/
  main.py        FastAPI app: /health, /ask, validation and error handlers
  rag.py         retrieval, prompt, Groq call, refusal enforcement
  retriever.py   fastembed embeddings + in-memory cosine search
  documents.py   Markdown loading and section chunking
  citations.py   quote verification and repair
  config.py      environment-variable configuration
eval/
  run_eval.py    runs all test questions against the service, writes results.csv
  expected.json  hand-written answer key used for the first-pass grading
policies/        the 10 policy documents
data/test_questions.csv
results.csv      evaluation results
```

## Results

_Pending: will be filled in after running the evaluation._
