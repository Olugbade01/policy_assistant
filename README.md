# Company Policy Q&A Assistant (RAG with citations)

A small REST service that answers employee questions using only the 10 Kestrel Nova Ltd policy
documents in `policies/`. Every answer cites the document and section it came from, with a
quote copied word for word from the source. If the documents don't contain the answer, the
service says so instead of guessing.

The service follows `API_CONTRACT.md`: `GET /health` and `POST /ask`.

## Setup

Requires a free Groq API key from <https://console.groq.com/keys>. The project is managed with
[uv](https://docs.astral.sh/uv/): dependencies are in `pyproject.toml`, exact versions are locked in
`uv.lock`, and Python 3.12 is pinned in `.python-version`.

```bash
git clone https://github.com/Olugbade01/policy_assistant.git
cd policy_assistant
uv sync                            # creates .venv with Python 3.12 and the locked dependencies
cp .env.example .env               # then edit .env and set GROQ_API_KEY
uv run python -m app.main          # listens on port 8000 (override with PORT=...)
```

<details>
<summary>Without uv (plain pip, Python 3.12+)</summary>

`requirements.txt` is exported from `uv.lock`, so it pins the same versions.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env               # then edit .env and set GROQ_API_KEY
python -m app.main
```
</details>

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
| `LLM_MODEL` | `openai/gpt-oss-120b` | Groq chat model. |
| `EMBEDDING_MODEL` | `BAAI/bge-small-en-v1.5` | fastembed embedding model. |
| `TOP_K` | `6` | Number of sections retrieved per question. |
| `LLM_TIMEOUT_S` | `20` | Timeout per LLM attempt. |
| `REQUEST_DEADLINE_S` | `50` | Total time budget per `/ask`, including retries, kept under the contract's 60-second limit. |

### Running the evaluation

With the service running in another terminal:

```bash
uv run python -m eval.run_eval     # writes results.csv and eval/raw_responses.json
```

The script waits 3 seconds between questions (`--delay`) to stay within Groq's free-tier rate limit.
It fills in `outcome` with a first-pass automatic grade against `eval/expected.json`: refusal behaviour,
required facts, required sources, and quotes checked word for word against the files. I then
reviewed every row by hand; see [Results](#results).

## Models used

- **LLM:** `openai/gpt-oss-120b` on Groq, an open-weights 120B model. It is the strongest general chat
  model on Groq's free tier, follows instructions well, supports JSON mode, and typically answers in
  about 1–2 seconds. Temperature is 0. (I first targeted `llama-3.3-70b-versatile`, but Groq has
  retired it. The model is configurable with `LLM_MODEL`.)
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
- cite only what the answer relies on;
- stay within what was asked;
- never state a firmer conclusion than the policy does (for example "Compliance decides", not "No").

The last two rules were added after the first evaluation run; see [Results](#results).

**Citation verification (`app/citations.py`).** An LLM's "exact" quotes are not reliably exact, and the
grader checks them word for word, so every citation the model returns is mapped to a real line or
sentence of the source file. The comparison uses the contract's normalisation: it ignores `**`, `#`
and `-`, collapses whitespace, and maps the typographic hyphens and spaces the model emits to plain ones.
1. If the quote is contained in a source line of the cited section, that line is used. If it is only in
   a different section or document, the `doc_id` and section are corrected to where it actually is.
2. If it is only a near match (a paraphrase, or a case change), the closest line or sentence from
   the cited document is used (difflib similarity of at least 0.6).
3. Otherwise the citation is dropped.

The returned `quote` is the **raw source text**, Markdown included, exactly as in the contract's
example: `"Domestic hotels: maximum **NGN 80,000 per night**."`. Because quotes are copied straight
from the file rather than re-typed, they pass the grader's check however it strips the Markdown.
(Deleting `**` and replacing it with a space give different results around punctuation; I tested both.)
Duplicate citations are merged.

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
- Rate limits, timeouts, provider 5xx errors and invalid JSON from the model are retried with
  backoff (honouring Groq's `retry-after` header), within a 50-second budget per request.
- Failures that remain after retrying, and errors that retrying can't fix (bad key, unknown model), return **500**
  `{"error": ...}`. They never return a 200 refusal.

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
pyproject.toml   dependencies (uv); uv.lock pins exact versions; .python-version pins 3.12
requirements.txt exported from uv.lock for pip users
```

## Results

Full per-question output is in [`results.csv`](results.csv), and the raw API responses are in
`eval/raw_responses.json`. These come from the final run with the code in this repository.

| Outcome | Count | Questions |
|---|---|---|
| correct | 11 | 2–12 |
| partially_correct | 1 | 1 |
| incorrect | 0 | |
| correct_refusal | 3 | 13 (pension), 14 (dog), 15 (stock options) |
| wrong_refusal | 0 | |
| missed_refusal | 0 | |

Every citation quote was checked word for word against the policy files, and all passed. Both
multi-document questions cite both documents. Q11 cites hotel limit 04#4 and approvals 05#3; Q12 cites
course repayment 07#4 and leave payout 01#6, with NGN 150,000 worked out correctly.

### Where it failed

- **Q1 (partially correct).** The core answer is right: 20 working days after the 3-month probation. But the
  model also adds "part-time staff receive a proportional amount". That is true and comes from the same
  section, but no returned quote supports it, which breaks the contract's "every fact must be
  cited" rule. It happened in all three runs, even after I added a prompt rule against unasked extras.

### How I got here (honest history)

- **Run 1** (initial prompt), graded by hand: 10 correct, 2 partially correct, 3 correct refusals.
  - **Q10** opened with a flat "No." to "Can I keep it?", but the policy says gifts above NGN 15,000 must
    be declared and *Compliance decides* whether they can be kept.
  - **Q1** had the uncited part-time extra described above.
  - **Q12** dropped "where possible" from "deducted from the final salary where possible", which is a minor overstatement.
- I added two general prompt rules: stay within the question, and never state a firmer conclusion than the
  policy does. The next two runs fixed Q10 and Q12 in both runs; Q1 did not change.
- These rules were tuned after seeing the test questions, so these 15 questions are no longer a
  fully independent test set. The rules are general rather than question-specific, but a fresh
  held-out set would give a fairer score.
- Earlier, my own checker in the eval script falsely flagged valid quotes. It replaced `**` with a space,
  so "days**." became "days .". Fixing that check led to the raw-source-quote design described above.

### Known limitations and what I'd improve

- **Uncited sentences (Q1).** Next step: an automatic check that each answer sentence is supported by a
  returned quote, dropping or re-generating sentences that aren't.
- **Refusal depends on the LLM.** The refusal decision rests on the model following the prompt. With only 3
  unanswerable test questions, the refusal rate is not well measured. Plausible-sounding near
  misses, such as "How many sick days can I carry over?" (answer: none), deserve more tests.
- **Retrieval margin.** Q11's second source ranks 6th of 48 sections, the last slot retrieved. With more documents,
  multi-part questions could lose a source. Options: split the question into sub-questions before retrieving,
  hybrid BM25 + vector search, or a reranker.
- **Free-tier rate limits.** Over two consecutive runs, 7 of 30 requests hit Groq's rate limit and
  succeeded on retry, adding a few seconds each. Heavy concurrent load could exhaust the
  50-second budget and return 500s. A paid tier or a request queue would fix this.
- **Run-to-run variation.** Temperature is 0, but wording still varies slightly between runs. Outcomes
  were the same across the last two runs.

### Summary counts

- **Correct answers:** 11 (plus 1 partially correct)
- **Correct refusals:** 3
- **Failures:** 1 partially correct answer (Q1). There were no incorrect answers, no wrong refusals and no missed refusals.
