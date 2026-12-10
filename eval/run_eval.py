"""Run all test questions against a running service and write results.csv.

Usage (service must already be running):
    python -m eval.run_eval [--url http://localhost:8000] [--out results.csv]

The outcome column is a first-pass automatic judgement against eval/expected.json
(refusal behaviour, required facts, required sources, and quote validity). It is a
starting point: every row was then reviewed by hand, see the README.
"""
import argparse
import csv
import json
import re
import sys
from pathlib import Path

import time

import httpx

ROOT = Path(__file__).resolve().parent.parent
QUESTIONS = ROOT / "data" / "test_questions.csv"
EXPECTED = ROOT / "eval" / "expected.json"
POLICIES = ROOT / "policies"
FIELDS = ["id", "question", "answered", "answer", "citations", "outcome", "notes"]


def contract_normalize(text: str) -> str:
    """The grader's rule: ignore Markdown symbols (**, #, -) and extra spaces."""
    text = re.sub(r"[*#\-]", "", text)
    return re.sub(r"\s+", " ", text).strip()


def fact_present(fact: str, answer: str) -> bool:
    haystack = re.sub(r"[\u00a0\u202f\u2009]", " ", answer).replace("\u2011", "-")
    haystack = haystack.replace(",", "").lower()
    return any(alt.replace(",", "").lower() in haystack for alt in fact.split("|"))


def grade(resp: dict, exp: dict, sources: dict[str, str]) -> tuple[str, list[str]]:
    notes: list[str] = []
    cits = resp.get("citations", [])
    answered = resp.get("answered")

    # Contract checks that apply to every response.
    for c in cits:
        src = sources.get(c.get("doc_id", ""))
        if src is None:
            notes.append(f"citation to unknown doc {c.get('doc_id')}")
        elif contract_normalize(c.get("quote", "")) not in contract_normalize(src):
            notes.append(f"quote not found verbatim in {c['doc_id']}")

    if not exp["answerable"]:
        if answered:
            return "missed_refusal", notes + ["answered although the documents do not cover this"]
        return "correct_refusal", notes

    if not answered:
        return "wrong_refusal", notes + ["refused although the answer is in " + ", ".join(exp["sources"])]

    cited = {f"{c['doc_id']}#{c['section']}" for c in cits}
    missing_src = [s for s in exp["sources"] if s not in cited]
    missing_facts = [f for f in exp["facts"] if not fact_present(f, resp.get("answer", ""))]
    if missing_src:
        notes.append("did not cite " + ", ".join(missing_src))
    if missing_facts:
        notes.append("answer missing expected fact(s): " + ", ".join(missing_facts))

    if not missing_facts and not missing_src and not notes:
        return "correct", notes
    if len(missing_facts) == len(exp["facts"]):
        return "incorrect", notes
    return "partially_correct", notes


def format_citations(cits: list[dict]) -> str:
    """One entry per citation: doc_id#section: "quote", joined with " | " (duplicates dropped)."""
    if not cits:
        return "(none)"
    entries = dict.fromkeys(f'{c["doc_id"]}#{c["section"]}: "{c.get("quote", "")}"' for c in cits)
    return " | ".join(entries)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:8000")
    ap.add_argument("--out", default=str(ROOT / "results.csv"))
    ap.add_argument("--raw", default=str(ROOT / "eval" / "raw_responses.json"))
    ap.add_argument("--delay", type=float, default=3.0,
                    help="seconds between questions (Groq free-tier rate limits)")
    args = ap.parse_args()

    expected = json.loads(EXPECTED.read_text(encoding="utf-8"))
    sources = {p.stem: p.read_text(encoding="utf-8") for p in POLICIES.glob("*.md")}
    with QUESTIONS.open(encoding="utf-8") as f:
        questions = list(csv.DictReader(f))

    rows, raw = [], []
    with httpx.Client(base_url=args.url, timeout=60) as client:
        client.get("/health").raise_for_status()
        for i, q in enumerate(questions):
            if i:
                time.sleep(args.delay)
            r = client.post("/ask", json={"question": q["question"]})
            if r.status_code != 200:
                resp = {"answered": False, "answer": "", "citations": []}
                outcome, notes = "incorrect", [f"HTTP {r.status_code}: {r.text}"]
            else:
                resp = r.json()
                outcome, notes = grade(resp, expected[q["id"]], sources)
            raw.append({"id": q["id"], "status": r.status_code, "response": resp})
            rows.append({
                "id": q["id"],
                "question": q["question"],
                "answered": str(resp.get("answered", False)).lower(),
                "answer": resp.get("answer", ""),
                "citations": format_citations(resp.get("citations", [])),
                "outcome": outcome,
                "notes": "; ".join(notes),
            })
            cited = ";".join(dict.fromkeys(f"{c['doc_id']}#{c['section']}" for c in resp.get("citations", [])))
            print(f"[{q['id']:>2}] {outcome:<17} {cited or '-'}")

    with open(args.out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    Path(args.raw).write_text(json.dumps(raw, indent=2, ensure_ascii=False), encoding="utf-8")

    counts: dict[str, int] = {}
    for row in rows:
        counts[row["outcome"]] = counts.get(row["outcome"], 0) + 1
    print("\nSummary:", json.dumps(counts))
    print(f"Wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
