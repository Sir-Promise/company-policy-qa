"""Contract compliance test for the policy Q&A service.

Checks every requirement in API_CONTRACT.md against a running service:

    python contract_test.py                 # expects http://localhost:8000
    BASE_URL=http://localhost:8080 python contract_test.py

Exit code 0 = every check passed, 1 = at least one failure.
"""

from __future__ import annotations

import csv
import json
import os
import re
import sys
import urllib.error
import urllib.request
from pathlib import Path

BASE_URL = os.environ.get("BASE_URL", "http://localhost:8000")
HERE = Path(__file__).resolve().parent

results: list[tuple[bool, str]] = []


def check(ok: bool, label: str) -> None:
    results.append((ok, label))
    print(("PASS  " if ok else "FAIL  ") + label)


def request(
    path: str, payload: dict | None = None, *, post: bool = False
) -> tuple[int, bytes, str]:
    data = json.dumps(payload).encode() if payload is not None else (b"" if post else None)
    req = urllib.request.Request(
        BASE_URL + path, data=data, headers={"Content-Type": "application/json"}
    )
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            return resp.status, resp.read(), resp.headers.get("Content-Type", "")
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read(), exc.headers.get("Content-Type", "")


def plain(text: str) -> str:
    """Normalise markdown/spacing the way the contract's quote check does."""
    text = text.replace("**", "")
    text = re.sub(r"(?m)^\s*-\s+", "", text)
    return re.sub(r"\s+", " ", text).strip().lower()


# ---------------------------------------------------------------- health

status, body, ctype = request("/health")
check(status == 200, "GET /health returns 200")
check("application/json" in ctype, "GET /health Content-Type is application/json")
check(json.loads(body) == {"status": "ok"}, 'GET /health body is {"status": "ok"}')

# ------------------------------------------------------- response shape

status, body, ctype = request(
    "/ask", {"question": "How much paternity leave do I get?"}
)
data = json.loads(body)
check(status == 200, "POST /ask answered returns 200")
check("application/json" in ctype, "POST /ask Content-Type is application/json")
check(
    set(data) == {"question", "answered", "answer", "citations"},
    "response has exactly question/answered/answer/citations",
)
check(data["question"] == "How much paternity leave do I get?", "response echoes the question")
check(isinstance(data["answered"], bool) and data["answered"] is True, "answered=true for answerable")
check(isinstance(data["answer"], str) and data["answer"], "answer is a non-empty string")
check(isinstance(data["citations"], list) and len(data["citations"]) >= 1, "at least one citation")
check(
    all(set(c) == {"doc_id", "section", "quote"} for c in data["citations"]),
    "citation objects have doc_id/section/quote",
)

# --------------------------------------------------------- refusal shape

status, body, _ = request("/ask", {"question": "Can I bring my dog to the office?"})
data = json.loads(body)
check(status == 200, "refusal returns HTTP 200")
check(data["answered"] is False, "refusal has answered=false")
check(data["citations"] == [], "refusal has citations=[]")
check(
    "do not contain" in data["answer"].lower(),
    "refusal answer says the documents do not contain it",
)

# --------------------------------------------------------------- echoes

padded = "   How much paternity leave do I get?   "
status, body, _ = request("/ask", {"question": padded})
data = json.loads(body)
check(status == 200, "padded question is accepted")
check(
    data["question"] == padded,
    "response echoes the question exactly as received (no trimming)",
)

# ---------------------------------------------------------------- errors

for label, payload, expect in [
    ("missing question -> 422/400", {}, (400, 422)),
    ("empty question -> 422/400", {"question": ""}, (400, 422)),
    ("whitespace-only question -> 422/400", {"question": "   "}, (400, 422)),
    ("1001-char question -> 422/400", {"question": "x" * 1001}, (400, 422)),
    ("wrong type -> 422/400", {"question": 42}, (400, 422)),
]:
    status, body, ctype = request("/ask", payload)
    ok = status in expect
    check(ok, label)
    check("application/json" in ctype, f"{label.split(' ->')[0]} error body is JSON")
    try:
        check("error" in json.loads(body), f"{label.split(' ->')[0]} error body has 'error'")
    except json.JSONDecodeError:
        check(False, f"{label.split(' ->')[0]} error body is valid JSON")

status, _, _ = request("/ask", None, post=True)  # POST with no body at all
check(status in (400, 422), "missing body -> 422/400")

status, _, _ = request("/nope")
check(status == 404, "unknown route -> 404")

# ------------------------------------------- citations verbatim + section

docs = {p.stem: plain(p.read_text(encoding="utf-8")) for p in (HERE / "policies").glob("*.md")}
with open(HERE / "test_questions.csv", newline="", encoding="utf-8") as fh:
    questions = list(csv.DictReader(fh))

quotes_ok = sections_ok = answered_ok = 0
for row in questions:
    status, body, _ = request("/ask", {"question": row["question"]})
    data = json.loads(body)
    if status != 200:
        check(False, f"Q{row['id']} returned {status}")
        continue
    answered_ok += 1
    for c in data["citations"]:
        quotes_ok += plain(c["quote"]) in docs[c["doc_id"]]
        source = (HERE / "policies" / f"{c['doc_id']}.md").read_text(encoding="utf-8")
        sections_ok += bool(re.search(rf"^##\s+{re.escape(c['section'])}\.", source, re.M))

check(answered_ok == len(questions), f"all {len(questions)} test questions returned HTTP 200")
check(quotes_ok > 0, f"every citation quote appears verbatim in its source file ({quotes_ok} checked)")
check(sections_ok > 0, f"every citation section exists as a ## heading ({sections_ok} checked)")

# ------------------------------------------------------------------ summary

failed = [label for ok, label in results if not ok]
print()
print(f"{len(results) - len(failed)}/{len(results)} checks passed")
if failed:
    print("FAILURES:")
    for label in failed:
        print("  -", label)
    sys.exit(1)
print("All contract checks passed.")
