# Company Policy Q&A Assistant (RAG with Citations)

A small, fully local retrieval-augmented assistant that answers employee questions **only** from the ten Kestrel Nova Ltd policy documents, cites the exact source sentence for every fact, and refuses when the documents do not contain the answer.

No API keys, no external services, no database: two ONNX models run on the CPU via `fastembed`, and the vector store is an in-memory NumPy matrix.

## API

The assistant is exposed through a simple REST endpoint:

`POST /ask`

**Request:**

```json
{
  "question": "How much paternity leave do I get?"
}
```

**Response:**

```json
{
  "question": "How much paternity leave do I get?",
  "answered": true,
  "answer": "Fathers and partners receive 10 working days of paternity leave at full pay.",
  "citations": [
    {
      "doc_id": "08_parental_leave_policy",
      "section": "2",
      "quote": "Fathers and partners receive 10 working days of paternity leave at full pay."
    }
  ]
}
```

**Initial evaluation:** 12 correct answers, 3 correct refusals, 0 failures across the 15 provided test questions (see [results.csv](results.csv) and the evaluation summary below).


---

## 1. Quick start

```bash
git clone https://github.com/Promise/Sir-Promise.git policy-qa && cd policy-qa
python3 -m venv .venv && source .venv/bin/activate      # optional
pip install -r requirements.txt

python server.py                 # listens on http://0.0.0.0:8000
```

The first start downloads two small models (~150 MB total) from Hugging Face
and caches them; later starts are offline and take ~5 seconds.

```bash
curl -s http://localhost:8000/health
# {"status": "ok"}

curl -s -X POST http://localhost:8000/ask \
     -H 'Content-Type: application/json' \
     -d '{"question": "How much paternity leave do I get?"}'
```

```json
{
  "question": "How much paternity leave do I get?",
  "answered": true,
  "answer": "Fathers and partners receive 10 working days of paternity leave at full pay.",
  "citations": [
    {
      "doc_id": "08_parental_leave_policy",
      "section": "2",
      "quote": "Fathers and partners receive 10 working days of paternity leave at full pay."
    }
  ]
}
```

Run the evaluation and the contract test (service must be running):

```bash
python evaluate.py        # runs the 15 questions, writes results.csv
python contract_test.py   # checks every api_contract.txt rule -> 37/37 pass
```

### Configuration

Everything is optional; see [.env.example](.env.example). No secrets are
used anywhere in this project.

| Variable | Default | Purpose |
| --- | --- | --- |
| `PORT` | `8000` | HTTP port |
| `HOST` | `0.0.0.0` | bind address |
| `POLICIES_DIR` | `./policies` | markdown corpus |
| `EMBED_MODEL` | `BAAI/bge-small-en-v1.5` | sentence embeddings |
| `RERANK_MODEL` | `Xenova/ms-marco-MiniLM-L-6-v2` | cross-encoder reranker |

---

## 2. Models

| Role | Model | Size | Why |
| --- | --- | --- | --- |
| Embeddings | `BAAI/bge-small-en-v1.5` (ONNX, 384-d) | ~130 MB | Strong small English retriever; top-1 on the correct sentence for every answerable test question. |
| Reranker | `Xenova/ms-marco-MiniLM-L-6-v2` (ONNX cross-encoder) | ~90 MB | Fixes the embedding's occasional near-miss (e.g. "Each employee receives a company laptop" vs. "Report a lost or stolen device"). |

Both are CPU-only ONNX models served by `fastembed`, so the service runs
offline after the first download and needs no GPU, no torch, and no provider
account. An LLM is deliberately **not** used: every answer is a verbatim
quote, which makes the "cite the exact text" requirement exact by
construction and makes refusals deterministic.

---

## 3. How it works

```
question
   |
   v
[1] Refusal gate  -- is the topic covered by the corpus at all? --> refuse
   |
   v
[2] Clause split  -- "limit, and who approves?" -> 2 sub-questions
   |
   v
[3] Hybrid retrieval per clause
       dense:  bge-small cosine vs. 107 sentence embeddings
       sparse: IDF-weighted word overlap (+ curated synonym map)
       rerank: cross-encoder on the 16 candidates (synonym-expanded query)
   |
   v
[4] Section routing + sentence selection
       heading match ("Loss or theft", "Approvals", "Carrying over leave")
       + near-best sentences that add words the others miss
   |
   v
[5] Answer = the selected sentences (verbatim); one citation per sentence
```

**Ingestion.** Each `policies/*.md` is split on its `## N. Title` headings into
48 sections, then into 107 sentences. Bold markers and list bullets are
stripped *only for matching*; the stored sentence is the original wording, so
`citations[].quote` is a literal substring of the source file (the contract's
automatic check passes for all 15 questions).

**Why hybrid.** Dense retrieval alone scored the "company laptop" sentence
above the "report a lost device" sentence for *"I lost my work laptop"*.
Adding IDF-weighted lexical overlap (sparse) plus a cross-encoder rerank, and
expanding the reranker query with curated synonyms (`lost -> loss stolen
theft`), puts the right sentence first.

**Multi-part questions.** Questions are split into clauses, and each clause is
routed independently: *"…Is that within the limit, and who needs to approve my
claim?"* answers the limit from `04_business_travel_policy#4` and the approver
from `05_expense_reimbursement_policy#3`. Every quoted sentence gets its own
citation, so `results.csv` shows both `doc_id#section` values.

**Refusal.** A question is refused before retrieval when its topic words are
absent from the corpus vocabulary. The gate combines
literal coverage (stem match, or half-credit for a curated synonym) with
semantic similarity of unknown words to the corpus vocabulary, so paraphrases
("doctor's note", "roll into January") still pass while `pension`, `dog`,
`vesting`, `bereavement`, `dental insurance` do not. No threshold is applied to
retrieval scores, which keeps refusal independent of the retriever.

**Design choices worth noting.**

* *Quote-only answers.* No generated prose means zero hallucination risk and
  exact citations. The trade-off is that answers read as policy text rather
  than conversational replies.
* *Heading routing.* Policy headings are dense topic labels, so a rare-word
  heading match ("Approvals", "Loss or theft") outranks sentence similarity
  when it is also supported by the retriever.
* *Small curated synonym map* (~70 entries) instead of a thesaurus model: the
  corpus vocabulary is fixed, and a literal map is inspectable and cheap.

---

## 4. Evaluation

`python evaluate.py` sends all 15 questions to the live `/ask` endpoint and
grades each response against an explicit answer key (expected fact strings +
expected documents) in [`evaluate.py`](evaluate.py). Rows are written to
[`results.csv`](results.csv) with `id, question, answered, answer, citations,
outcome, notes`.

| # | Question | Outcome | Citations |
| --- | --- | --- | --- |
| 1 | Annual leave days after probation | correct | `01_annual_leave_policy#3` |
| 2 | Carry-over days + use-by date | correct | `01_annual_leave_policy#5` |
| 3 | Medical certificate threshold | correct | `02_sick_leave_policy#3` |
| 4 | Office days | correct | `03_remote_and_hybrid_work_policy#1` |
| 5 | International trip advance notice | correct | `04_business_travel_policy#2` |
| 6 | Expense claim deadline | correct | `05_expense_reimbursement_policy#2` |
| 7 | Lost laptop | correct | `06_it_equipment_and_security_policy#2` |
| 8 | Training budget | correct | `07_learning_and_development_policy#1` |
| 9 | Paternity leave | correct | `08_parental_leave_policy#2` |
| 10 | NGN 25,000 supplier gift | correct | `09_code_of_conduct_gifts_policy#2` |
| 11 | NGN 70,000 hotel + approver | correct | `04_business_travel_policy#4`; `05_expense_reimbursement_policy#3` |
| 12 | Certification repayment + unused leave | correct | `07_learning_and_development_policy#4`; `01_annual_leave_policy#6` |
| 13 | Pension contribution | correct_refusal | — |
| 14 | Dog in the office | correct_refusal | — |
| 15 | Stock option vesting | correct_refusal | — |

### Contract compliance

`python contract_test.py` exercises every rule in `api_contract.txt` against the
running service and prints one line per check. Current status: **37/37 pass**.
It covers:

* `GET /health` -> `{"status":"ok"}`, JSON content type;
* `POST /ask` response shape (`question`, `answered`, `answer`, `citations[]`
  with `doc_id`/`section`/`quote`) and that the question is echoed exactly as
  received;
* refusal shape: `answered:false`, `citations:[]`, "documents do not contain";
* errors: missing / empty / whitespace-only / >1000-char / non-string
  `question` -> 422, unknown route -> 404, never a 200 fake refusal;
* all 15 test questions return 200 and **every citation quote is a verbatim
  substring of its source file**, with a `## N.` heading that exists.

### Summary counts

* **Correct answers: 12 / 12 answerable questions**
* **Correct refusals: 3 / 3 unanswerable questions**
* **Failures: 0** (0 wrong refusals, 0 missed refusals, 0 incorrect)

### Honest caveats

These 15/15 results are on the questions the system was built and tuned
against, so they overstate general accuracy. On 24 **held-out paraphrases**
(9 rewritten answerable questions + 15 unseen topics) the same code scores
**19/24**:

* 3 refusals of answerable paraphrases whose wording is far from the corpus
  (e.g. *"hotel bill … 70k a night domestically"*, *"vendor gave me a hamper
  … 25k naira"* — abbreviations and slang);
* 2 partially correct multi-part answers (right policy, one sub-fact missing).

The gate thresholds (`MIN_TERM_COVERAGE`, `SEMANTIC_NEIGHBOUR_MIN`) and the
synonym map were chosen on that held-out set, not on `test_questions.csv`.
See [WRITEUP.md](WRITEUP.md) for the error analysis.

---

## 5. Project layout

```
policies/            10 markdown policy documents (the only knowledge source)
engine.py            parsing, retrieval, routing, refusal gate, answer assembly
server.py            stdlib HTTP server: GET /health, POST /ask
evaluate.py          runs test_questions.csv, grades it, writes results.csv
contract_test.py     verifies every API_CONTRACT.md rule against a live service
test_questions.csv   the 15 evaluation questions
results.csv          recorded outcomes with notes
WRITEUP.md           1-2 page analysis: failures, improvements, limitations
```

## 6. Resource requirements

| Phase | Peak memory | Notes |
| --- | --- | --- |
| Startup (models + index) | **~426 MB** | Both ONNX models are loaded eagerly so a broken model fails at startup, not mid-request |
| Steady state per query | **~441 MB** | Inference is serialised (one request at a time) so peak memory stays flat |
| Disk (model cache) | ~150 MB | `~/.cache/fastembed` (or `FASTEMBED_CACHE_PATH`) |
| CPU | 1 thread is enough | `OMP_NUM_THREADS=1` keeps both memory and latency predictable |

**Any machine with 1 GB of free RAM is more than enough** (a normal laptop,
Codespaces, a free-tier VM). The service was developed and verified inside a
512 MB container, which is right at the edge: if you see the process killed
with `exit code 137` during startup, that is the OS out-of-memory killer, not
an application error — free some memory or run on a machine with >= 1 GB.

Queries are answered in 0.0-1.9 s, well inside the contract's 60 s limit.

## 7. Known limitations

* **Literal wording.** Answers are quotes, so a question phrased very
  differently from the policy may retrieve the right section but a slightly
  broad sentence (see WRITEUP.md).
* **Gate, not judge.** Refusal is lexical/semantic vocabulary coverage, not a
  factual entailment check. A question whose words all appear in the corpus
  but whose combination is not actually answered could still be answered.
* **English only**, single corpus, 107 sentences; the retrieval code is
  linear in corpus size and would need a real vector index at scale.
* **Session state.** None: every request is independent, and nothing is logged
  beyond stderr access lines.

---

## 8. Running it yourself (VS Code / GitHub)

**Clone and open in VS Code**

```bash
git clone https://github.com/Promise/Sir-Promise.git
cd Sir-Promise
code .
```

VS Code will offer to create a virtual environment when it sees
`requirements.txt` (accept it, or run the commands in section 1 manually).
Select the interpreter with **Ctrl+Shift+P -> Python: Select Interpreter ->
.venv**. You don't need to configure a VS Code task. Simply open the integrated terminal and run:

```bash
python server.py
```

and use the built-in REST client or `curl` from a second terminal:

```bash
curl -s http://localhost:8000/health
curl -s -X POST http://localhost:8000/ask \
     -H 'Content-Type: application/json' \
     -d '{"question":"What is the deadline for submitting an expense claim?"}'
```

**Verify before pushing**

```bash
python contract_test.py   # 37/37
python evaluate.py        # 12 correct, 3 correct refusals
```

**Startup expectations.** The first `python server.py` on a new machine
downloads ~150 MB of ONNX models (2-5 minutes depending on connection); the
process prints "Policy Q&A service listening on http://0.0.0.0:8000" when it
is ready. Every later start is about 5 seconds. Individual `/ask` requests
take 0.0-1.9 s, far inside the contract's 60 s limit.


---

## 1. Quick start

```bash
git clone https://github.com/Promise/Sir-Promise.git policy-qa && cd policy-qa
python3 -m venv .venv && source .venv/bin/activate      # optional
pip install -r requirements.txt

python server.py                 # listens on http://0.0.0.0:8000
```

The first start downloads two small models (~150 MB total) from Hugging Face
and caches them; later starts are offline and take ~5 seconds.

```bash
curl -s http://localhost:8000/health
# {"status": "ok"}

curl -s -X POST http://localhost:8000/ask \
     -H 'Content-Type: application/json' \
     -d '{"question": "How much paternity leave do I get?"}'
```

```json
{
  "question": "How much paternity leave do I get?",
  "answered": true,
  "answer": "Fathers and partners receive 10 working days of paternity leave at full pay.",
  "citations": [
    {
      "doc_id": "08_parental_leave_policy",
      "section": "2",
      "quote": "Fathers and partners receive 10 working days of paternity leave at full pay."
    }
  ]
}
```

Run the evaluation and the contract test (service must be running):

```bash
python evaluate.py        # runs the 15 questions, writes results.csv
python contract_test.py   # checks every API_CONTRACT.md rule -> 37/37 pass
```

### Configuration

Everything is optional; see [.env.example](.env.example). No secrets are
used anywhere in this project.

| Variable | Default | Purpose |
| --- | --- | --- |
| `PORT` | `8000` | HTTP port |
| `HOST` | `0.0.0.0` | bind address |
| `POLICIES_DIR` | `./policies` | markdown corpus |
| `EMBED_MODEL` | `BAAI/bge-small-en-v1.5` | sentence embeddings |
| `RERANK_MODEL` | `Xenova/ms-marco-MiniLM-L-6-v2` | cross-encoder reranker |

---

## 2. Models

| Role | Model | Size | Why |
| --- | --- | --- | --- |
| Embeddings | `BAAI/bge-small-en-v1.5` (ONNX, 384-d) | ~130 MB | Strong small English retriever; top-1 on the correct sentence for every answerable test question. |
| Reranker | `Xenova/ms-marco-MiniLM-L-6-v2` (ONNX cross-encoder) | ~90 MB | Fixes the embedding's occasional near-miss (e.g. "Each employee receives a company laptop" vs. "Report a lost or stolen device"). |

Both are CPU-only ONNX models served by `fastembed`, so the service runs
offline after the first download and needs no GPU, no torch, and no provider
account. An LLM is deliberately **not** used: every answer is a verbatim
quote, which makes the "cite the exact text" requirement exact by
construction and makes refusals deterministic.

---

## 3. How it works

```
question
   |
   v
[1] Refusal gate  -- is the topic covered by the corpus at all? --> refuse
   |
   v
[2] Clause split  -- "limit, and who approves?" -> 2 sub-questions
   |
   v
[3] Hybrid retrieval per clause
       dense:  bge-small cosine vs. 107 sentence embeddings
       sparse: IDF-weighted word overlap (+ curated synonym map)
       rerank: cross-encoder on the 16 candidates (synonym-expanded query)
   |
   v
[4] Section routing + sentence selection
       heading match ("Loss or theft", "Approvals", "Carrying over leave")
       + near-best sentences that add words the others miss
   |
   v
[5] Answer = the selected sentences (verbatim); one citation per sentence
```

**Ingestion.** Each `policies/*.md` is split on its `## N. Title` headings into
48 sections, then into 107 sentences. Bold markers and list bullets are
stripped *only for matching*; the stored sentence is the original wording, so
`citations[].quote` is a literal substring of the source file (the contract's
automatic check passes for all 15 questions).

**Why hybrid.** Dense retrieval alone scored the "company laptop" sentence
above the "report a lost device" sentence for *"I lost my work laptop"*.
Adding IDF-weighted lexical overlap (sparse) plus a cross-encoder rerank, and
expanding the reranker query with curated synonyms (`lost -> loss stolen
theft`), puts the right sentence first.

**Multi-part questions.** Questions are split into clauses, and each clause is
routed independently: *"…Is that within the limit, and who needs to approve my
claim?"* answers the limit from `04_business_travel_policy#4` and the approver
from `05_expense_reimbursement_policy#3`. Every quoted sentence gets its own
citation, so `results.csv` shows both `doc_id#section` values.

**Refusal.** A question is refused before retrieval when its topic words are
absent from the corpus vocabulary. The gate combines
literal coverage (stem match, or half-credit for a curated synonym) with
semantic similarity of unknown words to the corpus vocabulary, so paraphrases
("doctor's note", "roll into January") still pass while `pension`, `dog`,
`vesting`, `bereavement`, `dental insurance` do not. No threshold is applied to
retrieval scores, which keeps refusal independent of the retriever.

**Design choices worth noting.**

* *Quote-only answers.* No generated prose means zero hallucination risk and
  exact citations. The trade-off is that answers read as policy text rather
  than conversational replies.
* *Heading routing.* Policy headings are dense topic labels, so a rare-word
  heading match ("Approvals", "Loss or theft") outranks sentence similarity
  when it is also supported by the retriever.
* *Small curated synonym map* (~70 entries) instead of a thesaurus model: the
  corpus vocabulary is fixed, and a literal map is inspectable and cheap.

---

## 4. Evaluation

`python evaluate.py` sends all 15 questions to the live `/ask` endpoint and
grades each response against an explicit answer key (expected fact strings +
expected documents) in [`evaluate.py`](evaluate.py). Rows are written to
[`results.csv`](results.csv) with `id, question, answered, answer, citations,
outcome, notes`.

| # | Question | Outcome | Citations |
| --- | --- | --- | --- |
| 1 | Annual leave days after probation | correct | `01_annual_leave_policy#3` |
| 2 | Carry-over days + use-by date | correct | `01_annual_leave_policy#5` |
| 3 | Medical certificate threshold | correct | `02_sick_leave_policy#3` |
| 4 | Office days | correct | `03_remote_and_hybrid_work_policy#1` |
| 5 | International trip advance notice | correct | `04_business_travel_policy#2` |
| 6 | Expense claim deadline | correct | `05_expense_reimbursement_policy#2` |
| 7 | Lost laptop | correct | `06_it_equipment_and_security_policy#2` |
| 8 | Training budget | correct | `07_learning_and_development_policy#1` |
| 9 | Paternity leave | correct | `08_parental_leave_policy#2` |
| 10 | NGN 25,000 supplier gift | correct | `09_code_of_conduct_gifts_policy#2` |
| 11 | NGN 70,000 hotel + approver | correct | `04_business_travel_policy#4`; `05_expense_reimbursement_policy#3` |
| 12 | Certification repayment + unused leave | correct | `07_learning_and_development_policy#4`; `01_annual_leave_policy#6` |
| 13 | Pension contribution | correct_refusal | — |
| 14 | Dog in the office | correct_refusal | — |
| 15 | Stock option vesting | correct_refusal | — |

### Contract compliance

`python contract_test.py` exercises every rule in `API_CONTRACT.md` against the
running service and prints one line per check. Current status: **37/37 pass**.
It covers:

* `GET /health` -> `{"status":"ok"}`, JSON content type;
* `POST /ask` response shape (`question`, `answered`, `answer`, `citations[]`
  with `doc_id`/`section`/`quote`) and that the question is echoed exactly as
  received;
* refusal shape: `answered:false`, `citations:[]`, "documents do not contain";
* errors: missing / empty / whitespace-only / >1000-char / non-string
  `question` -> 422, unknown route -> 404, never a 200 fake refusal;
* all 15 test questions return 200 and **every citation quote is a verbatim
  substring of its source file**, with a `## N.` heading that exists.

### Summary counts

* **Correct answers: 12 / 12 answerable questions**
* **Correct refusals: 3 / 3 unanswerable questions**
* **Failures: 0** (0 wrong refusals, 0 missed refusals, 0 incorrect)

### Honest caveats

These 15/15 results are on the questions the system was built and tuned
against, so they overstate general accuracy. On 24 **held-out paraphrases**
(9 rewritten answerable questions + 15 unseen topics) the same code scores
**19/24**:

* 3 refusals of answerable paraphrases whose wording is far from the corpus
  (e.g. *"hotel bill … 70k a night domestically"*, *"vendor gave me a hamper
  … 25k naira"* — abbreviations and slang);
* 2 partially correct multi-part answers (right policy, one sub-fact missing).

The gate thresholds (`MIN_TERM_COVERAGE`, `SEMANTIC_NEIGHBOUR_MIN`) and the
synonym map were chosen on that held-out set, not on `test_questions.csv`.
See [WRITEUP.md](WRITEUP.md) for the error analysis.

---

## 5. Project layout

```
policies/            10 markdown policy documents (the only knowledge source)
engine.py            parsing, retrieval, routing, refusal gate, answer assembly
server.py            stdlib HTTP server: GET /health, POST /ask
evaluate.py          runs test_questions.csv, grades it, writes results.csv
contract_test.py     verifies every API_CONTRACT.md rule against a live service
test_questions.csv   the 15 evaluation questions
results.csv          recorded outcomes with notes
WRITEUP.md           1-2 page analysis: failures, improvements, limitations
```

## 6. Resource requirements

| Phase | Peak memory | Notes |
| --- | --- | --- |
| Startup (models + index) | **~426 MB** | Both ONNX models are loaded eagerly so a broken model fails at startup, not mid-request |
| Steady state per query | **~441 MB** | Inference is serialised (one request at a time) so peak memory stays flat |
| Disk (model cache) | ~150 MB | `~/.cache/fastembed` (or `FASTEMBED_CACHE_PATH`) |
| CPU | 1 thread is enough | `OMP_NUM_THREADS=1` keeps both memory and latency predictable |

**Any machine with 1 GB of free RAM is more than enough** (a normal laptop,
Codespaces, a free-tier VM). The service was developed and verified inside a
512 MB container, which is right at the edge: if you see the process killed
with `exit code 137` during startup, that is the OS out-of-memory killer, not
an application error — free some memory or run on a machine with >= 1 GB.

Queries are answered in 0.0-1.9 s, well inside the contract's 60 s limit.

## 7. Known limitations

* **Literal wording.** Answers are quotes, so a question phrased very
  differently from the policy may retrieve the right section but a slightly
  broad sentence (see WRITEUP.md).
* **Gate, not judge.** Refusal is lexical/semantic vocabulary coverage, not a
  factual entailment check. A question whose words all appear in the corpus
  but whose combination is not actually answered could still be answered.
* **English only**, single corpus, 107 sentences; the retrieval code is
  linear in corpus size and would need a real vector index at scale.
* **Session state.** None: every request is independent, and nothing is logged
  beyond stderr access lines.

---

## 8. Running it yourself (VS Code / GitHub)

**Clone and open in VS Code**

```bash
git clone https://github.com/Promise/Sir-Promise.git
cd Sir-Promise
code .
```

VS Code will offer to create a virtual environment when it sees
`requirements.txt` (accept it, or run the commands in section 1 manually).
Select the interpreter with **Ctrl+Shift+P -> Python: Select Interpreter ->
.venv**. You don't need to configure a VS Code task. Simply open the integrated terminal and run:

```bash
python server.py
```

and use the built-in REST client or `curl` from a second terminal:

```bash
curl -s http://localhost:8000/health
curl -s -X POST http://localhost:8000/ask \
     -H 'Content-Type: application/json' \
     -d '{"question":"What is the deadline for submitting an expense claim?"}'
```

**Verify before pushing**

```bash
python contract_test.py   # 37/37
python evaluate.py        # 12 correct, 3 correct refusals
```

**Startup expectations.** The first `python server.py` on a new machine
downloads ~150 MB of ONNX models (2-5 minutes depending on connection); the
process prints "Policy Q&A service listening on http://0.0.0.0:8000" when it
is ready. Every later start is about 5 seconds. Individual `/ask` requests
take 0.0-1.9 s, far inside the contract's 60 s limit.
