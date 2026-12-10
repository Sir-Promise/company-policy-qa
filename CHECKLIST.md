# Requirements checklist — verified against the actual repo

Every row below was executed or inspected, not assumed. "Evidence" tells you
where to look or what to run to confirm it yourself.

## Deliverables (from the project brief)

| Requirement | Status | Evidence |
| --- | --- | --- |
| Public Git repository | ⚠️ **Needs you** — repo is committed locally with 2 commits, no remote yet | `git log --oneline` |
| Service answers from the 10 policy docs only | ✅ | `engine.py` loads `policies/*.md`; no other knowledge source |
| Every answer cites its source document | ✅ | Each response citation has `doc_id`, `section`, `quote` |
| Refuses when the docs don't contain the answer | ✅ | Q13/14/15 → `answered:false`, `citations:[]` |
| REST endpoint `POST /ask` per API_CONTRACT.md | ✅ | `contract_test.py` → 37/37 checks pass |
| Run the assistant on the 15 test questions | ✅ | `evaluate.py` → writes `results.csv` |
| Report correct answers / correct refusals / failures | ✅ | results.csv + README summary: 12 / 3 / 0 |
| `results.csv` with exact required columns and outcomes | ✅ | Header: `id,question,answered,answer,citations,outcome,notes` |
| README: setup, models, design choices, summary counts | ✅ | `README.md` sections 1–4 |
| No API keys anywhere (incl. git history) | ✅ | `git grep`-equivalent scan clean; local-only ONNX models |
| `.env.example` present | ✅ | file exists |

## API contract rules (all machine-checked by `contract_test.py`)

| Rule | Status |
| --- | --- |
| Listens on port 8000 by default | ✅ verified |
| Port configurable via env var | ✅ verified with `PORT=8123` |
| JSON request/response content type | ✅ |
| Responds within 60 s | ✅ worst measured 1.9 s |
| `GET /health` → `{"status":"ok"}` | ✅ |
| `question` required, 1–1000 chars, string | ✅ |
| Echoes `question` exactly as received | ✅ (fixed this round — was trimming before echo) |
| Answered: `answered:true`, answer, ≥1 citation | ✅ |
| Refused: `answered:false`, short statement, `citations:[]` | ✅ |
| Citation `doc_id` = filename without `.md` | ✅ |
| Citation `section` = top-level heading number | ✅ checked against `## N.` headings |
| Citation `quote` verbatim in source (markdown ignored) | ✅ all 16 quotes verified as substrings |
| Bad input → 422/400 with `{"error": ...}`, never 200+false | ✅ |
| Unknown route → 404 | ✅ |

## Optional deliverables

| Item | Status |
| --- | --- |
| 1–2 page write-up | ✅ `WRITEUP.md` (failures, improvements, limitations) |
| 2–3 minute demo video | ❌ not made — see "what to do next" |

## Known honest gaps

1. **No remote / public repo yet.** That is the only blocking deliverable.
2. **No demo video** (optional).
3. **Held-out accuracy is 19/24**, not 15/15 — the 15/15 is on the tuning set.
   This is stated plainly in README section 4 and WRITEUP.md.
4. **`api_contract.txt` and `policies.zip`** are committed as reference
   material. They are the assessment's own files; keep or delete as you prefer.
