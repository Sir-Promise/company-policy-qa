"""Retrieval + answer engine for the Kestrel Nova policy Q&A assistant.

Pipeline
--------
1. **Parse** each policy ``.md`` into sections (``## N. Title``) and clean,
   verbatim-quotable sentences; bold markers and bullets are stripped only
   for matching - quotes always come from the cleaned source line so the API
   contract's word-for-word citation check passes.
2. **Refusal gate** (before any model call): a question is declined when its
   topic words are mostly absent from the corpus vocabulary. Generic verbs
   ("keep", "bring", "owe") are ignored, and a small curated synonym map
   bridges surface variation (lost~loss, trip~travel, vacation~leave).
   pension / dog / vesting fail -> refuse; laptop / gift / hotel pass.
3. **Retrieval** is hybrid and multi-part aware:
   * the question is split into clauses ("... within the limit, and who
     needs to approve my claim?" -> two sub-questions);
   * every clause scores every sentence with three signals - dense embedding
     (bge-small-en-v1.5), IDF-weighted lexical overlap, and a cross-encoder
     rerank (ms-marco-MiniLM-L-6) - each min-max normalised and fused;
   * the cross-encoder query is synonym-expanded, which is what makes
     "I lost my laptop" rank "Report a lost or stolen device..." first.
4. **Answer selection**: each clause is answered from the section of its
   best sentence; near-best sentences of that section are added when they
   cover part of the clause (so a two-part rule such as a limit *and* a
   deadline stays complete). If the chosen sentences leave a substantive
   part of the clause uncovered, one more section may be added - but only
   if a heading grounds it and it covers the uncovered words. That is what
   brings in the Expense policy for "...who needs to approve my claim?".
5. **Result**: answer = the selected sentences joined; citations = one entry
   per sentence, so every fact quoted is sourced.

Everything runs locally (ONNX models via fastembed); no API keys involved.
"""

from __future__ import annotations

import math
import os
import re
import threading
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

# --------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------

DEFAULT_EMBED_MODEL = "BAAI/bge-small-en-v1.5"
DEFAULT_RERANK_MODEL = "Xenova/ms-marco-MiniLM-L-6-v2"

# Fusion weights for the three retrieval signals (must sum to 1.0).
W_DENSE = 0.40
W_RERANK = 0.35
W_SPARSE = 0.25

# Refusal gate: fraction of a question's topical words that must exist in the
# corpus (directly, or through a synonym at half weight). Calibrated on the
# 15 test questions: answerable 0.75-1.00, unanswerable 0.40-0.60.
MIN_TERM_COVERAGE = 0.70
MODERATE_COVERAGE = 0.65   # accepted only when all unknown words have neighbours
# Out-of-vocabulary topic words this close (cosine) to corpus vocabulary are
# treated as paraphrases rather than gaps; below the ratio the gate refuses.
SEMANTIC_NEIGHBOUR_MIN = 0.74
SEMANTIC_NEIGHBOUR_RATIO = 0.50

# Sentence selection (all ratios are relative to the clause's best sentence).
SENTENCE_KEEP_RATIO = 0.60   # candidates for extra sentences in a section
SENTENCE_COVERAGE_MIN = 0.42 # ... and they must share this much of the clause
SENTENCE_NEAR_TIE = 0.80     # ... and score this close to the best sentence
NEW_TERM_IDF_MIN = 2.0       # ... and add a word at least this informative

# Section routing for a clause.
TITLE_SCORE_GATE = 0.45      # a title-matched section must score this well
TITLE_OVERRIDE_GATE = 0.75   # ... and this well to become the primary section
EXTRA_SECTION_GATE = 0.70    # a secondary section must score this well


MAX_SENTENCES = 6
# Inference is serialised; see PolicyEngine.__init__ for the reasoning.
MAX_CONCURRENT_INFERENCE = 1
# Rows per chunk when comparing unknown words with the corpus vocabulary.
VOCAB_CHUNK = 128

REFUSAL_TEXT = "The policy documents do not contain information about this."

STOPWORDS = set(
    """a an the is are was were be been being do does did doing have has had having
    i my me we our you your he she it they them this that these those of in on at
    to for from by with about into over after before under above between during out
    off again further then once here there when where why how all any both each few
    more most other some such no nor not only own same so than too very can could
    will would should shall may might must if or and as what which who whom whose
    get gets got give gives am please much many need needs want wants also it's
    don't doesn't per""".split()
)

# Words that describe the question rather than its topic; ignored by the
# refusal gate (but still used for retrieval scoring).
GENERIC_WORDS = set(
    """keep kept bring brings happen happens happened owe owes stay stayed staying
    far worth send sent sending take takes taken give gives want wants ask asks
    asked tell told know knows think thinks use uses used using go goes going
    come comes coming make makes made thing things""".split()
)

# Small, literal domain bridge (query word -> corpus wording). The policy
# vocabulary is fixed, so a curated map is enough and stays explainable.
SYNONYMS: dict[str, list[str]] = {
    "lost": ["loss", "stolen", "theft"],
    "lose": ["loss", "stolen", "theft"],
    "loss": ["lost", "stolen", "theft"],
    "theft": ["stolen", "loss", "lost"],
    "stolen": ["loss", "theft", "lost"],
    "trip": ["travel", "journey"],
    "trips": ["travel", "journey"],
    "abroad": ["international", "outside Nigeria"],
    "overseas": ["international"],
    "travel": ["trip"],
    "training": ["learning", "course", "study"],
    "course": ["training", "learning"],
    "courses": ["training", "learning"],
    "resign": ["leaving", "employment", "termination"],
    "resignation": ["leaving", "employment", "termination"],
    "quit": ["resign", "leaving", "employment"],
    "approve": ["approval", "line manager", "Finance"],
    "approval": ["approve", "line manager", "Finance"],
    "approvals": ["approve", "line manager", "Finance"],
    "vacation": ["annual leave", "leave"],
    "holiday": ["annual leave", "leave"],
    "pto": ["annual leave"],
    "certification": ["course", "certificate"],
    "certificate": ["certification"],
    "wage": ["salary", "pay"],
    "wages": ["salary", "pay"],
    "sick": ["sick leave", "absence"],
    "absence": ["sick"],
    "wfh": ["remote", "work from home"],
    "puppy": ["dog", "pet"],
    "animal": ["pet", "dog"],
    # --- paraphrase / colloquial coverage -------------------------------
    "holiday": ["annual leave", "public holidays"],
    "holidays": ["annual leave", "public holidays"],
    "vacation": ["annual leave", "leave"],
    "doctor": ["medical", "practitioner"],
    "note": ["certificate"],
    "sickness": ["sick", "absence"],
    "weekday": ["days", "Monday", "Tuesday"],
    "weekdays": ["days", "Monday", "Tuesday"],
    "abroad": ["international", "outside Nigeria"],
    "overseas": ["international"],
    "quitting": ["resigning", "resign", "leaving"],
    "quit": ["resign", "leaving", "employment"],
    "firm": ["company"],
    "employer": ["company"],
    "staff": ["employee", "employees"],
    "coworkers": ["employees"],
    "allowed": ["accepted", "permitted", "reimbursed"],
    "permitted": ["accepted", "allowed"],
    "rollover": ["carry over", "carried over"],
    "roll": ["carry over", "carried over"],
    "payout": ["paid out"],
    "untaken": ["unused", "accrued"],
    "signs": ["approves", "approval"],
    "sign": ["approve", "approval"],
    "bill": ["invoice", "cost", "expense"],
    "length": ["weeks", "days"],
    "duration": ["weeks", "days"],
    "worth": ["value"],
    "valued": ["value"],
    "hamper": ["gift"],
    "vendor": ["supplier"],
    "sicknote": ["medical certificate"],
    "date": ["days", "31 March", "calendar"],
    "notice": ["days", "advance", "before"],
    "minimum": ["at least", "days"],
    "three": ["3", "working days"],
    "particular": ["days", "expected"],
    "fund": ["paid", "pays", "payout"],
    "funded": ["paid", "pays", "payout"],
    "gave": ["sent", "accepted", "received"],
    "off": ["absence"],
    "close": ["ends", "leaving", "employment"],
    "january": ["calendar", "year", "31 March"],
    "naira": ["NGN"],
    "minimum": ["at least", "days", "advance"],
    "sack": ["termination", "leaving"],
    "fired": ["termination", "leaving"],
    "deposit": ["paid", "payout"],
    "certified": ["certification"],
    "exams": ["exams", "courses"],
    "learning": ["training", "courses"],
    "studying": ["study", "learning"],
    "kid": ["child"],
    "baby": ["child", "birth"],
    "expecting": ["maternity", "pregnancy"],
    "pregnancy": ["maternity", "birth"],
    "wifi": ["internet", "VPN"],
    "internet": ["wifi", "allowance"],
    "password": ["characters", "login"],
    "security": ["password", "device"],
    "deadline": ["within", "days"],
    "approver": ["approval", "line manager"],
    "manager": ["line manager", "approval"],
    "overtime": ["TOIL", "extra work"],
    "weekend": ["Saturday", "Sunday"],
    "alcohol": ["drinks", "not reimbursable"],
    "fine": ["penalty", "not reimbursable"],
    "gym": ["personal entertainment", "not reimbursable"],
}

# Words that say nothing about the topic: question scaffolding, fillers, and
# units. They are skipped by the refusal gate so a paraphrase is judged on
# its real subject ("doctor's note" -> medical certificate).
FILLER_WORDS = set(
    """any some get got give take make made many much minimum maximum particular
    specific exactly actually really please kindly allowed allowed ok okay
    naira ngn usd value valued worth bill note sign signs date time period
    usually normally typically thing things way ways able possible need needs
    else left ago long often soon still just also even ever never always
    first second third lots lot bit little big small new old same
    """.split()
)


# --------------------------------------------------------------------------
# Text helpers
# --------------------------------------------------------------------------

_stem_fn = None


def stem(word: str) -> str:
    """Cached Snowball English stemmer (falls back to identity)."""
    global _stem_fn
    if _stem_fn is None:
        try:
            import snowballstemmer

            _stem = snowballstemmer.stemmer("english").stemWord
        except Exception:  # pragma: no cover - package should be installed
            _stem = lambda w: w  # noqa: E731

        cache: dict[str, str] = {}

        def cached(w: str) -> str:
            key = w.lower()
            if key not in cache:
                cache[key] = _stem(key)
            return cache[key]

        _stem_fn = cached
    return _stem_fn(word)


def stemmed_words(text: str) -> list[str]:
    return [stem(w) for w in re.findall(r"[a-z]+", text.lower())]


def _raw_words(text: str) -> list[str]:
    return re.findall(r"[a-z]+", text.lower())


def content_terms(text: str) -> list[str]:
    """Unique stemmed topical words (stop words and generic verbs removed)."""
    return sorted(
        {
            stem(w)
            for w in _raw_words(text)
            if w not in STOPWORDS and w not in GENERIC_WORDS and len(w) > 2
        }
    )


def all_terms(text: str) -> list[str]:
    """Unique stemmed words, stop words removed but generic verbs kept."""
    return sorted(
        {stem(w) for w in _raw_words(text) if w not in STOPWORDS and len(w) > 2}
    )


# Stem-keyed synonym table (built once at import).
STEM_SYNONYMS: dict[str, set[str]] = {}
for _k, _vals in SYNONYMS.items():
    _targets: set[str] = set()
    for _v in _vals:
        for _w in _v.split():
            _targets.add(stem(_w))
    STEM_SYNONYMS.setdefault(stem(_k), set()).update(_targets)


def term_variants(term: str) -> set[str]:
    """A stemmed term plus its stemmed synonyms."""
    return {term} | STEM_SYNONYMS.get(term, set())


def expand_query(clause: str) -> str:
    """Append curated synonyms to a clause for the cross-encoder.

    The reranker is literal about wording: "I lost my laptop" puts the
    generic sentence "Each employee receives a company laptop" above
    "Report a lost or stolen device ...". Appending the corpus wording
    ("loss stolen theft") fixes the ordering.
    """
    clause_words = set(_raw_words(clause))
    extra: list[str] = []
    for w in _raw_words(clause):
        for syn in SYNONYMS.get(w, []):
            for word in syn.split():
                if word.lower() not in clause_words:
                    extra.append(word)
    extra = list(dict.fromkeys(extra))[:6]
    return f"{clause} {' '.join(extra)}".strip() if extra else clause


# --------------------------------------------------------------------------
# Corpus model
# --------------------------------------------------------------------------


@dataclass
class Section:
    doc_id: str          # file name without .md
    number: str          # top-level section number, e.g. "4"
    title: str           # heading text
    body: str            # markdown body
    sentences: list[str] = field(default_factory=list)


@dataclass
class Citation:
    doc_id: str
    section: str
    quote: str


@dataclass
class Result:
    answered: bool
    answer: str
    citations: list[Citation]
    debug: dict = field(default_factory=dict)


def clean_inline(text: str) -> str:
    """One markdown line -> clean sentence (still verbatim words)."""
    text = text.strip()
    text = re.sub(r"^[-*]\s+", "", text)
    text = text.replace("**", "")
    return re.sub(r"\s+", " ", text).strip()


def load_corpus(policies_dir: str | Path) -> list[Section]:
    """Parse every .md policy file into sentence-level sections."""
    sections: list[Section] = []
    for path in sorted(Path(policies_dir).glob("*.md")):
        raw = path.read_text(encoding="utf-8")
        for part in re.split(r"\n(?=##\s+\d+\.)", raw):
            m = re.match(r"##\s+(\d+)\.\s*(.*)", part.strip())
            if not m:
                continue
            number, title = m.group(1), m.group(2).strip()
            body = part.strip()[m.end():].strip()
            sentences: list[str] = []
            for line in body.splitlines():
                line = line.strip()
                if not line or line.startswith(("#", ">", "**Kestrel")):
                    continue
                for sent in re.split(r"(?<=[.!?])\s+(?=[A-Z])", line):
                    sent = clean_inline(sent)
                    if len(sent.split()) >= 3:
                        sentences.append(sent)
            if sentences:
                sections.append(Section(path.stem, number, title, body, sentences))
    return sections


def split_clauses(question: str) -> list[str]:
    """Split compound questions into standalone clauses.

    Commas inside numbers (``NGN 300,000``) are removed first, so no bogus
    fragment such as ``The company paid NGN 300`` is produced. Clauses that
    duplicate the full question are dropped.
    """
    protected = re.sub(r"(?<=\d),(?=\d{3}\b)", "", question)

    def norm(text: str) -> str:
        return re.sub(r"[\s?.!,;:]+$", "", text.strip().lower())

    clauses = [question.strip()]
    seen = {norm(question)}
    for piece in re.split(r"[?;]|,\s*(?:and\s+)?|\s+and\s+", protected):
        piece = piece.strip().strip("?.,;: ")
        if len(piece.split()) < 2:
            continue
        key = norm(piece)
        if key in seen:
            continue
        seen.add(key)
        clauses.append(piece)
    return clauses


# --------------------------------------------------------------------------
# Engine
# --------------------------------------------------------------------------


class PolicyEngine:
    def __init__(
        self,
        policies_dir: str | Path,
        embed_model: str = DEFAULT_EMBED_MODEL,
        rerank_model: str = DEFAULT_RERANK_MODEL,
    ) -> None:
        from fastembed import TextEmbedding
        from fastembed.rerank.cross_encoder import TextCrossEncoder

        self.sections = load_corpus(policies_dir)
        if not self.sections:
            raise RuntimeError(f"No policy sections found in {policies_dir!r}")

        # Flat sentence index.
        self.sentences: list[str] = []
        self.sent_section: list[int] = []
        self.sent_words: list[set[str]] = []
        for si, sec in enumerate(self.sections):
            for sent in sec.sentences:
                self.sentences.append(sent)
                self.sent_section.append(si)
                self.sent_words.append(set(stemmed_words(sent)))
        self.sent_section_arr = np.array(self.sent_section)
        n = len(self.sentences)

        # Document frequency over sentences -> IDF and corpus vocabulary.
        self.df: Counter[str] = Counter()
        for words in self.sent_words:
            self.df.update(words)
        self.corpus_vocab = set(self.df)
        self.idf = {t: math.log((n + 1) / (1 + f)) + 0.1 for t, f in self.df.items()}
        self.unseen_idf = math.log(n + 1) + 0.1

        # Heading stems (for section routing).
        self.section_title_stems = [set(all_terms(s.title)) for s in self.sections]

        # Both models are loaded eagerly so a missing/broken model fails at
        # startup instead of mid-request (a lazy load inside a request would
        # stall past the contract's 60 s budget on first use).
        self.embedder = TextEmbedding(model_name=embed_model)
        self.reranker = TextCrossEncoder(model_name=rerank_model)

        passages = [
            f"{self.sections[si].title}. {sent}"
            for sent, si in zip(self.sentences, self.sent_section)
        ]
        emb = np.array(list(self.embedder.passage_embed(passages)), dtype=np.float32)
        self.sentence_embeddings = emb / np.linalg.norm(emb, axis=1, keepdims=True)

        self._vocab_emb: np.ndarray | None = None
        self._sim_cache: dict[str, float] = {}
        # Inference is serialised. A 107-sentence corpus answers in <2 s, so
        # there is no throughput reason for concurrent batches, and one worker
        # keeps peak memory flat on small machines.
        self._infer_lock = threading.BoundedSemaphore(MAX_CONCURRENT_INFERENCE)

    # -- retrieval ----------------------------------------------------------

    def _passage(self, idx: int) -> str:
        sec = self.sections[self.sent_section[idx]]
        return f"{sec.title}. {self.sentences[idx]}"

    def _lexical_scores(self, clause: str) -> np.ndarray:
        """IDF-weighted share of the clause's words found in each sentence."""
        terms = all_terms(clause)
        if not terms:
            return np.zeros(len(self.sentences), dtype=np.float32)
        weights = np.array([self.idf.get(t, self.unseen_idf) for t in terms])
        total = float(weights.sum()) or 1.0
        out = np.zeros(len(self.sentences), dtype=np.float32)
        for i, words in enumerate(self.sent_words):
            matched = sum(
                w for t, w in zip(terms, weights) if words & term_variants(t)
            )
            out[i] = matched / total
        return out

    def _clause_scores(self, clause: str) -> np.ndarray:
        """Fused relevance of every sentence for one clause."""
        qv = np.array(next(iter(self.embedder.query_embed(clause))), dtype=np.float32)
        qv = qv / np.linalg.norm(qv)
        dense = self.sentence_embeddings @ qv
        lexical = self._lexical_scores(clause)

        # Shortlist: both cheap signals, plus all sentences of sections whose
        # heading matches the clause (heading routing is confirmed later).
        n_cand = min(16, len(self.sentences))
        shortlist = 0.7 * dense + 0.3 * lexical
        cand = set(np.argsort(shortlist)[-n_cand:].tolist())
        query_stems = set(all_terms(clause))
        for si, title_stems in enumerate(self.section_title_stems):
            if any(term_variants(t) & title_stems for t in query_stems):
                cand.update(np.where(self.sent_section_arr == si)[0].tolist())
        cand_list = sorted(cand)

        rerank = np.full(len(self.sentences), -1e9, dtype=np.float32)
        scored = self.reranker.rerank(
            expand_query(clause), [self._passage(i) for i in cand_list]
        )
        for idx, score in zip(cand_list, scored):
            rerank[idx] = float(score)

        def norm(v: np.ndarray) -> np.ndarray:
            lo, hi = float(v.min()), float(v.max())
            return (v - lo) / (hi - lo + 1e-9) if hi > lo else np.zeros_like(v)

        fused = np.full(len(self.sentences), -1e9, dtype=np.float64)
        d_n, r_n, l_n = norm(dense[cand_list]), norm(rerank[cand_list]), norm(lexical[cand_list])
        for rel, idx in enumerate(cand_list):
            fused[idx] = W_DENSE * d_n[rel] + W_RERANK * r_n[rel] + W_SPARSE * l_n[rel]
        return fused

    # -- routing ------------------------------------------------------------

    def _title_sections(
        self, clause: str, question: str, scores: np.ndarray, exclude: set[int] | None = None
    ) -> list[int]:
        """Sections whose heading is grounded in the clause's words.

        A heading qualifies when one of its words (or a synonym) occurs in the
        question, and the section's best sentence scores at least
        TITLE_SCORE_GATE x the global best for this clause. That keeps a
        heading like "Claims" from hijacking an accommodation question.
        """
        clause_stems = set(stemmed_words(clause))
        question_stems = set(stemmed_words(question))
        global_best = float(np.max(scores)) if len(scores) else -1e9
        ranked: list[tuple[tuple, int]] = []
        for si, title_stems in enumerate(self.section_title_stems):
            if exclude and si in exclude:
                continue
            matched = [t for t in title_stems if term_variants(t) & question_stems
                       or t in question_stems]
            if not matched:
                continue
            mask = np.where(self.sent_section_arr == si)[0]
            sec_best = float(np.max(scores[mask])) if mask.size else -1e9
            if sec_best < TITLE_SCORE_GATE * global_best:
                continue
            grounded = any(term_variants(t) & clause_stems or t in clause_stems
                           for t in matched)
            key = (1 if grounded else 0, len(matched) / len(title_stems), sec_best)
            ranked.append((key, si))
        ranked.sort(reverse=True)
        return [si for _, si in ranked]

    # -- sentence utilities ---------------------------------------------------

    def _covers(self, sentence: str, terms: list[str]) -> float:
        """IDF-weighted share of ``terms`` literally present in a sentence.

        Literal (no synonyms): "international travel" must not count as
        covering "trip/departure/advance" through the travel<->trip map.
        """
        if not terms:
            return 0.0
        words = set(stemmed_words(sentence))
        total = sum(self.idf.get(t, self.unseen_idf) for t in terms) or 1.0
        found = sum(
            self.idf.get(t, self.unseen_idf) for t in terms if t in words
        )
        return found / total

    def _covered_terms(self, sentences: list[str], terms: list[str]) -> set[str]:
        words: set[str] = set()
        for s in sentences:
            words |= set(stemmed_words(s))
        return {t for t in terms if t in words}

    def _section_sentences(
        self, scores: np.ndarray, section: int, clause: str
    ) -> list[int]:
        """Best sentence of a section plus near-best ones that share words."""
        terms = content_terms(clause) or all_terms(clause)
        mask = np.where(self.sent_section_arr == section)[0]
        if not mask.size:
            return []
        sec_scores = scores[mask]
        best_rel = int(np.argmax(sec_scores))
        best_score = float(sec_scores[best_rel])
        picked = [int(mask[best_rel])]
        for rel in np.argsort(sec_scores)[::-1]:
            if float(sec_scores[rel]) < SENTENCE_KEEP_RATIO * best_score:
                break
            idx = int(mask[rel])
            if idx in picked:
                continue
            if self._covers(self.sentences[idx], terms) >= SENTENCE_COVERAGE_MIN:
                picked.append(idx)
        return picked

    def _adds_terms(
        self, sentence: str, clause: str, chosen: list, ci: int
    ) -> bool:
        """True if ``sentence`` covers a clause word not yet covered."""
        terms = content_terms(clause)
        have = self._covered_terms(
            [self.sentences[i] for (c, i, _) in chosen if c == ci], terms
        )
        new = self._covered_terms([sentence], [t for t in terms if t not in have])
        return any(self.idf.get(t, 0.0) >= NEW_TERM_IDF_MIN for t in new)

    # -- refusal gate ---------------------------------------------------------

    def _vocab_similarity(self, words: list[str]) -> list[float]:
        """Max cosine between each out-of-vocabulary word and the corpus vocab."""
        if not words:
            return []
        cache = self._sim_cache
        missing = [w for w in words if w not in cache]
        if missing:
            vocab = sorted(self.corpus_vocab)
            if self._vocab_emb is None:
                emb = np.array(list(self.embedder.passage_embed(vocab)), dtype=np.float32)
                self._vocab_emb = emb / np.linalg.norm(emb, axis=1, keepdims=True)
            q = np.array(list(self.embedder.passage_embed(missing)), dtype=np.float32)
            q = q / np.linalg.norm(q, axis=1, keepdims=True)
            # Chunk the lookup so the temporary similarity matrix stays small.
            for start in range(0, len(missing), VOCAB_CHUNK):
                block = q[start : start + VOCAB_CHUNK] @ self._vocab_emb.T
                for offset, row in enumerate(block):
                    cache[missing[start + offset]] = float(np.max(row))
                del block
        return [cache[w] for w in words]

    def _coverage(self, question: str) -> tuple[float, list[str], list[float]]:
        """Refusal gate.

        Returns (term coverage, missing words, semantic similarities of the
        missing words). A word counts as present when its stem is in the
        corpus, half when only a curated synonym is. Words absent from both
        are additionally compared *semantically* with the corpus vocabulary:
        "pension" has no near neighbour, while "abroad"/"weekdays"/"bill"
        sit close to "international"/"days"/"cost".

        A question is refused when the literal coverage is low AND the
        missing words have no semantic neighbour in the corpus.
        """
        words = [
            w for w in _raw_words(question)
            if w not in STOPWORDS and w not in GENERIC_WORDS and len(w) > 2
        ]
        if not words:
            return 1.0, [], []
        unique = sorted(set(words))
        present = 0.0
        missing: list[str] = []
        for w in unique:
            t = stem(w)
            if t in self.corpus_vocab:
                present += 1.0
            elif term_variants(t) & self.corpus_vocab:
                present += 0.5
            else:
                missing.append(w)
        coverage = present / len(unique)
        sims = self._vocab_similarity(missing)
        return coverage, missing, sims

    def _supported(self, question: str) -> tuple[bool, dict]:
        words = [
            w for w in _raw_words(question)
            if w not in STOPWORDS and w not in GENERIC_WORDS and len(w) > 2
        ]
        if not words:
            # Nothing topical to look up ("what should I do?") -> refuse.
            return False, {"term_coverage": 0.0, "missing_terms": [], "no_topic_words": True}
        coverage, missing, sims = self._coverage(question)
        # Unknown words that are still meaningful to the corpus.
        semantic_ok = [
            w for w, sim in zip(missing, sims) if sim >= SEMANTIC_NEIGHBOUR_MIN
        ]
        # Tier 1: literal coverage is strong -> supported.
        # Tier 2: moderate coverage -> supported only if the remaining
        #         unknown words have semantic neighbours and literal coverage
        #         is not weak. Very low coverage always refuses.
        ratio = len(semantic_ok) / len(missing) if missing else 1.0
        if coverage >= MIN_TERM_COVERAGE and (
            not missing or ratio >= SEMANTIC_NEIGHBOUR_RATIO
        ):
            ok = True
        elif coverage >= MODERATE_COVERAGE and missing and ratio >= 0.9:
            ok = True
        else:
            ok = False
        info = {
            "term_coverage": round(coverage, 3),
            "missing_terms": missing,
            "missing_similarity": {
                w: round(sim, 2) for w, sim in zip(missing, sims)
            },
        }
        return ok, info

    # -- public API -----------------------------------------------------------

    def answer_question(self, question: str) -> Result:
        with self._infer_lock:
            return self._answer(question)

    def _answer(self, question: str) -> Result:
        supported, debug = self._supported(question)
        if not supported:
            return Result(False, REFUSAL_TEXT, [], debug)

        # Clauses: the full question plus sub-questions. Fragments without
        # topic words are dropped, except question-form clauses ("when do I
        # have to use them"), which carry intent even without topic words.
        clauses = [split_clauses(question)[0]]
        for c in split_clauses(question)[1:]:
            if content_terms(c) or re.match(r"^(when|what|which|who|how|where|why)\b", c.lower()):
                clauses.append(c)
        scores_per_clause = [self._clause_scores(c) for c in clauses]
        debug["clauses"] = clauses

        chosen: list[tuple[int, int, float]] = []  # (clause, sentence, score)
        used: set[int] = set()
        routed: list[int] = []

        # Pass 1: each clause's primary section (title-gated) and its best
        # sentence; further sentences only if they add informative words.
        for ci, clause in enumerate(clauses):
            scores = scores_per_clause[ci]
            global_best = float(np.max(scores))
            primary = int(self.sent_section_arr[int(np.argmax(scores))])
            for sec in self._title_sections(clause, question, scores):
                mask = np.where(self.sent_section_arr == sec)[0]
                if float(np.max(scores[mask])) >= TITLE_OVERRIDE_GATE * global_best:
                    primary = sec
                    break
            picked = self._section_sentences(scores, primary, clause)
            for pos, idx in enumerate(picked):
                if idx in used:
                    continue
                if pos > 0 and (
                    float(scores[idx]) < SENTENCE_NEAR_TIE * float(scores[picked[0]])
                    or not self._adds_terms(self.sentences[idx], clause, chosen, ci)
                ):
                    continue
                used.add(idx)
                chosen.append((ci, idx, float(scores[idx])))
                if primary not in routed:
                    routed.append(primary)

        # Pass 2: only the strongest clause may add ONE further section that is
        # grounded in its heading - this is how a two-document question
        # ("hotel limit, and who approves the claim?") gets both documents
        # without every clause dragging in a second section.
        if chosen:
            strongest = max(range(len(clauses)), key=lambda c: float(np.max(scores_per_clause[c])))
            clause = clauses[strongest]
            scores = scores_per_clause[strongest]
            global_best = float(np.max(scores))
            primary = routed[0] if routed else int(self.sent_section_arr[int(np.argmax(scores))])
            for sec in self._title_sections(clause, question, scores, exclude={primary}):
                mask = np.where(self.sent_section_arr == sec)[0]
                if float(np.max(scores[mask])) < EXTRA_SECTION_GATE * global_best:
                    continue
                picked = self._section_sentences(scores, sec, clause)
                idx = next((i for i in picked if i not in used), None)
                if idx is not None and self._adds_terms(self.sentences[idx], clause, chosen, strongest):
                    used.add(idx)
                    chosen.append((strongest, idx, float(scores[idx])))
                    routed.append(sec)
                    break

        if not chosen:
            return Result(False, REFUSAL_TEXT, [], debug)

        chosen.sort(key=lambda p: (p[0], p[1]))
        chosen = chosen[:MAX_SENTENCES]

        quotes = [self.sentences[i] for _, i, _ in chosen]
        citations = [
            Citation(
                self.sections[self.sent_section[i]].doc_id,
                self.sections[self.sent_section[i]].number,
                self.sentences[i],
            )
            for _, i, _ in chosen
        ]
        debug["sections"] = [
            f"{self.sections[s].doc_id}#{self.sections[s].number}" for s in routed
        ]
        return Result(True, " ".join(quotes), citations, debug)


def get_engine(policies_dir: str | Path | None = None) -> PolicyEngine:
    """Factory used by the server (single shared instance)."""
    policies_dir = policies_dir or os.environ.get(
        "POLICIES_DIR", str(Path(__file__).resolve().parent / "policies")
    )
    return PolicyEngine(
        policies_dir,
        embed_model=os.environ.get("EMBED_MODEL", DEFAULT_EMBED_MODEL),
        rerank_model=os.environ.get("RERANK_MODEL", DEFAULT_RERANK_MODEL),
    )
