# Where the assistant fails, what I would improve, and known limitations

## Summary

On the 15 provided test questions the assistant answers **12/12 answerable**
questions correctly and **refuses 3/3 unanswerable** ones, with verbatim
citations. That number is the happy path: the system was built against those
questions. To measure something closer to real behaviour I wrote **24 held-out
questions** — 9 paraphrases of answerable policy questions and 15 topics the
documents do not cover — and re-ran the same code unchanged. It scored
**19/24**.

This document explains the five misses and what they say about the design.

## What held up

* **Refusals generalised.** All 15 unseen topics were refused correctly,
  including near-topic traps: *"bereavement leave"* (leave exists, this type
  does not), *"notice period for resignation"* (resignation costs exist, a
  notice period does not), *"dental insurance"*. The gate rejects a question
  only when its topic words are neither in the corpus vocabulary nor
  semantically close to it, which separates "pension/dog/vesting" from
  "laptop/gift/hotel" with a wide margin.
* **Verb conversions and morphology** were free: *"what happens to my untaken
  leave"*, *"how long do I have to file an expense"*, *"must I come into the
  office on particular weekdays"* all resolved without extra rules.

## The five failures

**1. Heavy abbreviation / slang is refused (2 cases).**

> *"a vendor gave me a hamper valued at 25k naira — is that allowed?"*

The policy says "supplier", "gift", "NGN 15,000". *hamper*, *vendor* and
*25k* are absent, and the surviving words (*valued*, *allowed*) do not carry
enough topic mass, so the gate refuses. The same happens with *"hotel bill …
70k a night domestically"* on the amount side. This is a **precision/recall
trade-off I chose deliberately**: synonyms are a curated literal map, so
unusual vocabulary loses recall rather than letting the assistant guess. A
permissive gate would answer the 15 topics by matching *leave* or *pay*, which
is exactly the failure the brief penalises.

**2. Multi-part questions with a far-fetched second clause get one fact (2
cases).**

> *"I'm quitting 8 months after the firm funded a 300k certification — what do
> I repay and what about my untaken leave?"*

The answer gives the repayment rule (50%) but not the leave-payout rule,
because the second clause (*"what about my untaken leave"*) shares almost no
lexical material with the corpus and is routed to the same learning section.
The companion case answered the hotel limit but not the claim approver. The
clause splitter works on punctuation and "and"; when a follow-up clause is
elliptical ("what about X") it is not isolated as its own retrieval query.

**3. A broad sentence can win over a precise one (1 case).**

For *"what is the maternity leave length?"* the answer is correct, but for
some phrasings the retriever prefers a sentence that merely mentions the topic
over the one containing the number. Citation-level correctness is preserved
(the quote is real and relevant), but a human reader would call it partially
correct.

## What I would improve, in order of expected value

1. **Clause extraction by dependency, not punctuation.** A small parser (or a
   "split into atomic questions" prompt against any LLM) would turn "what
   about X" into a first-class retrieval query. That alone would fix failure
   class 2 and help 3.
2. **Answer synthesis with quote anchoring.** Generate one plain-language
   sentence per fact with the supporting quotes attached (LLM or template),
   keeping the "every claim has a verbatim quote" invariant. That makes the
   answer read naturally and lets the system ask a clarifying question when a
   clause is unresolved instead of dropping it.
3. **A better refusal signal.** Replace the vocabulary gate with an NLI-style
   check: does any retrieved sentence entail the question? That would allow a
   much more permissive gate (fixing failure class 1) while catching
   coincidental vocabulary overlap — the failure the current gate cannot see.
4. **Synonym coverage from the corpus.** Mine frequent noun phrases and
   abbreviations from the policies and HR chats instead of hand-curating ~70
   synonyms, and add number normalisation (`25k`, `NGN 25,000`, `25,000 naira`).

## Known limitations

* **Extractive answers.** No generation, so no hallucination, but answers are
  policy sentences; a two-document answer can read as a list of rules.
* **English, single corpus, 107 sentences.** Retrieval is a linear NumPy scan;
  at 100k+ sentences this needs an ANN index (e.g. Qdrant) and chunk- rather
  than sentence-level units.
* **Refusal is lexical/semantic coverage, not entailment.** A question whose
  words all appear in the corpus but whose combination is not answered by any
  single passage could be answered with tangential text.
* **One best passage per fact.** When the answer spans more than two
  documents, the answer cap (6 sentences) and the "one extra section" rule
  will truncate it.
* **No conversation memory.** Follow-ups ("and what about part-time staff?")
  are treated as new questions; the contract's single-question shape was the
  priority.
