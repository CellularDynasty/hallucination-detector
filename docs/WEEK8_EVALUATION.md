# Week-8 Evaluation — Results and Failure Analysis

## Setup

- **Benchmark:** 45 claims across 3 documents in `benchmark/`
  (ISRO missions, Taj Mahal, Photosynthesis), 15 claims each:
  18 Supported, 15 Contradicted, 12 Insufficient Evidence overall.
- **Labelling:** every claim was written from its document and
  labelled by hand *before* the system was run on it. Labels are
  relative to the document, not to the real world — a claim that is
  true in reality but absent from the document is labelled
  Insufficient Evidence.
- **Command:** `python evaluate.py` (writes `benchmark/results.json`
  and `benchmark/confusion_matrix.png`).

## Results (run of 26 Dec 2026)

**Overall accuracy: 38/45 = 84.4%**

| Document | Correct | Accuracy |
|---|---|---|
| isro_missions.txt | 13/15 | 86.7% |
| photosynthesis.txt | 13/15 | 86.7% |
| taj_mahal.txt | 12/15 | 80.0% |

| Verdict | Support | Precision | Recall | F1 |
|---|---|---|---|---|
| Supported | 18 | 1.00 | 0.78 | 0.88 |
| Contradicted | 15 | 0.78 | 0.93 | 0.85 |
| Insufficient Evidence | 12 | 0.77 | 0.83 | 0.80 |

Confusion matrix (rows = expected, columns = predicted):

|  | Supp | Contr | Insuf |
|---|---|---|---|
| **Supp** | 14 | 2 | 2 |
| **Contr** | 0 | 14 | 1 |
| **Insuf** | 0 | 2 | 10 |

Two patterns worth stating in the viva:

1. **Supported precision is 1.00** — the system never called a
   claim Supported when it was not. When it says "supported", it
   has always been right on this benchmark. The cost is recall
   (0.78): four genuinely supported claims were missed.
2. **Contradicted recall is 0.93** — almost every planted falsehood
   was caught, which is the behaviour a hallucination detector is
   for. The one miss was a changed number (below).

## Failure analysis (7 failures)

### 1. Changed numbers slip through
- Claim: *"The Mangalyaan mission cost about 4500 crore rupees."*
  Expected **Contradicted**, predicted **Insufficient Evidence**
  (99.9%), even though the retrieved evidence says "about 450 crore
  rupees".
- Why: NLI models are trained on entailment, not arithmetic. A
  tenfold change in a number inside an otherwise identical sentence
  often reads as "not enough information" rather than contradiction.
  Numeric claims are a known weakness of this approach and would
  need a dedicated number-comparison step.

### 2. Absence is sometimes read as contradiction
- Claims: *"Chandrayaan-3 carried a small helicopter…"* and
  *"Cactus plants carry out photosynthesis only at night."*
  Expected **Insufficient Evidence**, predicted **Contradicted**
  (99.5% / 99.9%).
- Why: the document never mentions helicopters or cacti. The
  shortlisted evidence windows are about the same topic (the
  mission, the Calvin cycle) but a different fact, and the verifier
  reads "the document describes something else" as contradiction.
  This is the same off-topic-window failure found in Version-2
  debugging, reduced but not eliminated by relevance shortlisting.

### 3. Supported claims missed when the evidence uses pronouns
- Claims: *"The central dome of the Taj Mahal rises about 73
  metres…"* and *"The white marble of the Taj Mahal came from
  Makrana…"* Expected **Supported**, predicted **Insufficient
  Evidence** (100%), although the evidence sentences are nearly
  identical ("Its central dome rises about 73 metres…", "The white
  marble came from Makrana in Rajasthan…").
- Why: the evidence never names the Taj Mahal in that sentence —
  the subject is carried by a pronoun or by context. The claim adds
  "of the Taj Mahal", and the verifier, seeing no explicit link,
  declines to entail. This is the sentence-window trade-off:
  short windows judge cleanly but lose cross-sentence context.

### 4. Wrong evidence window wins
- Claim: *"Mumtaz Mahal died in 1631 while giving birth to their
  fourteenth child."* Expected **Supported**, predicted
  **Contradicted** (99.9%), with evidence about Shah Jahan's burial
  in 1666.
- Why: retrieval shortlisted a window about a different death, and
  its contradiction score beat the correct window's entailment.
  The verdict rule trusts the strongest signal; when retrieval
  surfaces a plausible-but-wrong window, the verdict follows it.

### 5. Near-identical evidence judged as contradiction
- Claim: *"The Calvin cycle takes place in the stroma of the
  chloroplast."* Expected **Supported**, predicted **Contradicted**
  (99.4%), evidence: "…the Calvin cycle, takes place in the stroma,
  the fluid surrounding the thylakoids."
- Why: the claim adds "of the chloroplast", which the evidence
  sentence does not state. The model treated the added detail as
  conflict instead of harmless extra context — a reminder that
  confidence is not correctness: this failure arrived at 99.4%.

## Honest limitations of this evaluation

- 45 claims is a benchmark, not a proof: the claims were written by
  the same team that built the system, on documents chosen by the
  team. Accuracy on unseen documents and naturally occurring LLM
  answers will differ.
- Claims are single sentences; compound claims and multi-hop
  reasoning are not covered.
- The labels were fixed before the run and were not changed after
  seeing the results — the failures above are reported as-is.
