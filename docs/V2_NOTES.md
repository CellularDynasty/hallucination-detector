# Version-2 Notes — What Changed and Why

## The problem with Version-1

V1 verified one claim against evidence that a human typed in by hand.
That proved the NLI verifier works, but a human doing the evidence
hunting is not a system. A panel (or a real user) will ask: "Where
does the evidence come from?" V2 answers that question.

## What Version-2 does

1. **Loads a real document** (.txt or .pdf) — `document_loader.py`
2. **Chunks it** into ~300-word pieces with a 50-word overlap, so a
   fact on a boundary survives whole in at least one chunk.
3. **Embeds every chunk** with `all-MiniLM-L6-v2` and builds a
   **FAISS** index — `retriever.py`
4. For each claim, **retrieves the most similar chunks** by cosine
   similarity — evidence candidates found by the system, not typed
   by a person.
5. Splits those chunks into **sentence windows** (1–3 consecutive
   sentences) and **shortlists the 6 most relevant windows** by
   claim–window embedding similarity.
6. **Verifies** the claim against each shortlisted window with the
   unchanged V1 NLI verifier — `verifier.py`, orchestrated by
   `pipeline.py`. Supported if the best relevant window entails the
   claim, Contradicted if it refutes it, otherwise Insufficient
   Evidence.

Output for every claim: verdict (Supported / Contradicted /
Insufficient Evidence), verifier confidence, the exact quoted
evidence passage, and the retrieval similarity score.

## The debugging story (2/8 → 4/8 → 8/8) — learn this, it will be asked

- **Run 1 — 2/8.** Retrieval found the right chunk for all 8 claims,
  but the verifier answered Insufficient Evidence at ~99.9% on every
  decisive claim. Cause: the premise was a whole 300-word chunk.
  NLI models are trained on sentence-length premises (V1 passed
  12/12 with 1–2 sentence evidence); a long multi-topic premise
  dilutes the relevant fact and the model falls back to neutral.
  Fix: verify against short sentence windows, not whole chunks.
- **Run 2 — 4/8.** Contradictions now detected, but Supported claims
  failed: unrelated sentences about a *different* mission scored
  Contradicted at 100% (the model reads an entity mismatch as a
  contradiction) and out-scored the true supporting windows, because
  windows were competing on raw NLI score alone.
  Fix: shortlist windows by relevance first; decide the verdict only
  among the most relevant windows.
- **Run 3 — 8/8.** Verified end-to-end (Finch's environment:
  torch 2.15 CPU, transformers 5.24, sentence-transformers 6.3,
  faiss 1.16 — the same versions pip installs from
  requirements.txt). Bonus effect: verifying 6 windows per claim
  instead of ~100 made the test suite roughly 7× faster.

Lesson worth quoting in the viva: **in a pipeline, a wrong final
answer does not mean every stage is broken.** Retrieval was never
wrong in any run; both bugs were in how evidence was handed to the
verifier.

## Design choices worth being able to explain

- **Retrieval and verification are separate modules.** When a
  verdict is wrong, we can tell whether retrieval picked the wrong
  chunk or the verifier judged the right chunk badly. That
  separation is what makes the system debuggable and explainable.
- **Short quoted passage as evidence.** The user gets the exact
  1–3 sentence window that decided the verdict — readable and
  checkable, instead of a 300-word chunk.
- **Similarity is always shown.** A verdict based on a weakly
  matching chunk (low similarity) is visibly weaker — nothing is
  hidden behind the label.
- **The verifier is untouched V1 code.** V2 adds stages around it;
  it does not rewrite what already passed its tests.

## Verified before delivery

- 7/7 unit tests for loading and chunking pass (no models needed).
- The sample document loads as 3 chunks from both .txt and .pdf.
- **Full model run verified: `python main.py` → 8/8 correct**
  (after the two fixes described above). Re-running it on the
  project machine should reproduce 8/8; the first run there
  downloads the two models (~1.5 GB), after which they are cached.

## Known limitations (say these before the panel asks)

- A fact split across two distant parts of a document can be
  missed, because evidence windows come only from the top-2
  retrieved chunks.
- Verdicts are relative to the document, not the real world. The
  document must be trustworthy.
- 8 hand-made test claims demonstrate the pipeline; they are not a
  benchmark. Larger labelled evaluation is later work.
