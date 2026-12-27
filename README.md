# Hallucination Detector — Version 6 (Week-8 Evaluation)

AI-based hallucination detection and verification using document-based
evidence.

**What changed in Version-6:** the Week-8 evaluation. A
45-claim hand-labelled benchmark across 3 documents
(`benchmark/`), an `evaluate.py` that reports accuracy,
per-verdict precision/recall/F1 and a confusion-matrix graph,
and a written failure analysis (`docs/WEEK8_EVALUATION.md`).
Result: **38/45 = 84.4% accuracy**; Supported precision 1.00,
Contradicted recall 0.93. Engine and interface unchanged.

**What changed in Version-5:** the page is now a complete,
continuous product page — the working detector at the top, then
scrolling sections explaining what an AI hallucination is, how
the system works, the three verdicts with sample evidence, the
technology, and an FAQ. A light theme is pinned in
`.streamlit/config.toml` so text stays readable in dark mode.
Engine unchanged.

**What changed in Version-4:** only the interface. `app.py` was
redesigned in the clean landing-page style of modern AI tools —
headline on the left, one card on the right with Verify Answer /
Single Claim tabs, example chips, character count, and a black
pill Verify button; results appear as metric cards plus one
colour-coded card per claim. The engine is the unchanged
Version-2/3 pipeline and still passes its 8/8 checkpoint.

**What Version-3 added:** a **web interface** (`app.py`,
Streamlit): upload a trusted document, paste an AI-generated answer,
and see every claim verified visually — verdict, confidence, quoted
evidence — with a summary and a **hallucination score**. V3 also adds
**claim splitting** (`claim_splitter.py`): a pasted answer is split
into individual claims automatically (sentence-based), and the
terminal gains a whole-answer mode (`--answer`).

**What Version-2 changed from Version-1:** In V1, a human had to type
the evidence for every claim. In V2 the system reads a **real
document** itself: it loads the document, splits it into chunks,
indexes the chunks with embeddings + FAISS, and for each claim it
**finds the evidence on its own** before the NLI verifier judges the
claim. Same verdicts as V1: **Supported / Contradicted /
Insufficient Evidence**, now with the quoted evidence passage and
its retrieval similarity score.

## Pipeline

```
document (.txt / .pdf)
  -> document_loader.py   load + chunk (~300 words, 50-word overlap)
  -> retriever.py         embed chunks (all-MiniLM-L6-v2) + FAISS index
  -> pipeline.py          for each claim: retrieve best chunks ->
                          sentence windows -> shortlist 6 most
                          relevant -> verify each
  -> verifier.py          NLI verdict (unchanged from Version-1)
```

Why sentence windows? The first V2 run scored 2/8: the verifier was
given whole 300-word chunks as premises and answered "Insufficient
Evidence" for everything, because NLI models work on sentence-length
premises. The second run scored 4/8: off-topic sentences scored
spurious contradictions. Shortlisting windows by relevance before
verifying fixed both — final verified result: **8/8**. The full
story is in `docs/V2_NOTES.md`.

## Files

| File | Job |
| --- | --- |
| `verifier.py` | Single-claim NLI verifier (from V1, unchanged) |
| `document_loader.py` | Load .txt/.pdf, split text into overlapping chunks |
| `retriever.py` | Embed chunks, FAISS index, retrieve best evidence for a claim |
| `pipeline.py` | Connects loader -> retriever -> verifier end to end; `verify_answer()` adds whole-answer reports |
| `claim_splitter.py` | Splits a pasted answer into individual claims (sentence-based) |
| `app.py` | Streamlit web interface: upload, paste, visual results |
| `main.py` | Test mode, single-claim mode, interactive mode, whole-answer mode |
| `sample_document.txt` | Small trusted document about ISRO missions |
| `test_claims_v2.json` | 8 claims about the sample document with expected verdicts (3 Supported, 3 Contradicted, 2 Insufficient Evidence) |
| `tests/test_loader.py` | Fast unit tests for loading/chunking (no models needed) |

## Setup (Mac)

```bash
cd hallucination_detector_v2
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

First run downloads two models (the NLI model and the embedding
model), roughly 1.5 GB total. After that, runs work offline from the
local cache.

## Run

```bash
# Web interface (Version-6) — opens in your browser
streamlit run app.py

# Checkpoint test — expect 8/8
python main.py

# Verify a whole answer in the terminal
python main.py --doc my_document.pdf --answer "Full answer text here."

# Verify one claim against any document
python main.py --doc my_document.pdf --claim "Some claim to check."

# Interactive mode against a document (sample document if --doc omitted)
python main.py --ask --doc my_document.pdf

# Fast logic tests (no models)
python -m unittest discover tests -v
```

## Honest limitations

- The verifier judges each claim against the **single best-matching
  chunk**. A fact split across two distant chunks can be missed.
- Verdicts are only as good as the document: the system checks claims
  **against the document**, not against the real world, so the
  document must be one you trust.
- The 8 test claims are hand-made against the sample document, the
  same style as V1's 12. A larger labelled evaluation belongs to a
  later version.
