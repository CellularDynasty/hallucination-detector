# Version-3 Notes — Web Interface

## What V3 adds

- **`app.py` — a Streamlit web page.** Upload a .txt/.pdf document
  (or use the bundled ISRO sample), paste an AI answer or a single
  claim, press Verify, and get: a summary (claims checked, counts
  per verdict, hallucination score) and one card per claim with the
  coloured verdict, confidence, quoted evidence, and retrieval
  similarity.
- **`claim_splitter.py` — sentence-based claim splitting.** Each
  sentence of the answer becomes one claim. Simple, predictable,
  explainable.
- **`pipeline.verify_answer()`** — verifies a whole answer and
  aggregates counts + hallucination score (% of claims
  Contradicted). Also exposed in the terminal as
  `python main.py --doc X --answer "..."`.

## Design choices worth being able to explain

- **The UI is a thin layer over the tested engine.** app.py calls
  the same pipeline functions as the terminal checkpoint. The web
  demo and the 8/8-tested code are the same code — they cannot
  drift apart.
- **Why Streamlit and not a custom website:** the project is
  Python; Streamlit keeps the whole system in one language the
  team can explain line by line. A custom HTML/JS front end would
  add weeks of unrelated work and viva surface.
- **Re-indexing only on change:** Streamlit reruns app.py on every
  click, so the app hashes the uploaded file's bytes and rebuilds
  the FAISS index only when the document actually changes.
- **Hallucination score definition:** contradicted claims ÷ total
  claims × 100. Insufficient Evidence claims are counted and shown
  separately — unverifiable is not the same as hallucinated, and
  the score does not pretend otherwise.

## Known limitations (say these before the panel asks)

- Sentence-based splitting treats one sentence as one claim. A
  sentence with two facts becomes one compound claim; a sentence
  starting with "It" or "This" can lose its subject. Atomic-fact
  extraction (as in FActScore) is future work.
- One global index: the app is a single-user local demo. Two
  people using it at the same time on one server would share the
  loaded document.
- Everything else from the V2 notes still applies (evidence comes
  from the top-2 chunks; verdicts are relative to the document,
  not the real world).
