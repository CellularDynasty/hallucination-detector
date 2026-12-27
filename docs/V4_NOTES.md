# Version-4 Notes — Redesigned Web Interface

## What V4 changes

Only the interface (`app.py`). The verification engine is the
unchanged Version-2/3 pipeline — same chunking, embeddings, FAISS
index, sentence-window evidence, NLI verifier and verdict rule —
so the 8/8 checkpoint and every earlier result still hold.

## The new layout

Modelled on the clean landing-page style of modern AI tools
(GPTZero's detector page was the reference):

- Cream background, no Streamlit chrome (header/footer hidden).
- Top bar with the product name (VerifiAI) and a short descriptor.
- Left column: badge, large headline, plain-language explanation,
  and the three-verdict legend.
- Right column: one white card with two tabs —
  **Verify Answer** (upload a trusted .txt/.pdf or use the bundled
  ISRO sample, paste the answer, example chips, character count,
  black pill **Verify →** button) and **Single Claim**.
- Results below: five metric cards (claims checked, counts per
  verdict, hallucination score) and one card per claim with a
  colour-coded edge, confidence, quoted evidence, and retrieval
  similarity.

## Design choices worth being able to explain

- **Layout is presentation, not logic.** `app.py` still calls the
  same `pipeline.verify_answer()` / `verify_claim_against_document()`
  functions the terminal checkpoint tests. A prettier page cannot
  change a verdict.
- **Custom CSS over Streamlit widgets** (`st.markdown` with a style
  block, keyed container for the card) rather than a separate
  HTML/JS front end — the whole project stays in Python, which the
  team can explain line by line.
- **Character count with a 10,000 cap** matches the reference
  design and also bounds worst-case verification time.
- Requires `streamlit>=1.40` (keyed containers for card styling).
