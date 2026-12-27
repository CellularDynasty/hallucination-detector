# Version-5 Notes — Full Landing Page

## Why V5 exists

V4's redesigned card worked, but on a Mac in dark mode Streamlit
rendered widget text in light colours on the cream background, so
labels looked washed out — and the page was only a hero, where the
reference design (GPTZero's detector page) is a long scrolling
product page.

## What V5 changes (interface only)

- **Continuous page:** hero with the working detector, then
  sections — *What is an AI hallucination?* (with the Mangalyaan
  and exoplanet examples), *How it works* (4 step cards),
  *Three verdicts* (sample claim + evidence per verdict, hallucination
  score explained), *Why document-based*, *Built with* (tech chips),
  *FAQ*, footer. Top bar carries anchor links to the sections.
- **Dark-mode fix:** `.streamlit/config.toml` pins a light theme
  (cream background, dark text, black primary), and the CSS sets
  explicit colours on tab labels, checkbox text, captions and the
  file uploader — the exact elements that washed out in V4.
- All section copy is written for this project (no copied text);
  the examples are the system's own demo claims and real evidence
  quotes from the sample document.

## Unchanged

The engine is the Version-2/3 pipeline exactly as before —
`pipeline.verify_answer()` and `verify_claim_against_document()`
are called the same way, and the 8/8 checkpoint still applies.
