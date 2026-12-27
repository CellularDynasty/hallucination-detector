"""
claim_splitter.py — Splitting an Answer into Claims (Version-3)

This module answers ONE question:

    "How do we turn a full AI-generated ANSWER (a paragraph or
     several) into a list of individual CLAIMS that the pipeline
     can verify one by one?"

Method used here — sentence-based splitting
-------------------------------------------
Each sentence of the answer is treated as one claim. This is a
deliberately simple first version:

- It works well for typical AI answers, which mostly state one
  fact per sentence.
- It is fully explainable: no model, no hidden behaviour — anyone
  can predict exactly how a given answer will be split.
- Its known weakness is equally clear: a sentence containing TWO
  facts ("X was launched in 2023 and studies the Sun") becomes one
  compound claim, and a pronoun sentence ("It landed in 2023")
  loses its subject. Finer splitting (clause-level, or using an
  LLM to extract atomic facts, as in FActScore) is future work and
  is recorded as a limitation, not hidden.

Rules
-----
- Split on sentence boundaries (. ! ?) followed by a capital
  letter, digit, or quote — the same rule the pipeline uses to
  build evidence windows.
- Newlines are respected first: text pasted as one claim per line
  stays one claim per line (each line is then sentence-split too).
- Fragments shorter than MIN_CLAIM_CHARS are dropped: they cannot
  carry a checkable fact ("Yes.", "In conclusion,").
"""

import re

MIN_CLAIM_CHARS = 25

_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'])")


def split_claims(answer_text):
    """Split an answer into a list of claim strings.

    Empty or whitespace-only input returns an empty list.
    """
    if not answer_text or not answer_text.strip():
        return []

    claims = []
    for line in answer_text.strip().splitlines():
        line = line.strip()
        if not line:
            continue
        for piece in _SENTENCE_SPLIT.split(line):
            piece = piece.strip()
            if len(piece) >= MIN_CLAIM_CHARS:
                claims.append(piece)
    return claims
