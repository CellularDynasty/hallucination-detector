"""
pipeline.py — End-to-End Verification Pipeline (Version-2, fixed)

This module connects the stages of Version-2:

    document file
        -> document_loader.load_document()   (text -> chunks)
        -> retriever.build_index()           (chunks -> FAISS index)
        -> for each claim:
             retriever.retrieve(claim)       (claim -> best chunks)
             sentence windows                (chunks -> short passages)
             relevance shortlist             (windows -> most relevant 6)
             verifier.verify_claim(passage, claim)
                                             (passage + claim -> verdict)

Two failure modes shaped this design — both found by actually
running the system, and both worth understanding:

1. WHOLE-CHUNK PREMISES (first V2 run: 2/8).
   Retrieval found the right chunk for all 8 claims, but the
   verifier answered "Insufficient Evidence" at ~99.9% confidence
   on every decisive claim. NLI models are trained on
   sentence-length premises (V1 passed 12/12 with 1-2 sentence
   evidence); a 300-word multi-topic premise dilutes the one
   relevant fact and the model falls back to neutral.
   Fix: verify against short WINDOWS of 1-3 consecutive sentences.

2. OFF-TOPIC WINDOWS (second V2 run: 4/8).
   With windows competing on raw NLI score alone, unrelated
   sentences about a DIFFERENT mission scored "Contradicted" at
   100% — the model treats an entity mismatch as a contradiction —
   and out-scored the true supporting windows.
   Fix: windows are first shortlisted by RELEVANCE (embedding
   similarity between the claim and the window). Only the 6 most
   relevant windows are verified, and the verdict is decided among
   those: Supported if the best relevant window entails the claim,
   Contradicted if it refutes it, otherwise Insufficient Evidence.

The reported evidence is the exact short passage that decided the
verdict — a quotation a human can read and check, which was the
project's original promise.
"""

import re

import numpy as np

import claim_splitter
import document_loader
import retriever
from verifier import verify_claim

# How many retrieved chunks to search inside for evidence windows.
CHUNKS_TO_SEARCH = 2
# Windows are 1..MAX_WINDOW_SENTENCES consecutive sentences.
MAX_WINDOW_SENTENCES = 3
# Ignore fragments shorter than this (headings, stray words).
MIN_WINDOW_CHARS = 25
# Only this many most-relevant windows go to the NLI verifier.
WINDOWS_TO_VERIFY = 6
# A decisive verdict needs at least this probability.
DECISIVE_THRESHOLD = 0.5

_indexed_chunks = 0


def load_and_index(document_path):
    """Load a document, chunk it, and build the retrieval index.

    Returns the number of chunks the document was split into.
    Call this once per document before verifying claims against it.
    """
    global _indexed_chunks
    chunks = document_loader.load_document(document_path)
    _indexed_chunks = retriever.build_index(chunks)
    return _indexed_chunks


def split_sentences(text):
    """Split text into sentences on '. ', '! ', '? ' boundaries."""
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"'])", text.strip())
    return [s.strip() for s in parts if len(s.strip()) >= MIN_WINDOW_CHARS]


def evidence_windows(chunk_text):
    """All windows of 1-3 consecutive sentences inside one chunk."""
    sentences = split_sentences(chunk_text)
    windows = []
    for size in range(1, MAX_WINDOW_SENTENCES + 1):
        for start in range(0, len(sentences) - size + 1):
            windows.append(" ".join(sentences[start:start + size]))
    return windows


def _shortlist_windows(claim, chunk_results):
    """Collect windows from the top chunks and keep the most
    relevant WINDOWS_TO_VERIFY by claim-window embedding similarity.

    Returns a list of (window_text, chunk_result) pairs, most
    relevant first.
    """
    candidates = []  # (window_text, chunk_result)
    seen = set()
    for chunk_result in chunk_results[:CHUNKS_TO_SEARCH]:
        for window in evidence_windows(chunk_result["chunk"]):
            if window not in seen:
                seen.add(window)
                candidates.append((window, chunk_result))
    if not candidates:
        return []

    texts = [w for w, _ in candidates]
    vectors = retriever.embed_texts([claim] + texts)
    claim_vec = vectors[0]
    sims = vectors[1:] @ claim_vec  # normalised vectors: dot = cosine

    order = np.argsort(-sims)[:WINDOWS_TO_VERIFY]
    return [candidates[int(i)] for i in order]


def verify_claim_against_document(claim, top_k=3):
    """Verify ONE claim against the currently indexed document.

    Returns a dict:
        {
          "claim":           the claim checked,
          "verdict":         "Supported" / "Contradicted" /
                             "Insufficient Evidence",
          "confidence":      verifier confidence (0 to 1),
          "scores":          all three NLI class probabilities,
          "evidence":        the exact passage that decided the
                             verdict (quoted),
          "retrieval_score": cosine similarity of the chunk the
                             evidence came from,
          "chunk_index":     position of that chunk in the document,
          "windows_checked": how many shortlisted windows were scored,
        }
    """
    results = retriever.retrieve(claim, top_k=top_k)
    if not results:
        raise RuntimeError("Retriever returned no evidence chunks.")

    shortlist = _shortlist_windows(claim, results)
    if not shortlist:
        raise RuntimeError("No evidence windows could be built.")

    verified = []  # (verify_result, chunk_result)
    for window, chunk_result in shortlist:
        verified.append((verify_claim(window, claim), chunk_result))

    best_entail = max(
        verified, key=lambda vc: vc[0]["scores"]["Supported"]
    )
    best_contra = max(
        verified, key=lambda vc: vc[0]["scores"]["Contradicted"]
    )
    p_entail = best_entail[0]["scores"]["Supported"]
    p_contra = best_contra[0]["scores"]["Contradicted"]

    if p_entail >= DECISIVE_THRESHOLD and p_entail >= p_contra:
        chosen = best_entail
    elif p_contra >= DECISIVE_THRESHOLD:
        chosen = best_contra
    else:
        # No relevant window settles the claim. Report the most
        # relevant window with its (neutral) verdict.
        chosen = verified[0]

    verdict, chunk_result = chosen
    return {
        "claim": claim,
        "verdict": verdict["verdict"],
        "confidence": verdict["confidence"],
        "scores": verdict["scores"],
        "evidence": verdict["evidence"],
        "retrieval_score": chunk_result["score"],
        "chunk_index": chunk_result["chunk_index"],
        "windows_checked": len(verified),
    }


def verify_answer(answer_text, progress_callback=None):
    """Verify a WHOLE ANSWER against the indexed document (V3).

    The answer is split into claims with claim_splitter, each claim
    is verified with verify_claim_against_document(), and the
    verdicts are aggregated.

    Returns:
        {
          "results":             [per-claim result dicts],
          "total":               number of claims,
          "supported":           count,
          "contradicted":        count,
          "insufficient":        count,
          "hallucination_score": % of claims Contradicted (0-100),
        }

    The hallucination score counts ONLY contradicted claims, per
    the project definition: an Insufficient Evidence claim is
    unverifiable, which is reported separately and is not silently
    treated as either correct or hallucinated.

    progress_callback, if given, is called as
    progress_callback(done, total) after each claim — the Streamlit
    UI uses it for its progress bar.
    """
    claims = claim_splitter.split_claims(answer_text)
    results = []
    for i, claim in enumerate(claims, 1):
        results.append(verify_claim_against_document(claim))
        if progress_callback is not None:
            progress_callback(i, len(claims))

    supported = sum(r["verdict"] == "Supported" for r in results)
    contradicted = sum(r["verdict"] == "Contradicted" for r in results)
    insufficient = len(results) - supported - contradicted
    score = (contradicted / len(results) * 100) if results else 0.0

    return {
        "results": results,
        "total": len(results),
        "supported": supported,
        "contradicted": contradicted,
        "insufficient": insufficient,
        "hallucination_score": round(score, 1),
    }


def format_result(result):
    """Format one pipeline result as readable terminal text."""
    lines = [
        "Claim:            %s" % result["claim"],
        "Verdict:          %s (confidence %.1f%%)"
        % (result["verdict"], result["confidence"] * 100),
        "Evidence (chunk %d, similarity %.2f):"
        % (result["chunk_index"], result["retrieval_score"]),
        "  \"%s\"" % result["evidence"],
    ]
    return "\n".join(lines)
