"""
retriever.py — Evidence Retrieval with Embeddings + FAISS (Version-2)

This module answers ONE question:

    "Given a CLAIM, which chunks of the document are most likely
     to contain the evidence for or against it?"

How it works
------------
1. Every chunk of the document is converted into an EMBEDDING:
   a list of numbers (a vector) that captures the MEANING of the
   text, produced by the sentence-transformers model
   "all-MiniLM-L6-v2". Texts with similar meaning get vectors that
   point in similar directions.
2. All chunk vectors are stored in a FAISS index. FAISS is a
   library for very fast similarity search over vectors.
3. The claim is embedded with the same model. Its vector is
   compared with every chunk vector using COSINE SIMILARITY
   (implemented as an inner product over L2-normalised vectors).
4. The top-k most similar chunks are returned, best first, each
   with its similarity score.

The retriever does NOT decide whether a claim is true. It only
finds the most relevant passages. Deciding is the verifier's job
(verifier.py). Keeping the two jobs separate is deliberate: when a
verdict is wrong, we can tell whether retrieval picked the wrong
evidence or the verifier judged the right evidence badly.

The embedding model is loaded lazily and only once, the same
pattern verifier.py uses.
"""

import numpy as np

EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"

_model = None
_index = None
_chunks = []


def _get_model():
    """Load the embedding model once, on first use."""
    global _model
    if _model is None:
        from sentence_transformers import SentenceTransformer

        _model = SentenceTransformer(EMBEDDING_MODEL_NAME)
    return _model


def _embed(texts):
    """Embed a list of texts into L2-normalised float32 vectors."""
    model = _get_model()
    vectors = model.encode(
        texts,
        convert_to_numpy=True,
        normalize_embeddings=True,
    )
    return np.asarray(vectors, dtype="float32")


def embed_texts(texts):
    """Public embedding helper: embed arbitrary texts (e.g. evidence
    windows) into L2-normalised vectors, so cosine similarity with a
    claim is a plain dot product. Used by pipeline.py to shortlist
    the most relevant windows before running the NLI verifier."""
    return _embed(texts)


def build_index(chunks):
    """Embed every chunk and build the FAISS index over them.

    Must be called once per document before retrieve() is used.
    Returns the number of chunks indexed.
    """
    global _index, _chunks
    if not chunks:
        raise ValueError("Cannot build an index over zero chunks.")

    import faiss

    vectors = _embed(chunks)
    _index = faiss.IndexFlatIP(vectors.shape[1])  # inner product = cosine on normalised vectors
    _index.add(vectors)
    _chunks = list(chunks)
    return len(_chunks)


def retrieve(claim, top_k=3):
    """Return the top_k chunks most similar to the claim.

    Each result is a dict:
        {"chunk": <text>, "score": <cosine similarity float>,
         "chunk_index": <position of the chunk in the document>}

    Results are sorted best first. Scores near 1 mean very similar
    meaning; scores near 0 mean unrelated.
    """
    if _index is None:
        raise RuntimeError("Index not built. Call build_index(chunks) first.")

    query = _embed([claim])
    k = min(top_k, len(_chunks))
    scores, indices = _index.search(query, k)

    results = []
    for score, idx in zip(scores[0], indices[0]):
        if idx < 0:
            continue
        results.append(
            {
                "chunk": _chunks[int(idx)],
                "score": float(score),
                "chunk_index": int(idx),
            }
        )
    return results
