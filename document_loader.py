"""
document_loader.py — Document Loading and Chunking (Version-2)

Version-1 verified ONE claim against evidence that a human typed in.
Version-2 removes the human from that step: the system reads a real
document itself.

This module answers ONE question:

    "How do we turn a document file into small, searchable pieces
     of text (chunks) that can later be used as evidence?"

Why chunk at all?
-----------------
1. The NLI verifier compares ONE claim against ONE short evidence
   passage. A whole book chapter as "premise" is far too long and
   mostly irrelevant to any single claim.
2. Retrieval (retriever.py) searches over chunks. A chunk is the
   unit that gets embedded, indexed, retrieved, and finally quoted
   back to the user as evidence.

Chunking strategy used here
---------------------------
- Split the document text into words.
- Take CHUNK_WORDS words at a time (default 300).
- Step forward by (CHUNK_WORDS - OVERLAP_WORDS), so consecutive
  chunks share OVERLAP_WORDS words (default 50). The overlap makes
  sure a fact that falls exactly on a boundary still appears whole
  in at least one chunk.

Functions (signatures agreed by the team in the Week-3 learning sheet)
----------------------------------------------------------------------
    load_txt(path)                      -> str
    load_pdf(path)                      -> str
    chunk_text(text, chunk_words,
               overlap_words)           -> list[str]
    load_document(path, ...)            -> list[str]   (load + chunk)

Only .txt and .pdf files are supported. That is deliberate: two
formats, done properly, beat six formats done badly.
"""

from pathlib import Path

CHUNK_WORDS = 300
OVERLAP_WORDS = 50


def load_txt(path):
    """Read a plain-text file and return its full text as one string."""
    return Path(path).read_text(encoding="utf-8", errors="ignore")


def load_pdf(path):
    """Extract text from a PDF file and return it as one string.

    Uses pypdf. Text is collected page by page and joined with
    newlines. A page that yields no text (for example a scanned
    image page) contributes nothing — OCR is out of scope.
    """
    from pypdf import PdfReader

    reader = PdfReader(str(path))
    pages = []
    for page in reader.pages:
        text = page.extract_text() or ""
        if text.strip():
            pages.append(text)
    return "\n".join(pages)


def chunk_text(text, chunk_words=CHUNK_WORDS, overlap_words=OVERLAP_WORDS):
    """Split text into overlapping word chunks.

    Returns a list of chunk strings. Whitespace is normalised first,
    so chunks never contain stray newlines or double spaces.

    Raises ValueError if the overlap is not smaller than the chunk
    size — otherwise the stepping logic would loop forever or go
    backwards.
    """
    if overlap_words >= chunk_words:
        raise ValueError(
            "overlap_words (%d) must be smaller than chunk_words (%d)"
            % (overlap_words, chunk_words)
        )

    words = text.split()
    if not words:
        return []

    step = chunk_words - overlap_words
    chunks = []
    start = 0
    while start < len(words):
        end = start + chunk_words
        chunks.append(" ".join(words[start:end]))
        if end >= len(words):
            break
        start += step
    return chunks


def load_document(path, chunk_words=CHUNK_WORDS, overlap_words=OVERLAP_WORDS):
    """Load a .txt or .pdf document and return it as a list of chunks.

    This is the single entry point the rest of the system uses:
    give it a file path, get back searchable evidence pieces.
    """
    path = Path(path)
    suffix = path.suffix.lower()

    if suffix == ".txt":
        text = load_txt(path)
    elif suffix == ".pdf":
        text = load_pdf(path)
    else:
        raise ValueError(
            "Unsupported file type '%s'. Only .txt and .pdf are supported."
            % (suffix or "(no extension)")
        )

    if not text.strip():
        raise ValueError("No text could be extracted from %s" % path)

    return chunk_text(text, chunk_words=chunk_words, overlap_words=overlap_words)
