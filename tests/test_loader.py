"""Unit tests for document_loader.py — no ML models required.

Run with:  python -m unittest discover tests -v
These tests validate the loading and chunking logic only, so they
run in seconds and catch broken edits before the slow model tests.
"""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import document_loader as dl


class TestChunkText(unittest.TestCase):
    def test_empty_text_gives_no_chunks(self):
        self.assertEqual(dl.chunk_text("   \n  "), [])

    def test_short_text_gives_one_chunk(self):
        chunks = dl.chunk_text("one two three four five")
        self.assertEqual(len(chunks), 1)
        self.assertEqual(chunks[0], "one two three four five")

    def test_chunk_sizes_and_overlap(self):
        text = " ".join("w%d" % i for i in range(100))
        chunks = dl.chunk_text(text, chunk_words=30, overlap_words=10)
        # step = 20 -> starts at 0, 20, 40, 60, 80 -> 5 chunks
        self.assertEqual(len(chunks), 5)
        self.assertEqual(len(chunks[0].split()), 30)
        # overlap: last 10 words of chunk 0 == first 10 of chunk 1
        self.assertEqual(chunks[0].split()[-10:], chunks[1].split()[:10])
        # every word of the original appears in order across chunks
        self.assertEqual(chunks[-1].split()[-1], "w99")

    def test_overlap_must_be_smaller_than_chunk(self):
        with self.assertRaises(ValueError):
            dl.chunk_text("a b c", chunk_words=10, overlap_words=10)

    def test_whitespace_is_normalised(self):
        chunks = dl.chunk_text("hello   \n\n  world")
        self.assertEqual(chunks, ["hello world"])


class TestLoadDocument(unittest.TestCase):
    def test_load_sample_document_txt(self):
        sample = Path(__file__).resolve().parent.parent / "sample_document.txt"
        chunks = dl.load_document(str(sample))
        self.assertGreaterEqual(len(chunks), 3)
        joined = " ".join(chunks)
        for keyword in ("Aditya-L1", "Chandrayaan-3", "Mangalyaan", "Gaganyaan"):
            self.assertIn(keyword, joined)

    def test_unsupported_extension_rejected(self):
        with self.assertRaises(ValueError):
            dl.load_document("notes.docx")


if __name__ == "__main__":
    unittest.main()
