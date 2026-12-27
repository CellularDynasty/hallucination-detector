"""Unit tests for claim_splitter.py — no ML models required.

Run with:  python -m unittest discover tests -v
"""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import claim_splitter


class TestSplitClaims(unittest.TestCase):
    def test_empty_input(self):
        self.assertEqual(claim_splitter.split_claims(""), [])
        self.assertEqual(claim_splitter.split_claims("   \n "), [])

    def test_sentences_become_claims(self):
        answer = (
            "Aditya-L1 was launched in September 2023 to study the Sun. "
            "Chandrayaan-3 landed near the south pole of the Moon."
        )
        claims = claim_splitter.split_claims(answer)
        self.assertEqual(len(claims), 2)
        self.assertTrue(claims[0].startswith("Aditya-L1"))
        self.assertTrue(claims[1].startswith("Chandrayaan-3"))

    def test_short_fragments_dropped(self):
        answer = "Yes. The mission was launched in the year 2023 from Sriharikota."
        claims = claim_splitter.split_claims(answer)
        self.assertEqual(len(claims), 1)

    def test_one_claim_per_line_preserved(self):
        answer = (
            "The rover confirmed the presence of sulphur in lunar soil.\n"
            "The mission cost about 450 crore rupees in total."
        )
        claims = claim_splitter.split_claims(answer)
        self.assertEqual(len(claims), 2)

    def test_single_sentence_without_full_stop(self):
        claims = claim_splitter.split_claims(
            "Mangalyaan entered the orbit of Mars in September 2014"
        )
        self.assertEqual(len(claims), 1)


if __name__ == "__main__":
    unittest.main()
