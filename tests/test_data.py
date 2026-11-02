"""
Tests that do NOT need the model — run them anytime with:
    python -m unittest discover tests -v

The model itself is checked by running main.py.
"""
import json
import os
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class TestTestData(unittest.TestCase):
    def test_test_claims_file_is_valid(self):
        with open(os.path.join(ROOT, "test_claims.json"), encoding="utf-8") as f:
            tests = json.load(f)

        self.assertGreaterEqual(len(tests), 10)

        allowed = {"Supported", "Contradicted", "Insufficient Evidence"}
        counts = {label: 0 for label in allowed}
        for item in tests:
            self.assertIn(item["expected"], allowed)
            self.assertTrue(item["claim"].strip())
            self.assertTrue(item["evidence"].strip())
            counts[item["expected"]] += 1

        # A useful test set needs examples of EVERY verdict,
        # not only the easy "Supported" ones.
        for label, count in counts.items():
            self.assertGreaterEqual(count, 2, f"Need at least 2 examples of: {label}")


if __name__ == "__main__":
    unittest.main()
