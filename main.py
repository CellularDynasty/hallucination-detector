"""
main.py — Hallucination Detector, Version-2 entry point.

Version-2 verifies claims against a REAL DOCUMENT. The system
loads the document, finds the evidence itself, and only then
judges the claim. No hand-typed evidence.

Three ways to run it
--------------------
1. Test mode (default) — the Week-4 checkpoint:

       python main.py

   Loads sample_document.txt, indexes it, then verifies every
   claim in test_claims_v2.json against the document and compares
   each verdict with the expected one. Checkpoint: 8/8 correct.

2. Single claim against any document:

       python main.py --doc my_document.pdf --claim "Some claim."

   (.txt and .pdf documents are supported.)

3. Interactive mode — verify claim after claim against a document:

       python main.py --ask --doc my_document.pdf

   Type claims one per line; type "quit" to stop. If --doc is
   omitted, the bundled sample_document.txt is used.

4. Whole-answer mode (Version-3) — split an answer into claims,
   verify each one, and print a hallucination score:

       python main.py --doc my_document.pdf --answer "Full answer text."

   The web interface (app.py, run with `streamlit run app.py`)
   does the same thing with file upload and visual results.
"""

import argparse
import json
import sys
from pathlib import Path

import pipeline

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_DOC = BASE_DIR / "sample_document.txt"
TEST_FILE = BASE_DIR / "test_claims_v2.json"


def run_tests():
    print("Loading document: %s" % DEFAULT_DOC.name)
    n = pipeline.load_and_index(str(DEFAULT_DOC))
    print("Document split into %d chunks and indexed.\n" % n)

    tests = json.loads(TEST_FILE.read_text(encoding="utf-8"))
    correct = 0
    for i, test in enumerate(tests, 1):
        result = pipeline.verify_claim_against_document(test["claim"])
        ok = result["verdict"] == test["expected"]
        correct += ok
        print("Test %d: %s" % (i, "PASS" if ok else "FAIL"))
        print(pipeline.format_result(result))
        print("Expected:         %s\n" % test["expected"])

    print("Result: %d/%d correct" % (correct, len(tests)))
    if correct == len(tests):
        print("— Version-2 checkpoint PASSED")
    return 0 if correct == len(tests) else 1


def run_single(doc_path, claim):
    n = pipeline.load_and_index(doc_path)
    print("Document split into %d chunks and indexed.\n" % n)
    result = pipeline.verify_claim_against_document(claim)
    print(pipeline.format_result(result))
    return 0


def run_answer(doc_path, answer_text):
    n = pipeline.load_and_index(doc_path)
    print("Document split into %d chunks and indexed.\n" % n)
    report = pipeline.verify_answer(answer_text)
    if report["total"] == 0:
        print("No checkable claims found in that answer.")
        return 0
    for i, result in enumerate(report["results"], 1):
        print("--- Claim %d of %d ---" % (i, report["total"]))
        print(pipeline.format_result(result))
        print()
    print(
        "Summary: %d claims | %d Supported | %d Contradicted | "
        "%d Insufficient Evidence"
        % (
            report["total"],
            report["supported"],
            report["contradicted"],
            report["insufficient"],
        )
    )
    print("Hallucination score: %.1f%% of claims contradicted"
          % report["hallucination_score"])
    return 0


def run_interactive(doc_path):
    n = pipeline.load_and_index(doc_path)
    print("Document split into %d chunks and indexed." % n)
    print('Type a claim and press Enter. Type "quit" to stop.\n')
    while True:
        try:
            claim = input("Claim: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if claim.lower() in ("quit", "exit", ""):
            if claim:
                break
            continue
        result = pipeline.verify_claim_against_document(claim)
        print(pipeline.format_result(result))
        print()
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Hallucination Detector Version-2: "
        "verify claims against a document."
    )
    parser.add_argument(
        "--doc",
        help="Path to a .txt or .pdf document (default: sample_document.txt)",
    )
    parser.add_argument("--claim", help="Verify this single claim and exit.")
    parser.add_argument(
        "--answer",
        help="Verify this whole answer (split into claims) and exit.",
    )
    parser.add_argument(
        "--ask",
        action="store_true",
        help="Interactive mode: verify claims typed one by one.",
    )
    args = parser.parse_args(argv)

    doc = args.doc or str(DEFAULT_DOC)

    if args.claim:
        return run_single(doc, args.claim)
    if args.answer:
        return run_answer(doc, args.answer)
    if args.ask:
        return run_interactive(doc)
    if args.doc:
        parser.error("--doc needs --claim, --answer or --ask (or run plain for test mode)")
    return run_tests()


if __name__ == "__main__":
    sys.exit(main())
