"""
main.py — Version-1 demo

Two modes:

  1. Test mode (default): runs every example in test_claims.json
     through the verifier and tells you how many it got right.
     Your Week 2 checkpoint is: at least 10 out of 12 correct.

  2. Interactive mode: you type your own evidence and claim
     and see the verdict live. This is how you will demo the
     idea to your guide before any UI exists.

Run:
    python main.py            -> test mode
    python main.py --ask      -> interactive mode
"""

import json
import sys

from verifier import verify_claim


def run_tests():
    with open("test_claims.json", encoding="utf-8") as f:
        tests = json.load(f)

    print(f"\nRunning {len(tests)} test claims...\n")
    print("-" * 70)

    correct = 0
    for i, test in enumerate(tests, start=1):
        result = verify_claim(test["evidence"], test["claim"])
        passed = result["verdict"] == test["expected"]
        if passed:
            correct += 1

        status = "PASS" if passed else "FAIL"
        print(f"Test {i}: [{status}]")
        print(f"  Claim:    {test['claim']}")
        print(f"  Expected: {test['expected']}")
        print(f"  Got:      {result['verdict']}  (confidence: {result['confidence']:.2f})")
        print("-" * 70)

    print(f"\nResult: {correct}/{len(tests)} correct")
    if correct >= 10:
        print("Week 2 checkpoint PASSED — your Version-1 verifier works.")
    else:
        print("Not at 10 yet. Don't panic: note WHICH ones failed and why.")
        print("Failure notes like that become your Week 8 evaluation chapter.")


def run_interactive():
    print("\nInteractive mode. Press Ctrl+C or type 'quit' to stop.\n")
    while True:
        evidence = input("Evidence (trusted text): ").strip()
        if evidence.lower() == "quit":
            break
        claim = input("Claim (to check):       ").strip()
        if claim.lower() == "quit":
            break
        if not evidence or not claim:
            print("Please type both an evidence and a claim.\n")
            continue

        result = verify_claim(evidence, claim)
        print(f"\n  Verdict:    {result['verdict']}")
        print(f"  Confidence: {result['confidence']:.2f}")
        print(f"  All scores: {result['scores']}\n")


if __name__ == "__main__":
    if "--ask" in sys.argv:
        run_interactive()
    else:
        run_tests()
