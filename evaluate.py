"""
evaluate.py — Week-8 evaluation on the hand-labelled benchmark

Run it with:

    python evaluate.py

What it does
------------
Runs the verification pipeline on every claim in
benchmark/benchmark_claims.json (45 claims across 3 documents,
labelled by hand before the system ever saw them) and reports:

  * overall accuracy, and accuracy per document
  * precision, recall and F1 for each verdict class
  * a confusion matrix (printed, and saved as a graph image)
  * every claim the system got wrong, with the evidence it used

Outputs are saved to benchmark/results.json and
benchmark/confusion_matrix.png so the numbers in the report can
always be traced back to an actual run.
"""

import json
from collections import Counter
from pathlib import Path

import pipeline

BASE_DIR = Path(__file__).resolve().parent
BENCH_DIR = BASE_DIR / "benchmark"
LABELS = ["Supported", "Contradicted", "Insufficient Evidence"]
SHORT = {"Supported": "Supp", "Contradicted": "Contr",
         "Insufficient Evidence": "Insuf"}


def run_benchmark():
    data = json.loads((BENCH_DIR / "benchmark_claims.json").read_text())
    rows = []
    for doc in data["documents"]:
        path = BENCH_DIR / doc["document"]
        chunks = pipeline.load_and_index(str(path))
        print("\n%s — %d chunks indexed" % (doc["document"], chunks))
        for item in doc["claims"]:
            result = pipeline.verify_claim_against_document(item["claim"])
            ok = result["verdict"] == item["expected"]
            rows.append({
                "document": doc["document"],
                "claim": item["claim"],
                "expected": item["expected"],
                "predicted": result["verdict"],
                "confidence": round(result["confidence"], 4),
                "evidence": result["evidence"],
                "retrieval_score": round(result["retrieval_score"], 4),
                "correct": ok,
            })
            print("  %s expected=%-22s predicted=%-22s %.1f%%  %s" % (
                "OK " if ok else "XX ", item["expected"],
                result["verdict"], result["confidence"] * 100,
                item["claim"][:64]))
    return rows


def metrics(rows):
    total = len(rows)
    correct = sum(r["correct"] for r in rows)
    per_class = {}
    for label in LABELS:
        tp = sum(1 for r in rows
                 if r["expected"] == label and r["predicted"] == label)
        fp = sum(1 for r in rows
                 if r["expected"] != label and r["predicted"] == label)
        fn = sum(1 for r in rows
                 if r["expected"] == label and r["predicted"] != label)
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = (2 * precision * recall / (precision + recall)
              if precision + recall else 0.0)
        per_class[label] = {
            "support": tp + fn, "precision": round(precision, 4),
            "recall": round(recall, 4), "f1": round(f1, 4),
        }
    matrix = {exp: {pred: 0 for pred in LABELS} for exp in LABELS}
    for r in rows:
        matrix[r["expected"]][r["predicted"]] += 1
    per_doc = {}
    for doc in sorted({r["document"] for r in rows}):
        sub = [r for r in rows if r["document"] == doc]
        per_doc[doc] = {
            "claims": len(sub),
            "correct": sum(r["correct"] for r in sub),
            "accuracy": round(sum(r["correct"] for r in sub) / len(sub), 4),
        }
    return {
        "total_claims": total,
        "correct": correct,
        "accuracy": round(correct / total, 4),
        "per_document": per_doc,
        "per_class": per_class,
        "confusion_matrix": matrix,
    }


def save_confusion_graph(matrix, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    grid = [[matrix[exp][pred] for pred in LABELS] for exp in LABELS]
    fig, ax = plt.subplots(figsize=(6.2, 5.2))
    fig.patch.set_facecolor("#FAF7F2")
    ax.set_facecolor("#FAF7F2")
    image = ax.imshow(grid, cmap="Greens", vmin=0,
                      vmax=max(max(row) for row in grid) or 1)
    ax.set_xticks(range(len(LABELS)))
    ax.set_yticks(range(len(LABELS)))
    ax.set_xticklabels([SHORT[l] for l in LABELS])
    ax.set_yticklabels([SHORT[l] for l in LABELS])
    ax.set_xlabel("Predicted verdict")
    ax.set_ylabel("Expected (hand-labelled) verdict")
    ax.set_title("Confusion matrix — 45-claim benchmark")
    for i in range(len(LABELS)):
        for j in range(len(LABELS)):
            ax.text(j, i, str(grid[i][j]), ha="center", va="center",
                    fontsize=15, fontweight="bold",
                    color="#ffffff" if grid[i][j] > 6 else "#1c1c1c")
    fig.colorbar(image, ax=ax, shrink=0.85)
    fig.tight_layout()
    fig.savefig(path, dpi=200, facecolor=fig.get_facecolor())
    plt.close(fig)


def main():
    rows = run_benchmark()
    summary = metrics(rows)

    print("\n" + "=" * 68)
    print("RESULTS — %d claims, %d correct, accuracy %.1f%%" % (
        summary["total_claims"], summary["correct"],
        summary["accuracy"] * 100))
    print("=" * 68)
    for doc, d in summary["per_document"].items():
        print("  %-24s %2d/%2d  %.1f%%" % (
            doc, d["correct"], d["claims"], d["accuracy"] * 100))
    print("\n  %-24s %8s %8s %8s %8s" % (
        "Verdict", "Support", "Prec.", "Recall", "F1"))
    for label in LABELS:
        m = summary["per_class"][label]
        print("  %-24s %8d %8.2f %8.2f %8.2f" % (
            label, m["support"], m["precision"], m["recall"], m["f1"]))

    print("\n  Confusion matrix (rows = expected, columns = predicted)")
    print("  %-8s %6s %6s %6s" % ("", *[SHORT[l] for l in LABELS]))
    for exp in LABELS:
        print("  %-8s %6d %6d %6d" % (
            SHORT[exp],
            *[summary["confusion_matrix"][exp][p] for p in LABELS]))

    wrong = [r for r in rows if not r["correct"]]
    if wrong:
        print("\n  Failures (%d):" % len(wrong))
        for r in wrong:
            print("   - [%s] expected %s, predicted %s (%.1f%%)" % (
                r["document"], r["expected"], r["predicted"],
                r["confidence"] * 100))
            print("     claim:    %s" % r["claim"])
            print("     evidence: %s" % r["evidence"][:160])

    out = {"summary": summary, "rows": rows}
    (BENCH_DIR / "results.json").write_text(json.dumps(out, indent=2))
    save_confusion_graph(summary["confusion_matrix"],
                         BENCH_DIR / "confusion_matrix.png")
    print("\nSaved benchmark/results.json and "
          "benchmark/confusion_matrix.png")


if __name__ == "__main__":
    main()
