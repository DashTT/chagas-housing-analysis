"""Check the rounded test results from the earlier Loja evaluation."""

import csv
from decimal import Decimal
from pathlib import Path


RESULTS = Path(__file__).resolve().parents[1] / "evidence" / "loja_test.csv"
TEST_SIZE = 192
CAPACITY = TEST_SIZE * 40 // 100


def unique_count(candidates, ratio, reported):
    """Keep a count only if it is the sole match at the published precision."""
    target = Decimal(reported)
    matches = [n for n in candidates if ratio(n).quantize(target) == target]
    if len(matches) != 1:
        raise ValueError(f"Expected one integer match for {reported}, got {len(matches)}")
    return matches[0]


def counts(row):
    flagged = unique_count(
        range(1, TEST_SIZE + 1), lambda n: Decimal(100 * n) / TEST_SIZE, row["flagged_percent"]
    )
    caught = unique_count(
        range(1, flagged + 1), lambda n: Decimal(n) / flagged, row["precision"]
    )
    # Missed positives can only come from the homes outside the flagged set.
    positives = unique_count(
        range(caught, caught + TEST_SIZE - flagged + 1),
        lambda n: Decimal(caught) / n, row["recall"]
    )
    return flagged, caught, positives


def audit(path=RESULTS):
    with path.open(encoding="utf-8", newline="") as source:
        rows = list(csv.DictReader(source))
    results = {row["model"]: counts(row) for row in rows}
    if len(rows) != 3 or results.keys() != {"SVM", "Random forest", "Neural network"}:
        raise ValueError("Expected one row per classifier")
    if len({positives for _, _, positives in results.values()}) != 1:
        raise ValueError("Inconsistent positive totals for the shared test set")
    if results["SVM"][0] != 85:
        raise ValueError("SVM count differs from the 85 reported in the study")
    return results


if __name__ == "__main__":
    results = audit()
    print(f"Loja, 2005 | {TEST_SIZE} test homes | 40% scenario: {CAPACITY} visits")
    print("Counts inferred from rounded test metrics. No models were refitted.")
    for model, (flagged, caught, positives) in results.items():
        print(f"{model}: {flagged} flagged ({flagged - CAPACITY:+d} vs. capacity), "
              f"{caught}/{positives} positives identified")
