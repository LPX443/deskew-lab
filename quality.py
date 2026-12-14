"""Quality/coverage tradeoff. The abstention heuristic was designed after seeing stress cases."""

import json
from collections import Counter
from pathlib import Path

import cv2

from deskew import estimate
from evaluate import TOLERANCE
from samples import cases, synthesize
from stress import LABELS, stress_image


def assess(rows, generator):
    reasons = Counter()
    total, applied, hits, rejected_good = 0, 0, 0, 0
    for kind, seed, angle in rows:
        total += 1
        result = estimate(generator(kind, seed, angle))
        good = int(abs(result.correction_deg + angle) <= TOLERANCE + 1e-4)
        if result.decision == "apply":
            applied += 1
            hits += good
        else:
            rejected_good += good
            reasons[result.reason] += 1
    return {
        "total": total,
        "applied": applied,
        "successful": hits,
        "wrong": applied - hits,
        "review": total - applied,
        "review_within_tolerance": rejected_good,
        "reasons": dict(reasons),
    }


def run():
    cv2.setNumThreads(1)
    cv2.setRNGSeed(42)
    stress_rows = (
        (k, s, a)
        for k in LABELS
        for s in range(1820, 1824)
        for a in [-11.0, -6.0, -2.0, 0.0, 2.0, 6.0, 11.0]
    )
    metrics = {s: assess(cases(s), synthesize) for s in ["dev", "test"]}
    metrics["stress"] = assess(stress_rows, stress_image)
    directory = Path(__file__).parent / "results"
    directory.mkdir(exist_ok=True)
    (directory / "quality.json").write_text(json.dumps(metrics, indent=2) + "\n", "utf8")
    print(metrics)


if __name__ == "__main__":
    run()
