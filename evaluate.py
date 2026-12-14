"""回归评测入口。默认单独检查开发集，--split test 运行独立留出的版面和噪声种子。"""

import argparse
import csv
import json
import platform
from pathlib import Path

import cv2
import numpy as np

from baseline import detect_skew_angle
from candidate import correction
from samples import NAMES, cases, synthesize

ROOT = Path(__file__).resolve().parent
TOLERANCE = 1.0


def measure(image, angle):
    old = float(detect_skew_angle(image))
    new = float(correction(image))
    # 输入旋转角度加校正角度等于理论残留夹角，不二次调用被测检测器自评。
    e0 = abs(angle + old)
    e1 = abs(angle + new)
    return {
        "original": old,
        "revised": new,
        "before_error": e0,
        "after_error": e1,
        "original_pass": int(e0 <= TOLERANCE + 1e-4),
        "revised_pass": int(e1 <= TOLERANCE + 1e-4),
    }


def summary(records):
    def mean(k):
        return round(float(np.mean([r[k] for r in records])), 4)

    return {
        "count": len(records),
        "baseline_hits": sum(r["original_pass"] for r in records),
        "revised_hits": sum(r["revised_pass"] for r in records),
        "fixed": sum(r["original_pass"] == 0 and r["revised_pass"] == 1 for r in records),
        "regressions": sum(r["original_pass"] == 1 and r["revised_pass"] == 0 for r in records),
        "failed_both": sum(r["original_pass"] == 0 and r["revised_pass"] == 0 for r in records),
        "baseline_mae": mean("before_error"),
        "revised_mae": mean("after_error"),
    }


def compare(split):
    cv2.setNumThreads(1)
    cv2.setRNGSeed(42)
    output = ROOT / "results" / split
    output.mkdir(parents=True, exist_ok=True)
    records = []
    for kind, seed, tilt in cases(split):
        image = synthesize(kind, seed, tilt)
        stats = measure(image, tilt)
        records.append({"kind": kind, "seed": seed, "tilt": tilt, **stats})
    with (output / "cases.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader()
        for row in records:
            writer.writerow({k: round(v, 6) if isinstance(v, float) else v for k, v in row.items()})
    metrics = {
        "split": split,
        "limit_deg": TOLERANCE,
        "environment": {
            "Python": platform.python_version(),
            "NumPy": np.__version__,
            "OpenCV": cv2.__version__,
        },
        "overall": summary(records),
        "by_type": {k: summary([r for r in records if r["kind"] == k]) for k in NAMES},
    }
    (output / "summary.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf8"
    )
    print(
        "样本类型 / 总图数 / 原版通过 / 改进版通过 / 原版平均绝对误差 / 改进版平均绝对误差 / 回退"
    )
    for kind, s in [*metrics["by_type"].items(), ("合计", metrics["overall"])]:
        print(
            NAMES.get(kind, kind),
            s["count"],
            s["baseline_hits"],
            s["revised_hits"],
            s["baseline_mae"],
            s["revised_mae"],
            s["regressions"],
        )
    return records, metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["dev", "test"], default="dev")
    compare(parser.parse_args().split)
