"""额外的边界试验，不对其选参，结果不并入常规测试集。"""

import csv
import json
from pathlib import Path

import cv2
import numpy as np

from evaluate import measure, summary
from samples import synthesize

LABELS = {"sparse": "稀疏短文本", "shadow": "极低对比度", "stamp": "文字稀疏且有斜线"}


def stress_image(kind, seed, angle):
    rng = np.random.default_rng(seed)
    if kind == "shadow":
        # 将一份已有表格压缩为仅约 5% 的灰度跨度，模拟近乎褪色的表单
        src = synthesize("form", seed, angle)
        return np.rint(215 + (src.astype(np.float32) - 200) * 0.05).astype(np.uint8)
    page = np.full((560, 720), 246, np.uint8)
    for i in range(2):
        x = int(rng.integers(100, 450))
        cv2.putText(
            page,
            "A-" + str(rng.integers(10, 99)),
            (x, 130 + i * 188),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.66,
            60,
            1,
            cv2.LINE_AA,
        )
    if kind == "stamp":
        cv2.line(page, (154, 420), (602, 346), 84, 3, cv2.LINE_AA)
    rot = cv2.getRotationMatrix2D((360, 280), angle, 1.0)
    return cv2.warpAffine(page, rot, (720, 560), borderValue=246)


def run():
    cv2.setNumThreads(1)
    cv2.setRNGSeed(42)
    out = Path(__file__).resolve().parent / "results" / "stress"
    out.mkdir(parents=True, exist_ok=True)
    results = []
    for kind in LABELS:
        for seed in range(1820, 1824):
            for a in [-11.0, -6.0, -2.0, 0.0, 2.0, 6.0, 11.0]:
                results.append(
                    dict(kind=kind, seed=seed, tilt=a, **measure(stress_image(kind, seed, a), a))
                )
    with (out / "cases.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(results[0]))
        w.writeheader()
        w.writerows(results)
    metrics = {
        "overall": summary(results),
        "by_type": {k: summary([r for r in results if r["kind"] == k]) for k in LABELS},
    }
    (out / "summary.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf8"
    )
    print(metrics)


if __name__ == "__main__":
    run()
