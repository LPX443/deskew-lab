"""Build a self-contained, offline comparison gallery from synthetic examples."""

import base64
import json
from pathlib import Path

import cv2
import numpy as np

from deskew import correct
from evaluate import measure
from samples import synthesize
from stress import stress_image

HERE = Path(__file__).parent


def display(image):
    scale = min(700 / image.shape[1], 500 / image.shape[0])
    img = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    canvas = np.full((540, 740), 255, np.uint8)
    top, left = (540 - img.shape[0]) // 2, (740 - img.shape[1]) // 2
    canvas[top : top + img.shape[0], left : left + img.shape[1]] = img
    ok, encoded = cv2.imencode(".jpg", canvas, [cv2.IMWRITE_JPEG_QUALITY, 92])
    if not ok:
        raise RuntimeError("JPEG encoding failed")
    return "data:image/jpeg;base64," + base64.b64encode(encoded).decode()


def build():
    examples = []
    for label, kind, seed, angle in [
        ("短票据", "receipt", 730, 8.5),
        ("纯文本", "text", 830, -8.5),
        ("表格", "form", 630, 12),
        ("褪色表格", "faded", 930, -6),
        ("斜线干扰", "overlay", 1030, -6),
        ("压力 · 稀疏文字", "sparse", 1821, -11),
        ("压力 · 单条斜线", "stamp", 1820, 6),
    ]:
        generator = stress_image if kind in ("sparse", "stamp") else synthesize
        gray = generator(kind, seed, angle)
        corrected, stats = correct(gray)
        errors = measure(gray, angle)
        examples.append(
            {
                "title": label,
                "kind": kind,
                "seed": seed,
                "angle": angle,
                "raw": display(gray),
                "output": display(corrected),
                "reason": stats.reason,
                "segments": stats.segments,
                "support": stats.support,
                "decision": stats.decision,
                "angleOut": round(stats.correction_deg, 3),
                "before": round(errors["before_error"], 3),
                "after": round(errors["after_error"], 3),
            }
        )
    target = HERE / "docs"
    target.mkdir(exist_ok=True)
    template = (HERE / "viewer.html").read_text("utf-8")
    (target / "demo.html").write_text(
        template.replace("/*SAMPLES*/[]", json.dumps(examples, ensure_ascii=False)), "utf-8"
    )
    for row in examples:
        print(
            row["title"],
            row["angle"],
            row["angleOut"],
            row["decision"],
            row["before"],
            row["after"],
        )


if __name__ == "__main__":
    build()
