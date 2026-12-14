"""Batch correction with an abstention path. All image paths remain local."""

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np

from baseline import rotate_image
from candidate import segments, weighted_median


@dataclass(frozen=True)
class Estimate:
    correction_deg: float
    segments: int
    support: float
    decision: str
    reason: str


def estimate(gray):
    angles, lengths = segments(gray)
    if not angles.size:
        return Estimate(0.0, 0, 0.0, "review", "no lines")
    angle = weighted_median(angles, lengths)
    support = float(lengths[np.abs(angles - angle) <= 1.5].sum() / lengths.sum())
    if len(angles) < 5:
        reason = "few lines"
    elif np.ptp(gray) < 18:
        reason = "faded"
    elif support < 0.48:
        reason = "mixed orientations"
    else:
        reason = ""
    return Estimate(angle, len(angles), round(support, 4), "review" if reason else "apply", reason)


def correct(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    result = estimate(gray)
    if result.decision == "review" or abs(result.correction_deg) < 0.10:
        return image.copy(), result
    return rotate_image(image, result.correction_deg), result


def process(path, out):
    entries = (
        sorted(x for x in path.iterdir() if x.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp"})
        if path.is_dir()
        else [path]
    )
    if not entries:
        raise ValueError("No image files found")
    # Each run gets a new folder. No writes to the source path.
    out.mkdir(parents=True, exist_ok=False)
    report = []
    for i, file in enumerate(entries, 1):
        try:
            image = cv2.imdecode(np.fromfile(file, dtype=np.uint8), cv2.IMREAD_COLOR)
            if image is None:
                raise ValueError("unreadable image")
            fixed, result = correct(image)
            name = f"{i:04d}-{result.decision}.png"
            ok, buf = cv2.imencode(".png", fixed)
            if not ok:
                raise ValueError("PNG encoding failed")
            buf.tofile(out / name)
            report.append({"file": file.name, "output": name, **asdict(result)})
        except (cv2.error, OSError, ValueError):
            report.append(
                {"file": file.name, "decision": "error", "reason": "Could not read or write image"}
            )
    (out / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), "utf-8")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Deskew local scans, preserving uncertain cases for review"
    )
    parser.add_argument("input", type=Path)
    parser.add_argument("--out", type=Path, required=True, help="New output folder")
    args = parser.parse_args()
    for row in process(args.input, args.out):
        print(row["file"], row["decision"], row.get("reason", ""))
