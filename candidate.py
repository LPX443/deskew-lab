"""用线段方向替代直线法向量，按线段长度取方向的加权中位数。"""

import cv2
import numpy as np


def fold_angle(deg):
    """只处理接近水平或垂直的版面，将方向折叠到 [-45,45)。"""
    return (deg + 45.0) % 90.0 - 45.0


def weighted_median(angles, lengths):
    order = np.argsort(angles, kind="stable")
    mass = np.cumsum(lengths[order])
    return float(angles[order[np.searchsorted(mass, mass[-1] * 0.5)]])


def segments(gray):
    if gray.ndim != 2 or gray.dtype != np.uint8:
        raise ValueError("需要 uint8 单通道图像")
    scale = min(gray.shape)
    if scale < 24 or np.ptp(gray) < 5:
        return np.array([]), np.array([])
    blurred = cv2.GaussianBlur(gray, (3, 3), 0.7)
    binary = cv2.adaptiveThreshold(
        blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 25, 10
    )
    edges = cv2.Canny(binary, 50, 150)
    segs = cv2.HoughLinesP(
        edges,
        1,
        np.pi / 720,
        threshold=max(20, round(scale * 0.08)),
        minLineLength=max(20, round(scale * 0.13)),
        maxLineGap=max(5, round(scale * 0.018)),
    )
    if segs is None:
        return np.array([]), np.array([])
    x1, y1, x2, y2 = segs[:, 0, :].astype(np.float64).T
    length = np.hypot(x2 - x1, y2 - y1)
    angles = fold_angle(np.rad2deg(np.arctan2(y2 - y1, x2 - x1)))
    good = np.abs(angles) <= 20
    return angles[good], length[good]


def correction(gray):
    angles, lengths = segments(gray)
    return weighted_median(angles, lengths) if angles.size else 0.0
