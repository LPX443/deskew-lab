"""原 OpenCV 课程程序中的倾角检测和画布扩展函数，保留原逻辑作为回归基线。"""

import cv2
import numpy as np


def detect_skew_angle(gray_img):
    """基于霍夫直线检测计算文档倾斜角度"""
    edges = cv2.Canny(gray_img, 50, 150, apertureSize=3)
    lines = cv2.HoughLines(edges, 1, np.pi / 180, threshold=200)

    angles = []
    if lines is not None:
        for line in lines:
            _rho, theta = line[0]
            angle = np.rad2deg(theta)
            # 调整为 -45° 到 45° 之间的倾斜角
            if 0 < angle < 45:
                angle = 90 - angle
            elif 45 <= angle <= 135:
                angle = angle - 90
            elif 135 < angle < 180:
                angle = angle - 180
            if -45 <= angle <= 45:
                angles.append(angle)

    if len(angles) == 0:
        return 0.0
    return np.median(angles)


def rotate_image(img, angle):
    """绕图像中心旋转校正，返回校正后的彩色图，自动扩展画布"""
    h, w = img.shape[:2]
    center = (w // 2, h // 2)
    rot_mat = cv2.getRotationMatrix2D(center, angle, 1.0)

    cos = abs(rot_mat[0, 0])
    sin = abs(rot_mat[0, 1])
    new_w = int((h * sin) + (w * cos))
    new_h = int((h * cos) + (w * sin))

    rot_mat[0, 2] += (new_w / 2) - center[0]
    rot_mat[1, 2] += (new_h / 2) - center[1]

    rotated = cv2.warpAffine(
        img,
        rot_mat,
        (new_w, new_h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(255, 255, 255),
    )
    return rotated
