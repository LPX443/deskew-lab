"""固定合成输入，只模拟平面旋转、线条和文字，不读外部图片。"""

import cv2
import numpy as np

NAMES = {
    "form": "横纵表格",
    "receipt": "小幅票据",
    "text": "纯文本",
    "faded": "低对比度表格",
    "overlay": "斜线干扰",
}
ANGLES = {
    "dev": (-11, -7, -4, -1.5, 0, 1.5, 4, 7, 11),
    "test": (-12, -8.5, -6, -4, -2.5, -1, 0, 1, 2.5, 4, 6, 8.5, 12),
}
SEEDS = {"dev": 70, "test": 630}
REPS = {"dev": 2, "test": 5}


def cases(split):
    for j, kind in enumerate(NAMES):
        for trial in range(REPS[split]):
            seed = SEEDS[split] + 100 * j + trial
            for angle in ANGLES[split]:
                yield kind, seed, float(angle)


def synthesize(kind, seed, tilt):
    rng = np.random.default_rng(seed)

    def rand(a, b):
        return int(rng.integers(a, b))

    w, h = (256, 402) if kind == "receipt" else (704, 496)
    pale = kind == "faded"
    bg, ink = (207, rand(150, 182)) if pale else (247, rand(23, 70))
    page = np.full((h, w), bg, np.uint8)
    aa = cv2.LINE_AA

    def text(s, x, y, scale=0.46, bold=1):
        cv2.putText(page, s, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, ink, bold, aa)

    def line(x1, y1, x2, y2):
        cv2.line(page, (x1, y1), (x2, y2), ink, 1, aa)

    if kind == "receipt":
        left = rand(24, 33)
        right = w - left
        text("RECEIPT", left, 37, 0.69, 2)
        text("No. " + str(rand(1800, 9900)), left, 59)
        line(left, 75, right, 75)
        for y in range(102, 314, 29):
            text("Item " + str(rand(11, 98)), left, y, 0.43)
            text(str(rand(11, 90)) + ".00", right - 49, y, 0.43)
        line(left, 333, right, 333)
        text("Total", left, 365, 0.54)
        text(str(rand(105, 960)) + ".00", right - 65, 365, 0.49)
    elif kind in ("text", "overlay"):
        x0 = rand(36, 62)
        text("Document sample", x0, 44, 0.7, 2)
        words = [
            "item",
            "signal",
            "data",
            "device",
            "page",
            "test",
            "lab",
            "output",
            "screen",
            "sample",
            "paper",
            "notes",
            "run",
            "team",
        ]
        linespace = rand(22, 30) if kind == "text" else rand(35, 46)
        for y in range(82, h - 29, linespace):
            sentence = " ".join(rng.choice(words, rand(5, 12)))
            text(sentence[:58], x0 + rand(0, 13), y, 0.48)
        if kind == "overlay":
            # 模拟文本上额外叠加的斜向批注，版面基准仍为正文方向
            for _ in range(rand(2, 6)):
                px = rand(46, 160)
                py = rand(116, h - 85)
                cv2.line(
                    page, (px, py), (px + rand(300, 488), py - rand(45, 98)), rand(40, 115), 2, aa
                )
    else:
        x = rand(24, 59)
        text("EVALUATION FORM", x, 52, 0.74, 2)
        text("LAB - " + str(rand(100, 999)), w - x - 110, 52, 0.49)
        yy = list(range(81, h - 24, rand(29, 45)))
        xx = np.linspace(x, w - x, rand(4, 7), dtype=int)
        for y in yy:
            line(x, y, w - x, y)
        for col in xx:
            line(int(col), yy[0], int(col), yy[-1])
        for row, y in enumerate(yy[:-1]):
            for col in xx[:-1]:
                if rand(0, 10) > 1:
                    text(str(rand(1000, 9900)), int(col) + 14, y + 22, 0.46)
    # 测试生成器采用独立的仿射矩阵，不调用被测程序。倾角为逆时针正。
    size = (int(w * 1.36), int(h * 1.36))
    matrix = cv2.getRotationMatrix2D((w / 2, h / 2), tilt, 1)
    matrix[:, 2] += np.array([(size[0] - w) / 2, (size[1] - h) / 2])
    image = cv2.warpAffine(page, matrix, size, borderValue=bg, flags=cv2.INTER_LINEAR)
    if pale:
        grad = np.linspace(-16, 15, image.shape[1])[None, :]
        noise = rng.normal(0, rand(3, 8), image.shape)
        image = np.clip(image + noise + grad, 0, 255).astype(np.uint8)
        image = cv2.GaussianBlur(image, (3, 3), 0.8)
    return image
