import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np

from deskew import correct, process
from samples import synthesize
from stress import stress_image


class QualityTests(unittest.TestCase):
    def test_sparse_never_overwrite(self):
        image = stress_image("sparse", 1821, -11)
        out, result = correct(image)
        self.assertEqual(result.decision, "review")
        np.testing.assert_array_equal(image, out)
        self.assertIsNot(image, out)

    def test_color_form(self):
        image = cv2.cvtColor(synthesize("form", 630, 12), cv2.COLOR_GRAY2BGR)
        corrected, result = correct(image)
        self.assertEqual(result.decision, "apply")
        self.assertLess(abs(result.correction_deg + 12), 1)
        self.assertEqual(corrected.shape[2], 3)

    def test_batch(self):
        with TemporaryDirectory() as temp:
            base = Path(temp)
            _, buf = cv2.imencode(".png", synthesize("text", 830, 4))
            buf.tofile(base / "样例.png")
            (base / "bad.png").write_bytes(b"")
            rows = process(base, base / "export")
            self.assertEqual(len(rows), 2)
            self.assertIn("error", [r["decision"] for r in rows])
            self.assertTrue((base / "export" / "report.json").exists())
            with self.assertRaises(FileExistsError):
                process(base, base / "export")
