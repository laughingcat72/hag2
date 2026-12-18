"""python -m unittest -v test_quality"""

import json
import unittest

from PIL import Image, ImageDraw, ImageFilter

from quality import assess_quality


class QualityTests(unittest.TestCase):
    def test_exposure(self):
        for value, code in ((20, "too_dark"), (240, "too_bright")):
            info = assess_quality(Image.new("L", (320, 240), value))
            self.assertEqual(info["flags"], [code])
            self.assertEqual(len(info["warnings_ru"]), 1)
            self.assertIsNone(info["detail_ratio"])

    def test_highlight_clipping(self):
        image = Image.new("RGB", (320, 240), "gray")
        image.paste("white", (0, 0, 160, 240))
        info = assess_quality(image)
        self.assertEqual(info["highlight_fraction"], 0.5)
        self.assertEqual(info["flags"], ["too_bright"])

    def test_resolution_and_extreme_aspect(self):
        for size in ((1, 1), (64, 96), (2000, 1), (1, 1500)):
            info = assess_quality(Image.new("RGB", size, "gray"))
            self.assertEqual(info["flags"], ["low_resolution"])
            json.dumps(info, allow_nan=False)

    def test_blur_and_invariance(self):
        image = Image.new("RGB", (1024, 512), (40, 40, 40))
        draw = ImageDraw.Draw(image)
        for x in range(0, image.width, 64):
            draw.rectangle((x, 0, x + 31, 511), fill=(200, 200, 200))
        before = image.tobytes()
        self.assertEqual(assess_quality(image)["flags"], [])
        self.assertEqual(image.tobytes(), before)
        blurred = image.filter(ImageFilter.GaussianBlur(6))
        self.assertEqual(assess_quality(blurred)["flags"], ["blur"])

    def test_uniform_surface(self):
        info = assess_quality(Image.new("RGB", (640, 640), "gray"))
        self.assertEqual(info["flags"], ["blur"])
        self.assertEqual(info["detail_ratio"], 0)
        json.dumps(info, allow_nan=False)


if __name__ == "__main__":
    unittest.main()
