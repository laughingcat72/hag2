"""Проверка дополнительных преобразований без весов и реальных данных."""

import unittest
import numpy as np
from PIL import Image
from stress import transform


class StressTests(unittest.TestCase):
    def setUp(self):
        self.image = Image.new("RGB", (43, 26))
        self.image.paste("white", (12, 4, 41, 18))
        self.gt = np.array([[12, 4, 41, 18, 2], [0, 0, 43, 26, 1]], dtype=np.float32)

    def test_rotate_against_pixels(self):
        image, labels = transform("rotate90", self.image, self.gt)
        self.assertEqual(image.size, (26, 43))
        self.assertEqual(image.getbbox(), (4, 2, 18, 31))
        np.testing.assert_array_equal(labels[0], [*image.getbbox(), 2])
        np.testing.assert_array_equal(labels[1], [0, 0, 26, 43, 1])
        for _ in range(3):
            image, labels = transform("rotate90", image, labels)
        np.testing.assert_array_equal(labels, self.gt)
        np.testing.assert_array_equal(image, self.image)

    def test_no_targets(self):
        _, labels = transform("rotate90", self.image, self.gt[:0])
        self.assertEqual(labels.shape, (0, 5))

    def test_non_geometric(self):
        for mode in ("defocus", "jpeg", "low_contrast"):
            with self.subTest(mode=mode):
                result, labels = transform(mode, self.image, self.gt)
                self.assertEqual(result.size, self.image.size)
                self.assertEqual(result.mode, "RGB")
                np.testing.assert_array_equal(labels, self.gt)
                self.assertFalse(np.array_equal(result, self.image))
                again, _ = transform(mode, self.image, self.gt)
                np.testing.assert_array_equal(result, again)

    def test_disk(self):
        point = Image.new("RGB", (9, 9))
        point.putpixel((4, 4), (130, 130, 130))
        result, _ = transform("defocus", point, self.gt[:0])
        y, x = np.indices((9, 9))
        expected = 10 * ((x - 4) ** 2 + (y - 4) ** 2 <= 4)
        np.testing.assert_array_equal(np.asarray(result)[:, :, 0], expected)


if __name__ == "__main__":
    unittest.main()
