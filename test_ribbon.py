"""Synthetic and file round-trip checks. No challenge data required."""
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from ribbon import interpolate, save_stack


class RibbonTest(unittest.TestCase):
    def setUp(self):
        self.x = np.zeros((64, 72), np.uint8)
        self.x[:, 19:22] = 1
        self.x[:, 38:41] = 1
        self.y = np.roll(self.x, 8, axis=1)

    def test_known_motion(self):
        out, review = interpolate(self.x, self.y, 8)
        self.assertEqual(out.shape, (7, 64, 72))
        self.assertEqual(review.dtype, np.float32)
        self.assertTrue(0 <= np.nanmin(review) <= np.nanmax(review) <= 1)
        for i, labels in enumerate(out, 1):
            np.testing.assert_array_equal(labels[10:-10, 10:-10],
                                          np.roll(self.x, i, axis=1)[10:-10, 10:-10])

    def test_reversal(self):
        a, b = self.x.copy(), self.y.copy()
        a[:, :8] = 2
        b[:, -10:] = 2
        p, s = interpolate(a, b, 5)
        q, t = interpolate(b, a, 5)
        np.testing.assert_array_equal(p, q[::-1])
        np.testing.assert_allclose(s, t[::-1], atol=2e-5, equal_nan=True)

    def test_unknown_and_still(self):
        for a in [self.x, self.x*0, self.x*2]:
            p, _ = interpolate(a, a, 3)
            np.testing.assert_array_equal(p, np.stack([a, a]))
        p, s = interpolate(self.x, np.full_like(self.x, 2), 4)
        self.assertTrue((p == 2).all() and np.isnan(s).all())

    def test_invalid(self):
        for a, b, gap in [(self.x, self.y[:4], 8), (self.x*3, self.y, 4),
                          (self.x, self.y, 1), (self.x, self.y, 2.5)]:
            with self.assertRaises(ValueError):
                interpolate(a, b, gap)

    def test_cli(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            stack, out = root/'stack.tif', root/'pred'
            # Arbitrary interiors. The frontend may only read the endpoints.
            save_stack([self.x, self.y*0, self.y*2, self.x*0, self.y], stack)
            expected = interpolate(self.x, self.y, 4)
            cmd = [sys.executable, 'ribbon.py', str(stack), '0', '4', str(out)]
            subprocess.run(cmd, check=True, capture_output=True)
            for file, frames in zip(['proposals.tif', 'review.tif'], expected):
                with Image.open(out/file) as im:
                    self.assertEqual(im.n_frames, 3)
                    for i, value in enumerate(frames):
                        im.seek(i)
                        np.testing.assert_array_equal(np.array(im), value)
            self.assertNotEqual(subprocess.run(cmd, capture_output=True).returncode, 0)


if __name__ == '__main__':
    unittest.main()
