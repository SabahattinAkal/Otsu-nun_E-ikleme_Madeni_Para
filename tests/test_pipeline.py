import unittest

import cv2
import numpy as np

from otsu_coin_vision.pipeline import build_stage_montage, run_pipeline


def coin_scene(background: int, foreground: int) -> np.ndarray:
    image = np.full((220, 320, 3), background, dtype=np.uint8)
    for center, radius in [((65, 65), 26), ((170, 70), 31), ((110, 165), 23)]:
        cv2.circle(image, center, radius, (foreground,) * 3, -1)
    return image


class PipelineTests(unittest.TestCase):
    def test_counts_separated_bright_coins(self) -> None:
        result = run_pipeline(coin_scene(15, 225), blur_kernel=5, morph_kernel=3)
        self.assertEqual(result.coin_count, 3)
        self.assertTrue(all(item.circularity > 0.8 for item in result.detections))
        self.assertEqual(result.cleaned_mask.shape, (220, 320))

    def test_handles_dark_objects_on_bright_background(self) -> None:
        result = run_pipeline(coin_scene(235, 20), blur_kernel=5, morph_kernel=3)
        self.assertEqual(result.coin_count, 3)

    def test_montage_contains_six_stages(self) -> None:
        result = run_pipeline(coin_scene(10, 240), blur_kernel=5, morph_kernel=3)
        montage = build_stage_montage(result)
        self.assertEqual(montage.shape[1], 320 * 3)
        self.assertEqual(montage.shape[0], 2 * (220 + 34))

    def test_rejects_even_kernel(self) -> None:
        with self.assertRaises(ValueError):
            run_pipeline(coin_scene(0, 255), blur_kernel=4)


if __name__ == "__main__":
    unittest.main()
