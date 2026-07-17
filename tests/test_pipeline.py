import unittest

import cv2
import numpy as np

from otsu_coin_vision.pipeline import build_stage_montage, run_pipeline
from otsu_coin_vision.evaluation import binary_mask_metrics, count_metrics, otsu_threshold_analysis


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

    def test_watershed_separates_touching_objects(self) -> None:
        image = np.full((260, 360, 3), 15, dtype=np.uint8)
        cv2.circle(image, (130, 130), 55, (235, 235, 235), -1)
        cv2.circle(image, (230, 130), 55, (235, 235, 235), -1)
        contour_result = run_pipeline(image, blur_kernel=5, morph_kernel=3, min_circularity=0.3)
        watershed_result = run_pipeline(
            image,
            blur_kernel=5,
            morph_kernel=3,
            min_circularity=0.3,
            method="watershed",
            watershed_peak_ratio=0.7,
        )
        self.assertEqual(contour_result.coin_count, 1)
        self.assertEqual(watershed_result.coin_count, 2)
        self.assertIsNotNone(watershed_result.watershed_labels)

    def test_segmentation_and_count_metrics(self) -> None:
        truth = np.zeros((20, 20), dtype=np.uint8)
        truth[4:16, 4:16] = 255
        prediction = truth.copy()
        metrics = binary_mask_metrics(prediction, truth)
        self.assertEqual(metrics["iou"], 1.0)
        self.assertEqual(count_metrics(3, 3)["count_accuracy"], 1.0)

    def test_otsu_objective_explains_selected_threshold(self) -> None:
        gray = np.vstack([np.full((20, 40), 25, dtype=np.uint8), np.full((20, 40), 210, dtype=np.uint8)])
        analysis = otsu_threshold_analysis(gray)
        self.assertIn(analysis["selected_threshold"], range(25, 210))
        self.assertGreater(analysis["maximum_between_class_variance"], 0)
        self.assertAlmostEqual(analysis["foreground_fraction_at_selected"], 0.5)


if __name__ == "__main__":
    unittest.main()
