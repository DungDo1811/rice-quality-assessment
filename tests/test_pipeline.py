"""Chạy: python -m unittest discover -s tests"""
import sys
import unittest
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.classification import classify_grains
from src.config import DEFAULT_SEGMENT_CFG
from src.features import extract_features_for_grains
from src.preprocessing import process_image_dual_branch, resize_keep_aspect
from src.segmentation import extract_grain_instances, separate_touching_grains_watershed, threshold_and_morph

WHITE = (185, 195, 200)


def scene(*extra, size=(1200, 1600)):
    """Nền tối với 20 hạt nguyên dài 40 px, thêm các vật (tâm, bán trục, góc, màu BGR)."""
    img = np.full((*size, 3), 25, np.uint8)
    grains = [((150 + 300 * (i % 5), 150 + 200 * (i // 5)), (20, 6), 37 * i, WHITE) for i in range(20)]
    for center, axes, angle, color in [*grains, *extra]:
        cv2.ellipse(img, center, axes, angle, 0, 360, color, -1, cv2.LINE_AA)
    return img


def run(img):
    resized, color, gray = process_image_dual_branch(img)
    mask, _ = threshold_and_morph(gray, DEFAULT_SEGMENT_CFG)
    markers = separate_touching_grains_watershed(mask, DEFAULT_SEGMENT_CFG)
    base = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
    _, grains = extract_grain_instances(gray, markers, DEFAULT_SEGMENT_CFG, base)
    return classify_grains(extract_features_for_grains(grains, color))[0]


def at(grains, x, y):
    return next((g for g in grains if abs(g["centroid_x"] - x) < 12 and abs(g["centroid_y"] - y) < 12), None)


class ResizeTest(unittest.TestCase):
    def test_keeps_aspect_ratio(self):
        self.assertEqual(resize_keep_aspect(np.zeros((4000, 3000, 3), np.uint8)).shape[:2], (1600, 1200))

    def test_length_does_not_depend_on_direction(self):
        lengths = [g["shape_length"] for g in run(scene())]
        self.assertEqual(len(lengths), 20)
        self.assertLess(max(lengths) / min(lengths), 1.12)


class ClassifyTest(unittest.TestCase):
    def test_whole_white_grains_are_good(self):
        self.assertEqual({g["quality_label"] for g in run(scene())}, {"Tốt"})

    def test_broken_is_decided_by_length_not_color(self):
        yellow = (90, 170, 200)
        grains = run(scene(((300, 250), (9, 6), 0, WHITE), ((600, 250), (20, 6), 0, yellow)))
        self.assertEqual(at(grains, 300, 250)["quality_label"], "Vỡ")
        self.assertIn(at(grains, 600, 250)["quality_label"], ("Kém", "Tệ"))
        self.assertEqual(at(grains, 600, 250)["color_label"], "Vàng")

    def test_round_impurity_reaches_classifier(self):
        grains = run(scene(((300, 250), (14, 14), 0, WHITE)))
        self.assertEqual(at(grains, 300, 250)["quality_label"], "Tạp chất")

    def test_reddish_object_is_impurity(self):
        grains = run(scene(((300, 250), (16, 8), 0, (60, 70, 190))))
        self.assertEqual(at(grains, 300, 250)["quality_label"], "Tạp chất")

    def test_coin_is_not_counted(self):
        grains = run(scene(((900, 1050), (80, 80), 0, (170, 175, 180))))
        self.assertEqual(len(grains), 20)

    def test_border_grain_is_unknown(self):
        grains = run(scene(((2, 600), (20, 6), 0, WHITE)))
        self.assertIn("Không xác định", [g["quality_label"] for g in grains])

    def test_empty_image(self):
        self.assertEqual(run(np.full((600, 800, 3), 20, np.uint8)), [])


if __name__ == "__main__":
    unittest.main()
