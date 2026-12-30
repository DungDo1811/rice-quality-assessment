"""Chạy trọn TV1–TV4 cho một ảnh với cấu hình mặc định. Dùng cho gán nhãn, chấm điểm, kiểm thử."""
import cv2
import numpy as np

from src.classification import classify_grains
from src.config import BATCH_RICE_DIR, DEFAULT_SEGMENT_CFG
from src.features import extract_features_for_grains
from src.preprocessing import process_image_dual_branch
from src.segmentation import extract_grain_instances, separate_touching_grains_watershed, threshold_and_morph


def read_batch_image(name: str) -> np.ndarray:
    # imdecode thay cho imread vì OpenCV trên Windows không đọc được đường dẫn có dấu.
    return cv2.imdecode(np.fromfile(BATCH_RICE_DIR / name, np.uint8), cv2.IMREAD_COLOR)


def analyze_image(img_bgr: np.ndarray) -> list[dict]:
    resized, color, gray = process_image_dual_branch(img_bgr)
    mask, _ = threshold_and_morph(gray, DEFAULT_SEGMENT_CFG)
    markers = separate_touching_grains_watershed(mask, DEFAULT_SEGMENT_CFG)
    base = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
    _, grains = extract_grain_instances(gray, markers, DEFAULT_SEGMENT_CFG, base)
    return classify_grains(extract_features_for_grains(grains, color))[0]
