"""
Nhánh mở rộng ngoài 4 notebook để dò thêm tạp chất tối màu (trấu, sạn, hạt đen).
Mặc định tắt trong config để giữ nguyên kết quả theo TV1–TV4.
"""
import cv2
import numpy as np


def extract_dark_impurities(
    color_bgr: np.ndarray,
    gray_img: np.ndarray,
    bright_label_map: np.ndarray,
    cfg: dict | None = None,
) -> list[dict]:
    cfg = cfg or {}
    if not cfg.get("enabled", False):
        return []

    gray = gray_img if gray_img.ndim == 2 else cv2.cvtColor(gray_img, cv2.COLOR_BGR2GRAY)
    h_img, w_img = gray.shape[:2]

    thresh = int(cfg.get("gray_threshold", 55))
    dark_mask = ((gray > 5) & (gray <= thresh)).astype(np.uint8) * 255
    dark_mask[bright_label_map > 0] = 0

    open_iter = int(cfg.get("open_iter", 1))
    if open_iter > 0:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        dark_mask = cv2.morphologyEx(dark_mask, cv2.MORPH_OPEN, kernel, iterations=open_iter)

    num_cc, cc_labels, stats, centroids = cv2.connectedComponentsWithStats(dark_mask, connectivity=8)
    min_area = int(cfg.get("min_area", 18))
    max_area = int(cfg.get("max_area", 2500))

    items: list[dict] = []
    for cc_id in range(1, num_cc):
        area = int(stats[cc_id, cv2.CC_STAT_AREA])
        if area < min_area or area > max_area:
            continue

        x = int(stats[cc_id, cv2.CC_STAT_LEFT])
        y = int(stats[cc_id, cv2.CC_STAT_TOP])
        w = int(stats[cc_id, cv2.CC_STAT_WIDTH])
        h = int(stats[cc_id, cv2.CC_STAT_HEIGHT])
        if x <= 1 or y <= 1 or (x + w) >= (w_img - 1) or (y + h) >= (h_img - 1):
            continue

        cc_mask = cc_labels[y : y + h, x : x + w] == cc_id
        roi_rgb = cv2.cvtColor(color_bgr[y : y + h, x : x + w], cv2.COLOR_BGR2RGB)
        roi_hsv = cv2.cvtColor(color_bgr[y : y + h, x : x + w], cv2.COLOR_BGR2HSV)

        long_side = float(max(w, h))
        short_side = float(min(w, h))

        items.append({
            "bbox_x": x,
            "bbox_y": y,
            "bbox_w": w,
            "bbox_h": h,
            "centroid_x": round(float(centroids[cc_id][0]), 2),
            "centroid_y": round(float(centroids[cc_id][1]), 2),
            "area_px": area,
            "contour": None,
            "shape_area": float(area),
            "shape_perimeter": np.nan,
            "shape_length": long_side,
            "shape_width": short_side,
            "shape_aspect_ratio": round(long_side / max(1e-5, short_side), 4),
            "shape_circularity": np.nan,
            "shape_solidity": 1.0,
            "rel_area": np.nan,
            "rel_length": np.nan,
            "color_r_mean": round(float(np.mean(roi_rgb[:, :, 0][cc_mask])), 4),
            "color_g_mean": round(float(np.mean(roi_rgb[:, :, 1][cc_mask])), 4),
            "color_b_mean": round(float(np.mean(roi_rgb[:, :, 2][cc_mask])), 4),
            "color_h_mean": round(float(np.mean(roi_hsv[:, :, 0][cc_mask])), 4),
            "color_s_mean": round(float(np.mean(roi_hsv[:, :, 1][cc_mask])), 4),
            "color_v_mean": round(float(np.mean(roi_hsv[:, :, 2][cc_mask])), 4),
            "color_s_std": round(float(np.std(roi_hsv[:, :, 1][cc_mask])), 4),
            "color_v_std": round(float(np.std(roi_hsv[:, :, 2][cc_mask])), 4),
            "color_yellow_ratio": np.nan,
            "color_dark_ratio": np.nan,
            "glcm_contrast": np.nan,
            "glcm_homogeneity": np.nan,
            "glcm_energy": np.nan,
            "glcm_correlation": np.nan,
            "feature_status": "dark_branch",
            "color_label": "Sẫm",
            "quality_label": "Tạp chất",
            "quality": "Tạp chất",
            "source": "dark",
        })

    return items