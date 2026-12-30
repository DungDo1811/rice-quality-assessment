"""
Phân đoạn và tách từng hạt gạo — đồng bộ theo 02_Segmentation.ipynb (TV2).
"""
import cv2
import numpy as np


def threshold_and_morph(gray_img: np.ndarray, cfg: dict) -> tuple[np.ndarray, np.ndarray]:
    gray = gray_img if gray_img.ndim == 2 else cv2.cvtColor(gray_img, cv2.COLOR_BGR2GRAY)

    # Khử nhiễu nhẹ giữ biên trước khi phân ngưỡng
    denoised = cv2.medianBlur(gray, 3)

    work = denoised.copy()
    if cfg.get("use_clahe", True):
        grid = tuple(cfg.get("clahe_grid_size", (8, 8)))
        clahe = cv2.createCLAHE(
            clipLimit=float(cfg.get("clahe_clip_limit", 3.0)),
            tileGridSize=(int(grid[0]), int(grid[1])),
        )
        work = clahe.apply(work)

    if cfg.get("use_tophat", True):
        k_th = max(21, int(cfg.get("tophat_kernel_size", 31)))
        if k_th % 2 == 0:
            k_th += 1
        th_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_th, k_th))
        work = cv2.morphologyEx(work, cv2.MORPH_TOPHAT, th_kernel)

    # Phân ngưỡng Otsu
    _, binary_otsu = cv2.threshold(work, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    combined_mask = binary_otsu.copy()

    # Hỗ trợ vùng sáng mạnh / lóa
    if cfg.get("use_adaptive_glare_assist", True):
        block_size = max(21, int(cfg.get("adaptive_block_size", 31)))
        if block_size % 2 == 0:
            block_size += 1

        glare_thresh = int(cfg.get("glare_high_threshold", 150))
        glare_region = (gray >= glare_thresh).astype(np.uint8) * 255
        glare_region = cv2.dilate(
            glare_region,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)),
            iterations=1,
        )

        smooth_for_adapt = cv2.GaussianBlur(work, (5, 5), 0)
        adapt_mask = cv2.adaptiveThreshold(
            smooth_for_adapt,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY,
            block_size,
            float(cfg.get("glare_assist_c", -2.0)),
        )

        glare_grains = cv2.bitwise_and(adapt_mask, glare_region)
        combined_mask = cv2.bitwise_or(combined_mask, glare_grains)

    k = max(3, int(cfg.get("morph_kernel_size", 3)))
    if k % 2 == 0:
        k += 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))

    open_iter = int(cfg.get("open_iter", 0))
    close_iter = int(cfg.get("close_iter", 1))

    clean_mask = combined_mask
    if open_iter > 0:
        clean_mask = cv2.morphologyEx(clean_mask, cv2.MORPH_OPEN, kernel, iterations=open_iter)
    if close_iter > 0:
        clean_mask = cv2.morphologyEx(clean_mask, cv2.MORPH_CLOSE, kernel, iterations=close_iter)

    return clean_mask, work


def separate_touching_grains_watershed(binary_mask: np.ndarray, cfg: dict) -> np.ndarray:
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    sure_bg = cv2.dilate(binary_mask, kernel, iterations=int(cfg.get("sure_bg_dilate_iter", 2)))

    dist_transform = cv2.distanceTransform(binary_mask, cv2.DIST_L2, 5)
    smooth_k = int(cfg.get("dist_smooth_ksize", 7))
    if smooth_k >= 3:
        if smooth_k % 2 == 0:
            smooth_k += 1
        dist_transform = cv2.GaussianBlur(dist_transform, (smooth_k, smooth_k), 0)

    max_dist = float(dist_transform.max())
    if max_dist <= 0:
        return np.zeros_like(binary_mask, dtype=np.int32)

    fg_ratio = float(cfg.get("dist_foreground_ratio", 0.28))
    _, sure_fg = cv2.threshold(dist_transform, fg_ratio * max_dist, 255, cv2.THRESH_BINARY)
    sure_fg = sure_fg.astype(np.uint8)

    unknown = cv2.subtract(sure_bg, sure_fg)

    _, markers = cv2.connectedComponents(sure_fg)
    markers = markers.astype(np.int32) + 1
    markers[unknown == 255] = 0

    ws_input = cv2.cvtColor(binary_mask, cv2.COLOR_GRAY2BGR)
    markers = cv2.watershed(ws_input, markers)
    markers[binary_mask == 0] = 1
    return markers


def is_valid_grain_shape(single_mask: np.ndarray, area: int, w: int, h: int, cfg: dict) -> bool:
    _ = (w, h)
    min_area = int(cfg.get("min_grain_area", 25))
    max_area = int(cfg.get("max_grain_area", 900))
    if area < min_area or area > max_area:
        return False

    contours, _ = cv2.findContours(single_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return False

    cnt = max(contours, key=cv2.contourArea)
    cnt_area = cv2.contourArea(cnt)
    if cnt_area <= 0:
        return False

    (_, _), (rect_w, rect_h), _ = cv2.minAreaRect(cnt)
    short_side = max(1e-5, min(rect_w, rect_h))
    long_side = max(rect_w, rect_h)
    aspect_ratio = long_side / short_side
    if aspect_ratio < float(cfg.get("min_aspect_ratio", 1.35)) or aspect_ratio > float(
        cfg.get("max_aspect_ratio", 7.5)
    ):
        return False

    perimeter = cv2.arcLength(cnt, True)
    if perimeter > 0:
        circularity = 4.0 * np.pi * cnt_area / (perimeter * perimeter)
        if circularity > float(cfg.get("max_circularity", 0.78)):
            return False

    hull_area = cv2.contourArea(cv2.convexHull(cnt))
    if hull_area <= 0:
        return False

    solidity = float(cnt_area) / float(hull_area)
    if solidity < float(cfg.get("min_solidity", 0.80)):
        return False

    return True


def extract_grain_instances(
    gray_img: np.ndarray,
    markers: np.ndarray,
    cfg: dict,
) -> tuple[np.ndarray, list[dict]]:
    h_img, w_img = gray_img.shape[:2]
    final_label_map = np.zeros((h_img, w_img), dtype=np.int32)
    grains: list[dict] = []

    unique_labels = [lbl for lbl in np.unique(markers) if lbl > 1]
    pad = int(cfg.get("roi_padding", 5))
    grain_counter = 0

    for lbl in unique_labels:
        region_mask = (markers == lbl).astype(np.uint8)
        num_cc, cc_labels, stats, centroids = cv2.connectedComponentsWithStats(region_mask, connectivity=8)

        for cc_id in range(1, num_cc):
            area = int(stats[cc_id, cv2.CC_STAT_AREA])
            x = int(stats[cc_id, cv2.CC_STAT_LEFT])
            y = int(stats[cc_id, cv2.CC_STAT_TOP])
            w = int(stats[cc_id, cv2.CC_STAT_WIDTH])
            h = int(stats[cc_id, cv2.CC_STAT_HEIGHT])

            single_mask = (cc_labels == cc_id).astype(np.uint8) * 255
            if not is_valid_grain_shape(single_mask, area, w, h, cfg):
                continue

            grain_counter += 1
            cx = float(centroids[cc_id][0])
            cy = float(centroids[cc_id][1])
            final_label_map[single_mask == 255] = grain_counter

            contours, _ = cv2.findContours(single_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            main_contour = max(contours, key=cv2.contourArea) if contours else None

            x1 = max(0, x - pad)
            y1 = max(0, y - pad)
            x2 = min(w_img, x + w + pad)
            y2 = min(h_img, y + h + pad)

            grains.append({
                "grain_id": grain_counter,
                "bbox_x": x,
                "bbox_y": y,
                "bbox_w": w,
                "bbox_h": h,
                "centroid_x": round(cx, 2),
                "centroid_y": round(cy, 2),
                "area_px": area,
                "contour": main_contour,
                "roi_gray": gray_img[y1:y2, x1:x2].copy(),
                "roi_mask": single_mask[y1:y2, x1:x2].copy(),
            })

    return final_label_map, grains