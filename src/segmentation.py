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
    # (hạ nhẹ ngưỡng để không mất hạt trong mờ và tạp chất sẫm)
    level, _ = cv2.threshold(work, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    combined_mask = (work > level * float(cfg.get("otsu_scale", 0.85))).astype(np.uint8) * 255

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

    return fill_holes(clean_mask), work


def fill_holes(mask: np.ndarray) -> np.ndarray:
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    filled = np.zeros_like(mask)
    cv2.drawContours(filled, contours, -1, 255, -1)
    return filled


def find_coin(gray_img: np.ndarray) -> tuple[float, float, float] | None:
    """
    Tìm đồng xu: vật tròn, đặc, lớn hơn hạt nhiều lần. Trả về (x, y, đường kính) hoặc None.
    """
    long_side = max(gray_img.shape[:2])
    k = max(3, round(long_side * 0.026)) | 1  # lớn hơn bề rộng hạt nên hạt bị xóa hết
    opened = cv2.morphologyEx(
        cv2.GaussianBlur(gray_img, (5, 5), 0),
        cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)),
    )
    min_d, max_d = 0.04 * long_side, 0.18 * long_side
    best, best_score = None, 0.85
    for level in range(40, 230, 10):
        contours, _ = cv2.findContours((opened > level).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        for cnt in contours:
            hull = cv2.convexHull(cnt)
            if len(hull) < 5:
                continue
            (x, y), (d1, d2), _ = cv2.fitEllipse(hull)
            small, big = min(d1, d2), max(d1, d2)
            if small < min_d or big > max_d:
                continue
            hull_area = cv2.contourArea(hull)
            perimeter = cv2.arcLength(hull, True)
            circularity = 4.0 * np.pi * hull_area / (perimeter * perimeter)
            score = circularity * (cv2.contourArea(cnt) / hull_area) * (small / big)
            if score > best_score:
                best, best_score = (float(x), float(y), float(small + big) / 2.0), score
    return best


def separate_touching_grains_watershed(binary_mask: np.ndarray, cfg: dict) -> np.ndarray:
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    sure_bg = cv2.dilate(binary_mask, kernel, iterations=int(cfg.get("sure_bg_dilate_iter", 2)))

    dist_transform = cv2.distanceTransform(binary_mask, cv2.DIST_L2, 5)
    smooth_k = int(cfg.get("dist_smooth_ksize", 7))
    if smooth_k >= 3:
        if smooth_k % 2 == 0:
            smooth_k += 1
        dist_transform = cv2.GaussianBlur(dist_transform, (smooth_k, smooth_k), 0)

    if float(dist_transform.max()) <= 0:
        return np.zeros_like(binary_mask, dtype=np.int32)

    # Lõi tính theo đỉnh của từng vùng, không theo đỉnh cả ảnh: nếu không, mảnh vỡ nhỏ
    # nằm cùng ảnh với hạt lớn sẽ mất lõi và biến mất.
    num_cc, components = cv2.connectedComponents(binary_mask)
    peaks = np.zeros(num_cc, dtype=np.float32)
    np.maximum.at(peaks, components.ravel(), dist_transform.ravel())
    fg_ratio = float(cfg.get("dist_foreground_ratio", 0.50))
    sure_fg = ((dist_transform > fg_ratio * peaks[components]) & (binary_mask > 0)).astype(np.uint8) * 255

    unknown = cv2.subtract(sure_bg, sure_fg)

    _, markers = cv2.connectedComponents(sure_fg)
    markers = markers.astype(np.int32) + 1
    markers[unknown == 255] = 0

    ws_input = cv2.cvtColor(binary_mask, cv2.COLOR_GRAY2BGR)
    markers = cv2.watershed(ws_input, markers)
    markers[binary_mask == 0] = 1
    return markers


def extract_grain_instances(
    gray_img: np.ndarray,
    markers: np.ndarray,
    cfg: dict,
    base_gray: np.ndarray | None = None,
) -> tuple[np.ndarray, list[dict]]:
    """
    Cắt từng vật sau Watershed. Chỉ bỏ bụi, vệt nền mờ và đồng xu; KHÔNG lọc theo hình dạng,
    để tạp chất tròn hoặc méo còn tới được bước phân loại.
    base_gray: ảnh xám chưa tăng cường, dùng đo độ tương phản với nền và tìm đồng xu.
    """
    base = gray_img if base_gray is None else base_gray
    h_img, w_img = gray_img.shape[:2]
    final_label_map = np.zeros((h_img, w_img), dtype=np.int32)
    grains: list[dict] = []

    objects = (markers > 1).astype(np.uint8)
    num_cc, cc_labels, stats, centroids = cv2.connectedComponentsWithStats(objects, connectivity=4)
    pad = int(cfg.get("roi_padding", 5))
    min_area = int(cfg.get("min_grain_area", 40))
    min_contrast = float(cfg.get("min_contrast", 12))
    coin = find_coin(base) if cfg.get("exclude_coin", True) else None

    for cc_id in range(1, num_cc):
        x, y, w, h, area = (int(v) for v in stats[cc_id])
        cx, cy = float(centroids[cc_id][0]), float(centroids[cc_id][1])
        if area < min_area:
            continue
        if coin and np.hypot(cx - coin[0], cy - coin[1]) < 0.6 * coin[2]:
            continue

        x1, y1 = max(0, x - pad), max(0, y - pad)
        x2, y2 = min(w_img, x + w + pad), min(h_img, y + h + pad)
        roi_labels = cc_labels[y1:y2, x1:x2]
        roi_mask = (roi_labels == cc_id).astype(np.uint8) * 255

        roi_base = base[y1:y2, x1:x2]
        background = roi_base[markers[y1:y2, x1:x2] == 1]
        if background.size and float(np.median(roi_base[roi_mask > 0])) - float(np.median(background)) < min_contrast:
            continue

        contours, _ = cv2.findContours(roi_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE, offset=(x1, y1))
        grain_id = len(grains) + 1
        final_label_map[y1:y2, x1:x2][roi_mask > 0] = grain_id
        grains.append({
            "grain_id": grain_id,
            "bbox_x": x,
            "bbox_y": y,
            "bbox_w": w,
            "bbox_h": h,
            "centroid_x": round(cx, 2),
            "centroid_y": round(cy, 2),
            "area_px": area,
            "touches_border": x <= 1 or y <= 1 or x + w >= w_img - 1 or y + h >= h_img - 1,
            "contour": max(contours, key=cv2.contourArea),
            "roi_gray": gray_img[y1:y2, x1:x2].copy(),
            "roi_mask": roi_mask,
        })

    return final_label_map, grains
