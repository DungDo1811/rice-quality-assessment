"""
Trích xuất đặc trưng Shape, Color (RGB/HSV) và Texture (GLCM) —
đồng bộ theo 03_Feature_Extraction.ipynb (TV3).
"""
import cv2
import numpy as np

from src.config import DEFAULT_FEATURE_CFG

try:
    from skimage.feature import graycomatrix, graycoprops
    HAS_SKIMAGE = True
except ImportError:
    HAS_SKIMAGE = False


def compute_shape_metrics(mask: np.ndarray, override_area: float | None = None) -> dict:
    empty = {
        "shape_area": np.nan,
        "shape_perimeter": np.nan,
        "shape_length": np.nan,
        "shape_width": np.nan,
        "shape_aspect_ratio": np.nan,
        "shape_circularity": np.nan,
        "shape_solidity": np.nan,
    }
    if mask is None or mask.size == 0:
        return empty

    binary = (mask > 0).astype(np.uint8)
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return empty

    cnt = max(contours, key=cv2.contourArea)
    cnt_area = float(cv2.contourArea(cnt))
    if override_area is not None and not np.isnan(float(override_area)) and float(override_area) > 0:
        area = float(override_area)
    else:
        area = cnt_area

    perimeter = float(cv2.arcLength(cnt, True))
    (_, _), (rw, rh), _ = cv2.minAreaRect(cnt)
    length = float(max(rw, rh))
    width = float(min(rw, rh))
    aspect_ratio = float(length / width) if width > 1e-6 else np.nan
    circularity = float((4.0 * np.pi * cnt_area) / (perimeter * perimeter)) if perimeter > 1e-6 else np.nan

    hull_area = float(cv2.contourArea(cv2.convexHull(cnt)))
    solidity = float(cnt_area / hull_area) if hull_area > 1e-6 else np.nan

    return {
        "shape_area": round(area, 4),
        "shape_perimeter": round(perimeter, 4),
        "shape_length": round(length, 4),
        "shape_width": round(width, 4),
        "shape_aspect_ratio": round(aspect_ratio, 4) if not np.isnan(aspect_ratio) else np.nan,
        "shape_circularity": round(circularity, 4) if not np.isnan(circularity) else np.nan,
        "shape_solidity": round(solidity, 4) if not np.isnan(solidity) else np.nan,
    }


def compute_color_metrics(
    bgr_patch: np.ndarray | None,
    mask: np.ndarray | None,
    cfg: dict | None = None,
) -> tuple[dict, np.ndarray]:
    c = dict(DEFAULT_FEATURE_CFG)
    if cfg:
        c.update(cfg)

    if bgr_patch is None or mask is None or bgr_patch.size == 0 or mask.size == 0:
        empty = {
            "color_r_mean": np.nan,
            "color_g_mean": np.nan,
            "color_b_mean": np.nan,
            "color_h_mean": np.nan,
            "color_s_mean": np.nan,
            "color_v_mean": np.nan,
            "color_s_std": np.nan,
            "color_v_std": np.nan,
            "color_yellow_ratio": np.nan,
            "color_dark_ratio": np.nan,
            "color_l_med": np.nan,
            "color_a_med": np.nan,
            "color_b_med": np.nan,
        }
        return empty, np.full(8, np.nan, dtype=np.float64)

    if bgr_patch.shape[:2] != mask.shape[:2]:
        mask = cv2.resize(mask, (bgr_patch.shape[1], bgr_patch.shape[0]), interpolation=cv2.INTER_NEAREST)

    mask_bool = mask > 0
    num_px = int(np.count_nonzero(mask_bool))
    if num_px == 0:
        mask_bool = np.ones(bgr_patch.shape[:2], dtype=bool)
        num_px = int(np.count_nonzero(mask_bool))

    rgb = cv2.cvtColor(bgr_patch, cv2.COLOR_BGR2RGB)
    hsv = cv2.cvtColor(bgr_patch, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(bgr_patch.astype(np.float32) / 255.0, cv2.COLOR_BGR2LAB)
    l_med, a_med, b_med = (float(v) for v in np.median(lab[mask_bool], axis=0))

    r_vals = rgb[:, :, 0][mask_bool].astype(np.float64)
    g_vals = rgb[:, :, 1][mask_bool].astype(np.float64)
    b_vals = rgb[:, :, 2][mask_bool].astype(np.float64)
    h_vals = hsv[:, :, 0][mask_bool].astype(np.float64)
    s_vals = hsv[:, :, 1][mask_bool].astype(np.float64)
    v_vals = hsv[:, :, 2][mask_bool].astype(np.float64)

    r_mean, g_mean, b_mean = float(np.mean(r_vals)), float(np.mean(g_vals)), float(np.mean(b_vals))
    h_mean, s_mean, v_mean = float(np.mean(h_vals)), float(np.mean(s_vals)), float(np.mean(v_vals))
    s_std, v_std = float(np.std(s_vals)), float(np.std(v_vals))

    yellow_px = (
        (h_vals >= float(c["yellow_h_min"]))
        & (h_vals <= float(c["yellow_h_max"]))
        & (s_vals >= float(c["yellow_s_min"]))
        & (v_vals >= float(c["yellow_v_min"]))
    )
    dark_px = (v_vals <= float(c["dark_v_max"])) | ((v_vals <= 110.0) & (s_vals >= float(c["dark_s_min"])))

    yellow_ratio = float(np.count_nonzero(yellow_px)) / float(num_px)
    dark_ratio = float(np.count_nonzero(dark_px)) / float(num_px)

    feats = {
        "color_r_mean": round(r_mean, 4),
        "color_g_mean": round(g_mean, 4),
        "color_b_mean": round(b_mean, 4),
        "color_h_mean": round(h_mean, 4),
        "color_s_mean": round(s_mean, 4),
        "color_v_mean": round(v_mean, 4),
        "color_s_std": round(s_std, 4),
        "color_v_std": round(v_std, 4),
        "color_yellow_ratio": round(yellow_ratio, 6),
        "color_dark_ratio": round(dark_ratio, 6),
        "color_l_med": round(l_med, 4),
        "color_a_med": round(a_med, 4),
        "color_b_med": round(b_med, 4),
    }
    vec = np.array([
        r_mean / 255.0,
        g_mean / 255.0,
        b_mean / 255.0,
        h_mean / 179.0,
        s_mean / 255.0,
        v_mean / 255.0,
        yellow_ratio,
        dark_ratio,
    ], dtype=np.float64)
    return feats, vec


def compute_glcm_metrics(
    gray_patch: np.ndarray | None,
    mask: np.ndarray | None,
    cfg: dict | None = None,
) -> dict:
    empty = {
        "glcm_contrast": np.nan,
        "glcm_homogeneity": np.nan,
        "glcm_energy": np.nan,
        "glcm_correlation": np.nan,
    }
    if not HAS_SKIMAGE or gray_patch is None or mask is None or gray_patch.size == 0 or mask.size == 0:
        return empty

    c = dict(DEFAULT_FEATURE_CFG)
    if cfg:
        c.update(cfg)

    if gray_patch.shape[:2] != mask.shape[:2]:
        mask = cv2.resize(mask, (gray_patch.shape[1], gray_patch.shape[0]), interpolation=cv2.INTER_NEAREST)

    mask_bool = mask > 0
    if np.count_nonzero(mask_bool) < 4:
        return empty

    gray_2d = gray_patch if gray_patch.ndim == 2 else cv2.cvtColor(gray_patch, cv2.COLOR_BGR2GRAY)
    mean_val = float(np.mean(gray_2d[mask_bool]))
    clean_gray = np.clip(np.where(mask_bool, gray_2d.astype(np.float64), mean_val), 0, 255).astype(np.uint8)

    levels = int(c.get("glcm_levels", 64))
    quantized = np.clip(np.floor(clean_gray.astype(np.float32) * (levels / 256.0)).astype(np.uint8), 0, levels - 1)
    angles_rad = [np.deg2rad(d) for d in c.get("glcm_angles_deg", [0, 45, 90, 135])]
    distances = [int(d) for d in c.get("glcm_distances", [1, 2])]

    glcm = graycomatrix(quantized, distances=distances, angles=angles_rad, levels=levels, symmetric=True, normed=True)
    return {
        "glcm_contrast": round(float(np.mean(graycoprops(glcm, "contrast"))), 6),
        "glcm_homogeneity": round(float(np.mean(graycoprops(glcm, "homogeneity"))), 6),
        "glcm_energy": round(float(np.mean(graycoprops(glcm, "energy"))), 6),
        "glcm_correlation": round(float(np.mean(graycoprops(glcm, "correlation"))), 6),
    }


def assemble_feature_record(
    base_meta: dict,
    shape_f: dict,
    color_f: dict,
    color_vec: np.ndarray,
    glcm_f: dict,
) -> dict:
    combined = np.concatenate([
        np.array([
            shape_f["shape_area"],
            shape_f["shape_perimeter"],
            shape_f["shape_length"],
            shape_f["shape_width"],
            shape_f["shape_aspect_ratio"],
            shape_f["shape_circularity"],
            shape_f["shape_solidity"],
        ], dtype=np.float64),
        color_vec,
        np.array([
            glcm_f["glcm_contrast"],
            glcm_f["glcm_homogeneity"],
            glcm_f["glcm_energy"],
            glcm_f["glcm_correlation"],
        ], dtype=np.float64),
    ])
    abnormal = bool(np.isnan(combined).any() or np.isinf(combined).any())

    rec = dict(base_meta)
    rec.update(shape_f)
    rec.update(color_f)
    rec.update(glcm_f)
    rec["color_vector"] = [None if np.isnan(v) else round(float(v), 6) for v in color_vec]
    rec["feature_dim"] = int(len(combined))
    rec["feature_status"] = "abnormal_or_missing" if abnormal else "ok"
    return rec


def extract_features_for_grains(
    grains: list[dict],
    img_color_clean: np.ndarray,
    cfg: dict | None = None,
) -> list[dict]:
    if not grains:
        return []

    h_img, w_img = img_color_clean.shape[:2]
    enriched: list[dict] = []

    for g in grains:
        roi_mask = g.get("roi_mask")
        roi_gray = g.get("roi_gray")

        if roi_mask is not None:
            th, tw = roi_mask.shape[:2]
        else:
            th = max(1, int(g.get("bbox_h", 16)))
            tw = max(1, int(g.get("bbox_w", 16)))
            roi_mask = np.ones((th, tw), dtype=np.uint8) * 255

        x, y = int(g["bbox_x"]), int(g["bbox_y"])
        w, h = int(g["bbox_w"]), int(g["bbox_h"])
        x1 = max(0, x - max(0, (tw - w) // 2))
        y1 = max(0, y - max(0, (th - h) // 2))
        x2 = min(w_img, x1 + tw)
        y2 = min(h_img, y1 + th)

        color_patch = None
        patch = img_color_clean[y1:y2, x1:x2]
        if patch.size > 0:
            color_patch = (
                cv2.resize(patch, (tw, th), interpolation=cv2.INTER_NEAREST)
                if patch.shape[:2] != (th, tw)
                else patch
            )

        if roi_gray is None and color_patch is not None:
            roi_gray = cv2.cvtColor(color_patch, cv2.COLOR_BGR2GRAY)

        shape_f = compute_shape_metrics(roi_mask, override_area=g.get("area_px", np.nan))
        color_f, color_vec = compute_color_metrics(color_patch, roi_mask, cfg=cfg)
        glcm_f = compute_glcm_metrics(roi_gray, roi_mask, cfg=cfg)

        # Bỏ roi_gray/roi_mask sau khi trích xong để tiết kiệm RAM/cache
        base_meta = {k: v for k, v in g.items() if k not in ("roi_gray", "roi_mask")}
        enriched.append(assemble_feature_record(base_meta, shape_f, color_f, color_vec, glcm_f))

    return enriched