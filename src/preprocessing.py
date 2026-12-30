"""
Tiền xử lý ảnh mẻ gạo hai nhánh — đồng bộ theo 01_Data_And_Preprocessing.ipynb (TV1).
"""
import cv2
import numpy as np

from src.config import DEFAULT_PREPROCESS_CFG, TARGET_LONG_SIDE


def resize_keep_aspect(img: np.ndarray, long_side: int = TARGET_LONG_SIDE) -> np.ndarray:
    """Đưa cạnh dài về long_side, hai chiều cùng tỷ lệ để không làm méo hạt."""
    h, w = img.shape[:2]
    scale = float(long_side) / max(h, w)
    size = (max(1, round(w * scale)), max(1, round(h * scale)))
    return cv2.resize(img, size, interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)


def apply_clahe_safe(
    img: np.ndarray,
    clip_limit: float = 2.5,
    grid_size: tuple[int, int] = (8, 8),
) -> np.ndarray:
    grid = (int(grid_size[0]), int(grid_size[1]))
    clahe = cv2.createCLAHE(clipLimit=float(clip_limit), tileGridSize=grid)
    if img.ndim == 2:
        return clahe.apply(img)

    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l_chan, a_chan, b_chan = cv2.split(lab)
    l_eq = clahe.apply(l_chan)
    lab_eq = cv2.merge((l_eq, a_chan, b_chan))
    return cv2.cvtColor(lab_eq, cv2.COLOR_LAB2BGR)


def frequency_adjust_for_grains(
    img: np.ndarray,
    low_freq_kernel: int = 51,
    low_freq_scale: float = 0.68,
    high_freq_boost: float = 1.35,
) -> np.ndarray:
    k = max(21, int(low_freq_kernel))
    if k % 2 == 0:
        k += 1

    img_f = img.astype(np.float32)
    low_freq = cv2.GaussianBlur(img_f, (k, k), 0)
    high_freq = img_f - low_freq
    out_f = low_freq * float(low_freq_scale) + high_freq * float(high_freq_boost)
    return np.clip(out_f, 0, 255).astype(np.uint8)


def process_image_dual_branch(
    img_raw_bgr: np.ndarray,
    cfg: dict | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if img_raw_bgr is None or img_raw_bgr.size == 0:
        raise ValueError("Ảnh đầu vào rỗng hoặc không hợp lệ.")

    p = dict(DEFAULT_PREPROCESS_CFG)
    if cfg:
        p.update(cfg)

    grid = tuple(p.get("clahe_grid_size", (8, 8)))

    # 1. Chuẩn hóa kích thước, giữ nguyên tỷ lệ ảnh
    img_resized = resize_keep_aspect(img_raw_bgr)

    # 2. Nhánh màu sạch (color_clean)
    d_c = int(p.get("color_bilateral_d", 5))
    sig_c = float(p.get("color_bilateral_sigma", 35))
    img_color_denoise = cv2.bilateralFilter(img_resized, d=d_c, sigmaColor=sig_c, sigmaSpace=sig_c)
    img_color_clean = apply_clahe_safe(
        img_color_denoise,
        clip_limit=float(p.get("color_clahe_clip", 1.8)),
        grid_size=grid,
    )

    # 3. Nhánh xám tăng cường (gray_enhanced)
    img_gray = cv2.cvtColor(img_resized, cv2.COLOR_BGR2GRAY)
    d_g = int(p.get("gray_bilateral_d", 5))
    sig_g = float(p.get("gray_bilateral_sigma", 40))
    img_gray_denoise = cv2.bilateralFilter(img_gray, d=d_g, sigmaColor=sig_g, sigmaSpace=sig_g)
    img_gray_freq = frequency_adjust_for_grains(
        img_gray_denoise,
        low_freq_kernel=int(p.get("gray_low_freq_kernel", 51)),
        low_freq_scale=float(p.get("gray_low_scale", 0.68)),
        high_freq_boost=float(p.get("gray_high_boost", 1.35)),
    )
    img_gray_enhanced = apply_clahe_safe(
        img_gray_freq,
        clip_limit=float(p.get("gray_clahe_clip", 3.0)),
        grid_size=grid,
    )

    return img_resized, img_color_clean, img_gray_enhanced