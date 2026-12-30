"""
Cấu hình trung tâm đồng bộ theo 4 notebook của nhóm (TV1–TV4).
Chứa đường dẫn Path, hằng số kích thước/nhãn và bộ tham số mặc định.
"""
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
BATCH_RICE_DIR = PROJECT_ROOT / "batch_dataset"
FEATURES_DIR = PROJECT_ROOT / "features_dataset"
REF_FEAT_CSV_PATH = FEATURES_DIR / "reference_grain_features.csv"
PRESETS_DIR = PROJECT_ROOT / "presets"

STANDARD_SIZE = (800, 800)
SUPPORTED_EXTS = (".jpg", ".jpeg", ".png", ".bmp")

LABEL_MAPPING = {
    "Tot": "Tốt",
    "Vo": "Vỡ",
    "Te": "Tệ",
    "Kem": "Kém",
    "Tap_chat": "Tạp chất",
}

QUALITY_LABELS = ("Tốt", "Vỡ", "Kém", "Tệ", "Tạp chất", "Không xác định")
COLOR_LABELS = ("Bình thường", "Vàng", "Sẫm", "Không xác định")

# TV1: 01_Data_And_Preprocessing.ipynb
DEFAULT_PREPROCESS_CFG = {
    "color_bilateral_d": 5,
    "color_bilateral_sigma": 35,
    "color_clahe_clip": 1.8,
    "gray_bilateral_d": 5,
    "gray_bilateral_sigma": 40,
    "gray_low_freq_kernel": 51,
    "gray_low_scale": 0.68,
    "gray_high_boost": 1.35,
    "gray_clahe_clip": 3.0,
    "clahe_grid_size": (8, 8),
}

# TV2: 02_Segmentation.ipynb
DEFAULT_SEGMENT_CFG = {
    "use_clahe": True,
    "clahe_clip_limit": 3.0,
    "clahe_grid_size": (8, 8),
    "use_tophat": True,
    "tophat_kernel_size": 31,
    "use_adaptive_glare_assist": True,
    "adaptive_block_size": 31,
    "glare_high_threshold": 150,
    "glare_assist_c": -2.0,
    "morph_kernel_size": 3,
    "open_iter": 0,
    "close_iter": 1,
    "dist_smooth_ksize": 7,
    "dist_foreground_ratio": 0.28,
    "sure_bg_dilate_iter": 2,
    "min_grain_area": 25,
    "max_grain_area": 900,
    "min_aspect_ratio": 1.35,
    "max_aspect_ratio": 7.5,
    "max_circularity": 0.78,
    "min_solidity": 0.80,
    "roi_padding": 5,
}

# TV3: 03_Feature_Extraction.ipynb
DEFAULT_FEATURE_CFG = {
    "yellow_h_min": 15,
    "yellow_h_max": 38,
    "yellow_s_min": 40,
    "yellow_v_min": 60,
    "dark_v_max": 85,
    "dark_s_min": 30,
    "glcm_levels": 64,
    "glcm_distances": [1, 2],
    "glcm_angles_deg": [0, 45, 90, 135],
}

# TV4: Ngưỡng fallback khớp đúng nhánh dự phòng khi thiếu reference_grain_features.csv
DEFAULT_CLS_FALLBACK_CFG = {
    "yellow_ratio_thresh": 0.22,
    "dark_ratio_thresh": 0.22,
    "dark_v_mean_thresh": 86.1,
    "good_solidity_min": 0.82,
    "broken_rel_area_thresh": 0.68,
    "broken_rel_len_thresh": 0.74,
}

# Mở rộng ngoài 4 notebook: mặc định TẮT để khớp đúng kết quả nhóm
DEFAULT_DARK_IMPURITY_CFG = {
    "enabled": False,
    "gray_threshold": 55,
    "min_area": 18,
    "max_area": 2500,
    "open_iter": 1,
}