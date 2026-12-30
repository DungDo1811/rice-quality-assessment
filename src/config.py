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

# Cạnh dài của ảnh sau khi chuẩn hóa. Hai chiều co cùng tỷ lệ nên hạt không bị méo.
# Mọi kernel và ngưỡng diện tích bên dưới được chọn cho kích thước này.
TARGET_LONG_SIDE = 1600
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
    "gray_low_freq_kernel": 101,
    "gray_low_scale": 0.68,
    "gray_high_boost": 1.35,
    "gray_clahe_clip": 1.5,
    "clahe_grid_size": (8, 8),
}

# TV2: 02_Segmentation.ipynb
# TV1 đã cân bằng CLAHE nên mặc định không lặp lại CLAHE/Adaptive ở đây: hai bước đó
# khuếch đại nhiễu nền thành các mảng giả giữa các hạt.
DEFAULT_SEGMENT_CFG = {
    "use_clahe": False,
    "clahe_clip_limit": 3.0,
    "clahe_grid_size": (8, 8),
    "use_tophat": True,
    "tophat_kernel_size": 61,
    "otsu_scale": 0.85,
    "use_adaptive_glare_assist": False,
    "adaptive_block_size": 61,
    "glare_high_threshold": 150,
    "glare_assist_c": -2.0,
    "morph_kernel_size": 3,
    "open_iter": 1,
    "close_iter": 2,
    "dist_smooth_ksize": 5,
    "dist_foreground_ratio": 0.50,
    "sure_bg_dilate_iter": 2,
    # Chỉ bỏ bụi, vệt nền mờ và đồng xu. Vật tròn/méo vẫn giữ lại cho TV4 xếp loại.
    "min_grain_area": 40,
    "min_contrast": 12,
    "exclude_coin": True,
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

# TV4: Ngưỡng phân loại. Chiều dài so với hạt nguyên trong cùng ảnh; màu so với các hạt
# xung quanh, vì ánh sáng và màu nền khác nhau giữa các ảnh.
DEFAULT_CLS_CFG = {
    # Chiều dài hạt gãy và hạt nguyên tách thành hai cụm, khe giữa nằm quanh 0,75.
    "broken_rel_len_thresh": 0.75,
    # Độ vàng: kênh b (Lab) cao hơn trung vị các hạt lân cận.
    "yellow_delta_b": 6.0,
    "yellow_delta_b_strong": 12.0,
    # Độ sẫm: kênh L (Lab) chia cho trung vị các hạt lân cận.
    "dark_rel_l": 0.75,
    "dark_rel_l_strong": 0.60,
    # Tạp chất: ngả đỏ nâu, hoặc rất sẫm mà không thuôn dài, hoặc tròn mà to hơn cả hạt nguyên
    # (mảnh gãy không thể như vậy; viền phải đặc để không nhầm với cụm mảnh vỡ dính nhau).
    "impurity_delta_a": 7.0,
    "impurity_max_aspect": 1.6,
    "impurity_round_aspect": 1.25,
    "impurity_round_rel_area": 1.0,
    "impurity_round_solidity": 0.92,
}
# Hạt nguyên = phân vị 90 của chiều dài trong ảnh; màu tham chiếu = trung vị 25 hạt gần nhất.
WHOLE_LENGTH_QUANTILE = 0.90
COLOR_NEIGHBORS = 25

# Mở rộng ngoài 4 notebook: mặc định TẮT để khớp đúng kết quả nhóm
DEFAULT_DARK_IMPURITY_CFG = {
    "enabled": False,
    "gray_threshold": 55,
    "min_area": 55,
    "max_area": 7500,
    "open_iter": 1,
}