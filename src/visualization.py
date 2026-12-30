"""
Trực quan hóa kết quả phân đoạn & phân loại (6 nhãn chất lượng, 4 nhãn màu)
và chuyển sang pandas.DataFrame đủ cột TV3–TV4.
"""
import cv2
import numpy as np
import pandas as pd

QUALITY_COLORS_BGR = {
    "Tốt": (0, 220, 0),              # Xanh lá
    "Vỡ": (0, 220, 255),             # Vàng
    "Kém": (233, 180, 86),           # Xanh dương nhạt (#56B4E9)
    "Tệ": (0, 94, 213),              # Cam đỏ (#D55E00)
    "Tạp chất": (220, 70, 200),      # Tím hồng (dễ nhìn trên nền tối)
    "Không xác định": (175, 175, 175),  # Xám
}

QUALITY_SHORT_TAGS = {
    "Tốt": "Tot",
    "Vỡ": "Vo",
    "Kém": "Kem",
    "Tệ": "Te",
    "Tạp chất": "TC",
    "Không xác định": "KXD",
}

DF_COLUMNS = [
    "grain_id",
    "quality_label",
    "quality_reason",
    "color_label",
    "source",
    "feature_status",
    "area_px",
    "shape_area",
    "shape_perimeter",
    "shape_length",
    "shape_width",
    "shape_aspect_ratio",
    "shape_circularity",
    "shape_solidity",
    "rel_area",
    "rel_length",
    "color_r_mean",
    "color_g_mean",
    "color_b_mean",
    "color_h_mean",
    "color_s_mean",
    "color_v_mean",
    "color_s_std",
    "color_v_std",
    "color_yellow_ratio",
    "color_dark_ratio",
    "color_l_med",
    "color_a_med",
    "color_b_med",
    "color_delta_a",
    "color_delta_b",
    "color_rel_l",
    "glcm_contrast",
    "glcm_homogeneity",
    "glcm_energy",
    "glcm_correlation",
    "bbox_x",
    "bbox_y",
    "bbox_w",
    "bbox_h",
    "centroid_x",
    "centroid_y",
]


def draw_segmentation(
    base_bgr: np.ndarray,
    grains: list[dict],
    show_labels: bool = True,
) -> np.ndarray:
    vis = base_bgr.copy()
    for g in grains:
        gid = g["grain_id"]
        label = g.get("quality_label", g.get("quality", "Không xác định"))
        color = QUALITY_COLORS_BGR.get(label, (175, 175, 175))
        tag = QUALITY_SHORT_TAGS.get(label, "KXD")

        x, y, w, h = g["bbox_x"], g["bbox_y"], g["bbox_w"], g["bbox_h"]
        cx, cy = int(round(g["centroid_x"])), int(round(g["centroid_y"]))

        if g.get("contour") is not None:
            cv2.drawContours(vis, [g["contour"]], -1, color, 1)
        cv2.rectangle(vis, (x, y), (x + w, y + h), color, 1)
        cv2.circle(vis, (cx, cy), 2, (0, 0, 255), -1)

        if show_labels:
            label_y = y - 3 if y - 3 > 10 else y + h + 11
            cv2.putText(
                vis,
                f"{gid}:{tag}",
                (x, label_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.32,
                color,
                1,
                cv2.LINE_AA,
            )
    return vis


def grains_to_dataframe(grains: list[dict]) -> pd.DataFrame:
    if not grains:
        return pd.DataFrame(columns=DF_COLUMNS)

    rows = []
    for g in grains:
        row = {col: g.get(col, np.nan) for col in DF_COLUMNS}
        row["quality_label"] = g.get("quality_label", g.get("quality", "Không xác định"))
        row["color_label"] = g.get("color_label", "Không xác định")
        row["source"] = g.get("source", "bright")
        row["feature_status"] = g.get("feature_status", "unknown")
        rows.append(row)
    return pd.DataFrame(rows, columns=DF_COLUMNS)