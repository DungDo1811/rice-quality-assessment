"""
Phân loại màu sắc & chất lượng 2 tầng và tổng hợp thống kê —
đồng bộ theo 04_Classificatioon_Statistics_.ipynb (TV4).
"""
import io
from pathlib import Path
import numpy as np
import pandas as pd

from src.config import (
    COLOR_LABELS,
    COLOR_NEIGHBORS,
    DEFAULT_CLS_CFG,
    QUALITY_LABELS,
    WHOLE_LENGTH_QUANTILE,
)


def load_reference_features_csv(source: Path | str | bytes) -> pd.DataFrame:
    if isinstance(source, (bytes, bytearray)):
        df_ref = pd.read_csv(io.BytesIO(source))
    else:
        df_ref = pd.read_csv(source)

    if "feature_status" in df_ref.columns:
        df_ref = df_ref[df_ref["feature_status"] == "ok"].copy()

    if "label_name" not in df_ref.columns or df_ref.empty:
        raise ValueError("File đặc trưng mẫu thiếu cột 'label_name' hoặc không có dòng hợp lệ.")

    return df_ref.reset_index(drop=True)


def summarize_reference_ranges(df_ref: pd.DataFrame) -> pd.DataFrame:
    """
    Bảng phạm vi đặc trưng của ảnh mẫu, CHỈ để tham khảo. Không dùng để đặt ngưỡng: ảnh mẫu
    Tốt và các ảnh mẫu còn lại đến từ hai nguồn chụp khác nhau, và khác cả ảnh mẻ gạo.
    """
    metric_cols = [
        "shape_area",
        "shape_length",
        "shape_width",
        "shape_aspect_ratio",
        "shape_circularity",
        "shape_solidity",
        "color_h_mean",
        "color_s_mean",
        "color_v_mean",
        "color_yellow_ratio",
        "color_dark_ratio",
    ]
    rows = []
    for lbl, grp in df_ref.groupby("label_name"):
        row = {"label_name": lbl, "sample_count": int(len(grp))}
        for col in metric_cols:
            if col in grp.columns and grp[col].notna().any():
                for stat in ("min", "max", "mean", "median"):
                    row[f"{col}_{stat}"] = round(float(getattr(grp[col], stat)()), 4)
        rows.append(row)
    return pd.DataFrame(rows)


def _is_missing(*values) -> bool:
    return any(v is None or not np.isfinite(v) for v in values)


def add_relative_features(grains: list[dict]) -> dict:
    """
    Thêm các đại lượng so sánh trong cùng ảnh cho từng hạt:
      rel_length  : chiều dài / chiều dài hạt nguyên (phân vị 90 của ảnh)
      rel_area    : diện tích / trung vị diện tích của các hạt nguyên
      color_delta_a, color_delta_b : lệch màu Lab so với trung vị các hạt lân cận
      color_rel_l : độ sáng / trung vị các hạt lân cận
    """
    def column(key):
        return np.array([g.get(key, np.nan) for g in grains], dtype=np.float64)

    length, area = column("shape_length"), column("shape_area")
    inside = np.array([not g.get("touches_border", False) for g in grains])
    usable = inside & np.isfinite(length)
    if not usable.any():
        usable = np.isfinite(length)
    base_length = float(np.quantile(length[usable], WHOLE_LENGTH_QUANTILE)) if usable.any() else 1.0
    whole = usable & (length >= DEFAULT_CLS_CFG["broken_rel_len_thresh"] * base_length)
    base_area = float(np.median(area[whole])) if whole.any() else 1.0

    lab = np.stack([column("color_l_med"), column("color_a_med"), column("color_b_med")], axis=1)
    pos = np.stack([column("centroid_x"), column("centroid_y")], axis=1)
    valid = np.isfinite(lab).all(axis=1)
    for i, g in enumerate(grains):
        g["rel_length"] = round(float(length[i] / max(1e-6, base_length)), 4)
        g["rel_area"] = round(float(area[i] / max(1e-6, base_area)), 4)
        others = valid.copy()
        others[i] = False
        idx = np.flatnonzero(others)
        if not valid[i]:
            g["color_delta_a"] = g["color_delta_b"] = g["color_rel_l"] = np.nan
            continue
        if len(idx):
            near = idx[np.argsort(np.hypot(*(pos[idx] - pos[i]).T))[:COLOR_NEIGHBORS]]
            ref = np.median(lab[near], axis=0)
        else:
            ref = lab[i]
        g["color_delta_a"] = round(float(lab[i, 1] - ref[1]), 4)
        g["color_delta_b"] = round(float(lab[i, 2] - ref[2]), 4)
        g["color_rel_l"] = round(float(lab[i, 0] / max(1.0, ref[0])), 4)
    return {"batch_base_length": round(base_length, 2), "batch_base_area": round(base_area, 2)}


def classify_color_label(row: dict | pd.Series, thresholds: dict) -> str:
    delta_b, rel_l = row.get("color_delta_b", np.nan), row.get("color_rel_l", np.nan)
    if _is_missing(delta_b, rel_l):
        return "Không xác định"
    # Hạt sẫm thường kéo theo lệch màu nên xét Sẫm trước.
    if rel_l <= thresholds["dark_rel_l"]:
        return "Sẫm"
    if delta_b >= thresholds["yellow_delta_b"]:
        return "Vàng"
    return "Bình thường"


def classify_quality_label(row: dict | pd.Series, thresholds: dict) -> tuple[str, str]:
    """
    Trả về (nhãn, lý do). Xét lần lượt:
      1. Tạp chất : ngả đỏ nâu; hoặc rất sẫm mà không thuôn dài; hoặc tròn và to
      2. Vỡ       : ngắn hơn 0,75 chiều dài hạt nguyên trong cùng ảnh, không xét màu
      3. Tệ / Kém : màu lệch nhiều / lệch vừa so với các hạt xung quanh
      4. Tốt      : còn lại
    """
    t = thresholds
    aspect, solidity = row.get("shape_aspect_ratio", np.nan), row.get("shape_solidity", np.nan)
    rel_length, rel_area = row.get("rel_length", np.nan), row.get("rel_area", np.nan)
    delta_a, delta_b = row.get("color_delta_a", np.nan), row.get("color_delta_b", np.nan)
    rel_l = row.get("color_rel_l", np.nan)

    if row.get("touches_border", False):
        return "Không xác định", "chạm mép ảnh"
    if _is_missing(aspect, solidity, rel_length, rel_area, delta_a, delta_b, rel_l):
        return "Không xác định", "thiếu đặc trưng"

    if delta_a >= t["impurity_delta_a"]:
        return "Tạp chất", "ngả đỏ nâu"
    if rel_l <= t["dark_rel_l_strong"] and aspect < t["impurity_max_aspect"]:
        return "Tạp chất", "rất sẫm, không thuôn dài"
    if (
        aspect < t["impurity_round_aspect"]
        and rel_area > t["impurity_round_rel_area"]
        and solidity >= t["impurity_round_solidity"]
    ):
        return "Tạp chất", "tròn và to"

    if rel_length < t["broken_rel_len_thresh"]:
        return "Vỡ", f"dài {rel_length:.0%} hạt nguyên"

    strong, mild = [], []
    if rel_l <= t["dark_rel_l_strong"]:
        strong.append("rất sẫm")
    elif rel_l <= t["dark_rel_l"]:
        mild.append("sẫm")
    if delta_b >= t["yellow_delta_b_strong"]:
        strong.append("rất vàng")
    elif delta_b >= t["yellow_delta_b"]:
        mild.append("ngả vàng")
    if strong or len(mild) >= 2:
        return "Tệ", ", ".join(strong + mild)
    if mild:
        return "Kém", mild[0]
    return "Tốt", "đủ dài, màu đều"


def classify_grains(
    grains_with_features: list[dict],
    thresholds: dict | None = None,
) -> tuple[list[dict], dict]:
    if not grains_with_features:
        return [], {"batch_base_area": 1.0, "batch_base_length": 1.0}

    th = dict(DEFAULT_CLS_CFG)
    th.update(thresholds or {})
    enriched = [dict(g) for g in grains_with_features]
    batch_meta = add_relative_features(enriched)
    for item in enriched:
        item["color_label"] = classify_color_label(item, th)
        item["quality_label"], item["quality_reason"] = classify_quality_label(item, th)
        item["quality"] = item["quality_label"]
        item.setdefault("source", "bright")
    return enriched, batch_meta


def merge_bright_and_dark_grains(
    bright_grains: list[dict],
    dark_grains: list[dict],
) -> list[dict]:
    merged: list[dict] = []
    for g in bright_grains:
        item = dict(g)
        item.setdefault("source", "bright")
        merged.append(item)

    start_id = len(merged) + 1
    for idx, d in enumerate(dark_grains, start=start_id):
        item = dict(d)
        item["grain_id"] = idx
        item.setdefault("source", "dark")
        merged.append(item)
    return merged


def summarize_quality(grains: list[dict]) -> dict[str, int]:
    summary = {lbl: 0 for lbl in QUALITY_LABELS}
    for g in grains:
        lbl = g.get("quality_label", g.get("quality", "Không xác định"))
        if lbl not in summary:
            lbl = "Không xác định"
        summary[lbl] += 1
    return summary


def summarize_colors(grains: list[dict]) -> dict[str, int]:
    summary = {lbl: 0 for lbl in COLOR_LABELS}
    for g in grains:
        lbl = g.get("color_label", "Không xác định")
        if lbl not in summary:
            lbl = "Không xác định"
        summary[lbl] += 1
    return summary


def compute_hsv_stats(grains: list[dict]) -> dict:
    if not grains:
        return {k: np.nan for k in ("H_mean", "H_std", "S_mean", "S_std", "V_mean", "V_std")}

    h_s = pd.Series([g.get("color_h_mean", np.nan) for g in grains]).dropna()
    s_s = pd.Series([g.get("color_s_mean", np.nan) for g in grains]).dropna()
    v_s = pd.Series([g.get("color_v_mean", np.nan) for g in grains]).dropna()
    return {
        "H_mean": round(float(h_s.mean()), 2) if not h_s.empty else np.nan,
        "H_std": round(float(h_s.std(ddof=0)), 2) if not h_s.empty else np.nan,
        "S_mean": round(float(s_s.mean()), 2) if not s_s.empty else np.nan,
        "S_std": round(float(s_s.std(ddof=0)), 2) if not s_s.empty else np.nan,
        "V_mean": round(float(v_s.mean()), 2) if not v_s.empty else np.nan,
        "V_std": round(float(v_s.std(ddof=0)), 2) if not v_s.empty else np.nan,
    }