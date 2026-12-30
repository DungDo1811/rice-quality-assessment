"""
Phân loại màu sắc & chất lượng 2 tầng và tổng hợp thống kê —
đồng bộ theo 04_Classificatioon_Statistics_.ipynb (TV4).
"""
import io
from pathlib import Path
import numpy as np
import pandas as pd

from src.config import COLOR_LABELS, DEFAULT_CLS_FALLBACK_CFG, QUALITY_LABELS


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


def get_fallback_thresholds(overrides: dict | None = None) -> dict:
    th = dict(DEFAULT_CLS_FALLBACK_CFG)
    if overrides:
        for k in DEFAULT_CLS_FALLBACK_CFG:
            if k in overrides:
                th[k] = float(overrides[k])
    th["class_profiles"] = {}
    return th


def analyze_reference_ranges_from_tv3(df_ref: pd.DataFrame) -> tuple[dict, pd.DataFrame]:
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
    available_cols = [c for c in metric_cols if c in df_ref.columns]

    good_df = df_ref[df_ref["label_name"] == "Tốt"]
    ref_base_area = (
        float(good_df["shape_area"].median())
        if (not good_df.empty and "shape_area" in good_df.columns)
        else float(df_ref["shape_area"].median())
    )
    ref_base_length = (
        float(good_df["shape_length"].median())
        if (not good_df.empty and "shape_length" in good_df.columns)
        else float(df_ref["shape_length"].median())
    )

    work_ref = df_ref.copy()
    work_ref["rel_area"] = work_ref["shape_area"] / max(1e-6, ref_base_area)
    work_ref["rel_length"] = work_ref["shape_length"] / max(1e-6, ref_base_length)
    profile_cols = available_cols + ["rel_area", "rel_length"]

    range_rows = []
    class_profiles: dict[str, dict] = {}
    for lbl, grp in work_ref.groupby("label_name"):
        stat_row = {"label_name": lbl, "sample_count": int(len(grp))}
        prof = {}
        for col in profile_cols:
            s = grp[col].dropna()
            if s.empty:
                continue
            stat_row[f"{col}_min"] = round(float(s.min()), 4)
            stat_row[f"{col}_max"] = round(float(s.max()), 4)
            stat_row[f"{col}_mean"] = round(float(s.mean()), 4)
            stat_row[f"{col}_median"] = round(float(s.median()), 4)

            q25 = float(s.quantile(0.25))
            q75 = float(s.quantile(0.75))
            med = float(s.median())
            iqr = max(1e-4, q75 - q25)
            prof[col] = {"min": float(s.min()), "max": float(s.max()), "median": med, "iqr": iqr}
        range_rows.append(stat_row)
        class_profiles[lbl] = prof

    if not good_df.empty:
        good_y_q75 = float(good_df["color_yellow_ratio"].quantile(0.75))
        good_d_q75 = float(good_df["color_dark_ratio"].quantile(0.75))
        good_v_q25 = float(good_df["color_v_mean"].quantile(0.25))
        good_sol_q25 = float(good_df["shape_solidity"].quantile(0.25))
    else:
        good_y_q75, good_d_q75, good_v_q25, good_sol_q25 = 0.14, 0.14, 105.0, 0.82

    defect_df = df_ref[df_ref["label_name"].isin(["Kém", "Tệ", "Tạp chất"])]
    if not defect_df.empty:
        def_y_med = float(defect_df["color_yellow_ratio"].median())
        def_d_med = float(defect_df["color_dark_ratio"].median())
        yellow_thresh = float(np.clip((good_y_q75 + def_y_med) / 2.0, good_y_q75 + 0.02, 0.65))
        dark_thresh = float(np.clip((good_d_q75 + def_d_med) / 2.0, good_d_q75 + 0.02, 0.65))
    else:
        yellow_thresh = min(0.55, good_y_q75 + 0.08)
        dark_thresh = min(0.55, good_d_q75 + 0.08)

    broken_df = work_ref[work_ref["label_name"] == "Vỡ"]
    if not broken_df.empty:
        broken_rel_area_thresh = float(np.clip((broken_df["rel_area"].quantile(0.75) + 1.0) / 2.0, 0.45, 0.85))
        broken_rel_len_thresh = float(np.clip((broken_df["rel_length"].quantile(0.75) + 1.0) / 2.0, 0.50, 0.88))
    else:
        broken_rel_area_thresh = 0.68
        broken_rel_len_thresh = 0.74

    thresholds = {
        "yellow_ratio_thresh": round(yellow_thresh, 4),
        "dark_ratio_thresh": round(dark_thresh, 4),
        "dark_v_mean_thresh": round(max(60.0, good_v_q25 * 0.82), 2),
        "good_solidity_min": round(max(0.72, min(0.95, good_sol_q25)), 4),
        "broken_rel_area_thresh": round(broken_rel_area_thresh, 4),
        "broken_rel_len_thresh": round(broken_rel_len_thresh, 4),
        "class_profiles": class_profiles,
    }
    return thresholds, pd.DataFrame(range_rows)


def classify_color_label(row: dict | pd.Series, thresholds: dict) -> str:
    h_val = row.get("color_h_mean", np.nan)
    s_val = row.get("color_s_mean", np.nan)
    v_val = row.get("color_v_mean", np.nan)
    y_ratio = row.get("color_yellow_ratio", np.nan)
    d_ratio = row.get("color_dark_ratio", np.nan)

    if any(pd.isna(x) or np.isinf(x) for x in (h_val, s_val, v_val, y_ratio, d_ratio)):
        return "Không xác định"

    y_th = float(thresholds["yellow_ratio_thresh"])
    d_th = float(thresholds["dark_ratio_thresh"])
    v_th = float(thresholds["dark_v_mean_thresh"])

    is_yellow = (y_ratio >= y_th) or ((15.0 <= h_val <= 38.0) and (s_val >= 50.0) and (y_ratio >= y_th * 0.75))
    is_dark = (d_ratio >= d_th) or ((v_val <= v_th) and (d_ratio >= d_th * 0.65))

    if is_yellow and is_dark:
        return "Vàng" if y_ratio >= d_ratio else "Sẫm"
    elif is_yellow:
        return "Vàng"
    elif is_dark:
        return "Sẫm"
    elif 0.0 <= v_val <= 255.0 and 0.0 <= s_val <= 255.0:
        return "Bình thường"
    return "Không xác định"


def _distance_to_class_profile(sample_dict: dict, profile: dict) -> float:
    weights = {
        "rel_area": 1.6,
        "rel_length": 1.6,
        "shape_aspect_ratio": 1.2,
        "shape_solidity": 1.2,
        "color_h_mean": 1.0,
        "color_s_mean": 1.2,
        "color_v_mean": 1.3,
        "color_yellow_ratio": 1.8,
        "color_dark_ratio": 1.8,
    }
    dist_sum = 0.0
    w_sum = 0.0
    for col, w in weights.items():
        if col not in sample_dict or col not in profile:
            continue
        val = sample_dict[col]
        if pd.isna(val) or np.isinf(val):
            continue
        med = profile[col]["median"]
        scale = max(profile[col]["iqr"], abs(med) * 0.15, 0.05)
        dist_sum += w * abs(val - med) / scale
        w_sum += w
    return (dist_sum / w_sum) if w_sum > 0 else float("inf")


def classify_quality_label(
    row: dict | pd.Series,
    batch_base_area: float,
    batch_base_length: float,
    thresholds: dict,
) -> str:
    area = row.get("shape_area", np.nan)
    length = row.get("shape_length", np.nan)
    aspect = row.get("shape_aspect_ratio", np.nan)
    solidity = row.get("shape_solidity", np.nan)
    h_val = row.get("color_h_mean", np.nan)
    s_val = row.get("color_s_mean", np.nan)
    v_val = row.get("color_v_mean", np.nan)
    y_ratio = row.get("color_yellow_ratio", np.nan)
    d_ratio = row.get("color_dark_ratio", np.nan)
    color_lbl = row.get("color_label", "Không xác định")

    if any(pd.isna(x) or np.isinf(x) for x in (area, length, aspect, solidity, v_val, y_ratio, d_ratio)):
        return "Không xác định"
    if area <= 0 or length <= 0 or color_lbl == "Không xác định":
        return "Không xác định"

    rel_area = float(area) / max(1e-6, batch_base_area)
    rel_length = float(length) / max(1e-6, batch_base_length)
    profiles = thresholds.get("class_profiles", {})
    broken_area_th = float(thresholds["broken_rel_area_thresh"])
    broken_len_th = float(thresholds["broken_rel_len_thresh"])
    good_sol_min = float(thresholds["good_solidity_min"])

    sample_vec_dict = {
        "rel_area": rel_area,
        "rel_length": rel_length,
        "shape_aspect_ratio": float(aspect),
        "shape_solidity": float(solidity),
        "color_h_mean": float(h_val),
        "color_s_mean": float(s_val),
        "color_v_mean": float(v_val),
        "color_yellow_ratio": float(y_ratio),
        "color_dark_ratio": float(d_ratio),
    }

    if (aspect < 1.25 and rel_area > 1.75) or (solidity < 0.62):
        return "Tạp chất" if "Tạp chất" in profiles else "Tệ"
    elif (rel_area < broken_area_th) and (rel_length < broken_len_th):
        return "Vỡ"
    elif (color_lbl == "Bình thường") and (rel_area >= broken_area_th) and (solidity >= good_sol_min):
        if "Tốt" in profiles:
            return "Tốt" if _distance_to_class_profile(sample_vec_dict, profiles["Tốt"]) <= 2.5 else "Kém"
        return "Tốt"
    else:
        if not profiles:
            return "Không xác định"

        best_lbl = "Không xác định"
        best_dist = float("inf")
        for lbl, prof in profiles.items():
            d = _distance_to_class_profile(sample_vec_dict, prof)
            if d < best_dist:
                best_dist = d
                best_lbl = lbl

        if best_dist > 4.0:
            return "Không xác định"
        elif best_lbl in ("Tốt", "Vỡ", "Kém", "Tệ", "Tạp chất"):
            return best_lbl
        return "Không xác định"


def classify_grains(
    grains_with_features: list[dict],
    thresholds: dict,
) -> tuple[list[dict], dict]:
    if not grains_with_features:
        return [], {"batch_base_area": 1.0, "batch_base_length": 1.0}

    valid_areas = pd.Series([g.get("shape_area", np.nan) for g in grains_with_features]).dropna()
    valid_lens = pd.Series([g.get("shape_length", np.nan) for g in grains_with_features]).dropna()

    batch_base_area = float(valid_areas.quantile(0.65)) if len(valid_areas) > 0 else 1.0
    batch_base_length = float(valid_lens.quantile(0.65)) if len(valid_lens) > 0 else 1.0

    enriched: list[dict] = []
    for g in grains_with_features:
        item = dict(g)
        color_lbl = classify_color_label(item, thresholds)
        item["color_label"] = color_lbl

        q_lbl = classify_quality_label(item, batch_base_area, batch_base_length, thresholds)
        item["quality_label"] = q_lbl
        item["quality"] = q_lbl

        area = item.get("shape_area", np.nan)
        length = item.get("shape_length", np.nan)
        item["rel_area"] = round(float(area) / max(1e-6, batch_base_area), 4) if not pd.isna(area) else np.nan
        item["rel_length"] = round(float(length) / max(1e-6, batch_base_length), 4) if not pd.isna(length) else np.nan
        item.setdefault("source", "bright")
        enriched.append(item)

    return enriched, {
        "batch_base_area": round(batch_base_area, 2),
        "batch_base_length": round(batch_base_length, 2),
    }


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