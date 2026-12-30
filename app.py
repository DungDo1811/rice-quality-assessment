"""
Giao diện Web Streamlit đồng bộ quy trình 4 phân hệ TV1–TV4.
Tách cache 2 tầng (TV1–TV3 và TV4) để chỉnh ngưỡng phân loại mượt hơn.
"""
import hashlib
import json
import os
import cv2
import numpy as np
import pandas as pd
import streamlit as st

from src.classification import (
    analyze_reference_ranges_from_tv3,
    classify_grains,
    compute_hsv_stats,
    get_fallback_thresholds,
    load_reference_features_csv,
    merge_bright_and_dark_grains,
    summarize_colors,
    summarize_quality,
)
from src.config import (
    BATCH_RICE_DIR,
    COLOR_LABELS,
    DEFAULT_CLS_FALLBACK_CFG,
    DEFAULT_DARK_IMPURITY_CFG,
    DEFAULT_FEATURE_CFG,
    DEFAULT_PREPROCESS_CFG,
    DEFAULT_SEGMENT_CFG,
    QUALITY_LABELS,
    REF_FEAT_CSV_PATH,
    SUPPORTED_EXTS,
)
from src.dark_impurities import extract_dark_impurities
from src.features import HAS_SKIMAGE, extract_features_for_grains
from src.preprocessing import process_image_dual_branch
from src.presets import build_summary_report_md, list_presets, load_preset, save_preset
from src.security import (
    ImageValidationError,
    decode_uploaded_image_safe,
    resolve_batch_image_path,
)
from src.segmentation import (
    extract_grain_instances,
    separate_touching_grains_watershed,
    threshold_and_morph,
)
from src.visualization import draw_segmentation, grains_to_dataframe

MAX_REF_CSV_BYTES = 10 * 1024 * 1024

st.set_page_config(page_title="Nhận diện Chất lượng Gạo - Web App", page_icon="🌾", layout="wide")
st.title("🌾 Đồ án Xử lý ảnh: Phân đoạn & Phân loại Chất lượng Hạt Gạo (TV1–TV4)")

if not HAS_SKIMAGE:
    st.warning("Chưa cài `scikit-image` nên 4 đặc trưng GLCM (TV3) đang tạm để NaN. Cài thêm `scikit-image` hoặc build lại Docker để khớp đầy đủ TV3.")


@st.cache_data(show_spinner=False)
def _load_reference_profile_cached(ref_sha: str, ref_bytes: bytes):
    _ = ref_sha
    df_ref = load_reference_features_csv(ref_bytes)
    thresholds, df_ranges = analyze_reference_ranges_from_tv3(df_ref)
    return thresholds, df_ranges, int(len(df_ref))


@st.cache_data(show_spinner=False)
def _run_tv1_tv2_tv3_cached(
    image_sha256: str,
    raw_bytes: bytes,
    p1_json: str,
    seg_json: str,
    feat_json: str,
):
    _ = image_sha256
    img_raw_bgr = decode_uploaded_image_safe(raw_bytes)
    p1_cfg = json.loads(p1_json)
    seg_cfg = json.loads(seg_json)
    feat_cfg = json.loads(feat_json)

    img_resized, img_color_clean, img_gray_enhanced = process_image_dual_branch(img_raw_bgr, p1_cfg)
    clean_mask, work_img = threshold_and_morph(img_gray_enhanced, seg_cfg)
    markers = separate_touching_grains_watershed(clean_mask, seg_cfg)
    label_map, raw_grains = extract_grain_instances(img_gray_enhanced, markers, seg_cfg)
    grains_feat = extract_features_for_grains(raw_grains, img_color_clean, feat_cfg)
    final_mask = (label_map > 0).astype(np.uint8) * 255
    return img_resized, img_color_clean, img_gray_enhanced, work_img, final_mask, label_map, grains_feat


@st.cache_data(show_spinner=False)
def _run_tv4_and_render_cached(
    pipeline_key: str,
    cls_json: str,
    dark_json: str,
    ref_sha: str,
    show_labels: bool,
    _img_color_clean: np.ndarray,
    _img_gray_enhanced: np.ndarray,
    _label_map: np.ndarray,
    _grains_feat: list[dict],
    _class_profiles: dict,
):
    _ = (pipeline_key, ref_sha)
    cls_scalar = json.loads(cls_json)
    dark_cfg = json.loads(dark_json)

    thresholds = dict(cls_scalar)
    thresholds["class_profiles"] = _class_profiles

    bright_grains, batch_meta = classify_grains(_grains_feat, thresholds)
    dark_grains = extract_dark_impurities(_img_color_clean, _img_gray_enhanced, _label_map, dark_cfg)
    grains = merge_bright_and_dark_grains(bright_grains, dark_grains)

    vis_color = draw_segmentation(_img_color_clean, grains, show_labels=show_labels)
    vis_gray = draw_segmentation(
        cv2.cvtColor(_img_gray_enhanced, cv2.COLOR_GRAY2BGR),
        grains,
        show_labels=show_labels,
    )
    ok, png_buf = cv2.imencode(".png", vis_color)
    return grains, batch_meta, vis_color, vis_gray, (png_buf.tobytes() if ok else b"")


def _load_input_bytes():
    mode = st.sidebar.radio("Nguồn ảnh:", ["Tải ảnh lên", "batch_dataset"])
    if mode == "Tải ảnh lên":
        up = st.sidebar.file_uploader("Ảnh mẻ gạo", type=["jpg", "jpeg", "png", "bmp"])
        if up is None:
            return None, "uploaded_image"
        return up.getvalue(), os.path.splitext(os.path.basename(up.name))[0]

    batch_dir = str(BATCH_RICE_DIR)
    if not os.path.isdir(batch_dir):
        return None, "batch_image"
    files = sorted(f for f in os.listdir(batch_dir) if f.lower().endswith(SUPPORTED_EXTS))
    if not files:
        return None, "batch_image"
    chosen = st.sidebar.selectbox("Chọn ảnh:", files)
    safe_path = resolve_batch_image_path(batch_dir, chosen, SUPPORTED_EXTS)
    with open(safe_path, "rb") as f:
        return f.read(), os.path.splitext(os.path.basename(safe_path))[0]


def _load_reference_csv():
    ref_up = st.sidebar.file_uploader(
        "CSV mẫu TV3 (tuỳ chọn, thay file mặc định):",
        type=["csv"],
        help="Tải file reference_grain_features.csv để TV4 dùng đúng class_profiles.",
    )
    if ref_up is not None:
        raw = ref_up.getvalue()
        if len(raw) > MAX_REF_CSV_BYTES:
            st.sidebar.error("File CSV mẫu vượt quá 10 MB.")
            return None, "none", None, 0
        sha = hashlib.sha256(raw).hexdigest()
        try:
            th, df_r, cnt = _load_reference_profile_cached(sha, raw)
            return th, sha, df_r, cnt
        except Exception as exc:
            st.sidebar.error(f"CSV mẫu không hợp lệ: {exc}")
            return None, "none", None, 0

    if REF_FEAT_CSV_PATH.is_file():
        raw = REF_FEAT_CSV_PATH.read_bytes()
        if len(raw) <= MAX_REF_CSV_BYTES:
            sha = hashlib.sha256(raw).hexdigest()
            try:
                th, df_r, cnt = _load_reference_profile_cached(sha, raw)
                return th, sha, df_r, cnt
            except Exception as exc:
                st.sidebar.warning(f"Không đọc được {REF_FEAT_CSV_PATH.name}: {exc}")

    return None, "none", None, 0


def _bump_preset_ver():
    st.session_state["preset_ver"] = int(st.session_state.get("preset_ver", 0)) + 1


def _sidebar_configs(ref_thresholds: dict | None):
    pv = int(st.session_state.get("preset_ver", 0))

    st.sidebar.subheader("Preset cấu hình")
    preset_names = list_presets()
    picked_preset = st.sidebar.selectbox("Tải preset:", [""] + preset_names)
    if picked_preset and st.sidebar.button("Áp dụng preset"):
        try:
            loaded = load_preset(picked_preset)
            for key_map, target in (
                ("p1", "p1_cfg"),
                ("seg", "seg_cfg"),
                ("feat", "feat_cfg"),
                ("cls", "cls_cfg"),
                ("dark", "dark_cfg"),
            ):
                if isinstance(loaded.get(key_map), dict):
                    st.session_state[target] = loaded[key_map]
            st.session_state["active_preset"] = picked_preset
            _bump_preset_ver()
            st.rerun()
        except ValueError as exc:
            st.sidebar.error(str(exc))

    p1 = dict(DEFAULT_PREPROCESS_CFG)
    p1.update(st.session_state.get("p1_cfg", {}))
    with st.sidebar.expander("1. Tiền xử lý (TV1)", expanded=False):
        p1["color_clahe_clip"] = st.slider("CLAHE màu", 0.5, 5.0, float(p1["color_clahe_clip"]), 0.1, key=f"p1_c_clip_{pv}")
        p1["gray_low_freq_kernel"] = st.slider("Kernel tần số thấp", 21, 91, int(p1["gray_low_freq_kernel"]), 2, key=f"p1_lk_{pv}")
        p1["gray_low_scale"] = st.slider("Hệ số hạ nền", 0.3, 1.2, float(p1["gray_low_scale"]), 0.02, key=f"p1_ls_{pv}")
        p1["gray_high_boost"] = st.slider("Hệ số tăng biên", 0.5, 2.5, float(p1["gray_high_boost"]), 0.05, key=f"p1_hb_{pv}")
        p1["gray_clahe_clip"] = st.slider("CLAHE xám", 0.5, 6.0, float(p1["gray_clahe_clip"]), 0.1, key=f"p1_g_clip_{pv}")

    seg = dict(DEFAULT_SEGMENT_CFG)
    seg.update(st.session_state.get("seg_cfg", {}))
    with st.sidebar.expander("2. Phân đoạn (TV2)", expanded=False):
        seg["use_clahe"] = st.checkbox("CLAHE", value=bool(seg["use_clahe"]), key=f"seg_uc_{pv}")
        seg["clahe_clip_limit"] = st.slider("CLAHE clip", 1.0, 6.0, float(seg["clahe_clip_limit"]), 0.1, key=f"seg_cc_{pv}")
        seg["use_tophat"] = st.checkbox("Top-Hat", value=bool(seg["use_tophat"]), key=f"seg_ut_{pv}")
        seg["tophat_kernel_size"] = st.slider("Top-Hat kernel", 21, 61, int(seg["tophat_kernel_size"]), 2, key=f"seg_tk_{pv}")
        seg["use_adaptive_glare_assist"] = st.checkbox("Adaptive chống lóa", value=bool(seg["use_adaptive_glare_assist"]), key=f"seg_ua_{pv}")
        seg["adaptive_block_size"] = st.slider("Adaptive block size", 21, 61, int(seg["adaptive_block_size"]), 2, key=f"seg_ab_{pv}")
        seg["glare_high_threshold"] = st.slider("Ngưỡng vùng lóa", 100, 240, int(seg["glare_high_threshold"]), 5, key=f"seg_gt_{pv}")
        seg["glare_assist_c"] = st.slider("Adaptive C", -10.0, 10.0, float(seg["glare_assist_c"]), 0.5, key=f"seg_ac_{pv}")
        seg["open_iter"] = st.slider("Morph Open", 0, 3, int(seg["open_iter"]), 1, key=f"seg_oi_{pv}")
        seg["close_iter"] = st.slider("Morph Close", 0, 3, int(seg["close_iter"]), 1, key=f"seg_ci_{pv}")
        seg["dist_smooth_ksize"] = st.slider("Mịn Distance", 3, 15, int(seg["dist_smooth_ksize"]), 2, key=f"seg_ds_{pv}")
        seg["dist_foreground_ratio"] = st.slider("Tỷ lệ lõi Watershed", 0.10, 0.60, float(seg["dist_foreground_ratio"]), 0.02, key=f"seg_df_{pv}")
        seg["sure_bg_dilate_iter"] = st.slider("Sure BG dilate", 1, 5, int(seg["sure_bg_dilate_iter"]), 1, key=f"seg_sb_{pv}")
        seg["min_grain_area"] = st.slider("Area min", 10, 200, int(seg["min_grain_area"]), 5, key=f"seg_mina_{pv}")
        seg["max_grain_area"] = st.slider("Area max", 200, 2000, int(seg["max_grain_area"]), 50, key=f"seg_maxa_{pv}")
        seg["min_aspect_ratio"] = st.slider("AR min", 1.0, 3.0, float(seg["min_aspect_ratio"]), 0.05, key=f"seg_minar_{pv}")
        seg["max_aspect_ratio"] = st.slider("AR max", 3.0, 12.0, float(seg["max_aspect_ratio"]), 0.5, key=f"seg_maxar_{pv}")
        seg["max_circularity"] = st.slider("Circularity max", 0.3, 1.0, float(seg["max_circularity"]), 0.02, key=f"seg_mc_{pv}")
        seg["min_solidity"] = st.slider("Solidity min", 0.5, 1.0, float(seg["min_solidity"]), 0.02, key=f"seg_ms_{pv}")

    feat = dict(DEFAULT_FEATURE_CFG)
    feat.update(st.session_state.get("feat_cfg", {}))
    with st.sidebar.expander("3. Đặc trưng (TV3)", expanded=False):
        feat["yellow_h_min"] = st.slider("Yellow H min", 0, 40, int(feat["yellow_h_min"]), 1, key=f"f_yhmin_{pv}")
        feat["yellow_h_max"] = st.slider("Yellow H max", 20, 60, int(feat["yellow_h_max"]), 1, key=f"f_yhmax_{pv}")
        feat["yellow_s_min"] = st.slider("Yellow S min", 10, 150, int(feat["yellow_s_min"]), 5, key=f"f_ys_{pv}")
        feat["yellow_v_min"] = st.slider("Yellow V min", 10, 150, int(feat["yellow_v_min"]), 5, key=f"f_yv_{pv}")
        feat["dark_v_max"] = st.slider("Dark V max", 20, 140, int(feat["dark_v_max"]), 5, key=f"f_dv_{pv}")
        feat["dark_s_min"] = st.slider("Dark S min", 0, 120, int(feat["dark_s_min"]), 5, key=f"f_ds_{pv}")
        feat["glcm_levels"] = st.selectbox("GLCM levels", [16, 32, 64, 128], index=[16, 32, 64, 128].index(int(feat["glcm_levels"])) if int(feat["glcm_levels"]) in (16, 32, 64, 128) else 2, key=f"f_gl_{pv}")

    cls_scalar = dict(DEFAULT_CLS_FALLBACK_CFG)
    if ref_thresholds:
        for k in DEFAULT_CLS_FALLBACK_CFG:
            if k in ref_thresholds:
                cls_scalar[k] = float(ref_thresholds[k])
    if isinstance(st.session_state.get("cls_cfg"), dict):
        for k in DEFAULT_CLS_FALLBACK_CFG:
            if k in st.session_state["cls_cfg"]:
                cls_scalar[k] = float(st.session_state["cls_cfg"][k])

    with st.sidebar.expander("4. Phân loại (TV4)", expanded=True):
        cls_scalar["yellow_ratio_thresh"] = st.slider("Ngưỡng tỷ lệ Vàng", 0.02, 0.70, float(cls_scalar["yellow_ratio_thresh"]), 0.01, key=f"c_yr_{pv}")
        cls_scalar["dark_ratio_thresh"] = st.slider("Ngưỡng tỷ lệ Sẫm", 0.02, 0.70, float(cls_scalar["dark_ratio_thresh"]), 0.01, key=f"c_dr_{pv}")
        cls_scalar["dark_v_mean_thresh"] = st.slider("Ngưỡng sáng V Sẫm", 30.0, 180.0, float(cls_scalar["dark_v_mean_thresh"]), 1.0, key=f"c_dv_{pv}")
        cls_scalar["good_solidity_min"] = st.slider("Solidity min Tốt", 0.65, 0.96, float(cls_scalar["good_solidity_min"]), 0.01, key=f"c_gs_{pv}")
        cls_scalar["broken_rel_area_thresh"] = st.slider("Ngưỡng Vỡ (rel_area)", 0.35, 0.90, float(cls_scalar["broken_rel_area_thresh"]), 0.01, key=f"c_ba_{pv}")
        cls_scalar["broken_rel_len_thresh"] = st.slider("Ngưỡng Vỡ (rel_length)", 0.40, 0.92, float(cls_scalar["broken_rel_len_thresh"]), 0.01, key=f"c_bl_{pv}")

    dark = dict(DEFAULT_DARK_IMPURITY_CFG)
    dark.update(st.session_state.get("dark_cfg", {}))
    with st.sidebar.expander("Mở rộng: Tạp chất tối (ngoài NB)", expanded=False):
        dark["enabled"] = st.checkbox("Bật nhánh tối (tắt = khớp NB)", value=bool(dark["enabled"]), key=f"d_en_{pv}")
        dark["gray_threshold"] = st.slider("Ngưỡng xám tối", 15, 110, int(dark["gray_threshold"]), 5, key=f"d_gt_{pv}")
        dark["min_area"] = st.slider("Area tối min", 5, 200, int(dark["min_area"]), 5, key=f"d_mina_{pv}")
        dark["max_area"] = st.slider("Area tối max", 200, 5000, int(dark["max_area"]), 100, key=f"d_maxa_{pv}")
        dark["open_iter"] = st.slider("Open tối", 0, 3, int(dark["open_iter"]), 1, key=f"d_oi_{pv}")

    show_labels = st.sidebar.checkbox("Hiện nhãn ID trên ảnh", value=True)

    preset_save_name = st.sidebar.text_input("Tên preset mới:", value=st.session_state.get("active_preset", ""))
    if st.sidebar.button("Lưu preset"):
        try:
            save_preset(
                preset_save_name,
                {"p1": p1, "seg": seg, "feat": feat, "cls": cls_scalar, "dark": dark},
            )
            st.session_state["active_preset"] = preset_save_name.strip()
            st.sidebar.success(f"Đã lưu `{preset_save_name.strip()}`")
        except ValueError as exc:
            st.sidebar.error(str(exc))

    return p1, seg, feat, cls_scalar, dark, show_labels


try:
    raw_bytes, image_name = _load_input_bytes()
except ImageValidationError as exc:
    st.error(str(exc))
    st.stop()

ref_thresholds, ref_sha, df_ref_ranges, ref_count = _load_reference_csv()
if ref_thresholds:
    st.sidebar.success(f"Đã nạp hồ sơ mẫu TV4 ({ref_count} mẫu).")
else:
    st.sidebar.info("Chưa có `reference_grain_features.csv` — dùng ngưỡng fallback TV4 (các hạt không đủ chuẩn Tốt/Vỡ/Tệ sẽ gán `Không xác định`).")

p1_cfg, seg_cfg, feat_cfg, cls_scalar, dark_cfg, show_labels = _sidebar_configs(ref_thresholds)
if raw_bytes is None:
    st.info("Hãy tải ảnh hoặc thêm ảnh vào `batch_dataset`.")
    st.stop()

img_sha = hashlib.sha256(raw_bytes).hexdigest()
p1_json = json.dumps(p1_cfg, sort_keys=True)
seg_json = json.dumps(seg_cfg, sort_keys=True)
feat_json = json.dumps(feat_cfg, sort_keys=True)
cls_json = json.dumps(cls_scalar, sort_keys=True)
dark_json = json.dumps(dark_cfg, sort_keys=True)
pipeline_key = hashlib.sha256(f"{img_sha}:{p1_json}:{seg_json}:{feat_json}".encode("utf-8")).hexdigest()

try:
    img_resized, img_color_clean, img_gray_enhanced, work_img, final_mask, label_map, grains_feat = _run_tv1_tv2_tv3_cached(
        img_sha, raw_bytes, p1_json, seg_json, feat_json
    )
except ImageValidationError as exc:
    st.error(str(exc))
    st.stop()

class_profiles = ref_thresholds.get("class_profiles", {}) if ref_thresholds else {}
grains, batch_meta, vis_color, vis_gray, png_bytes = _run_tv4_and_render_cached(
    pipeline_key,
    cls_json,
    dark_json,
    ref_sha,
    show_labels,
    img_color_clean,
    img_gray_enhanced,
    label_map,
    grains_feat,
    class_profiles,
)

df_grains = grains_to_dataframe(grains)
q_summary = summarize_quality(grains)
c_summary = summarize_colors(grains)
hsv_stats = compute_hsv_stats(grains)
total = max(1, len(grains))

summary_rows = []
for lbl in QUALITY_LABELS:
    sub = df_grains[df_grains["quality_label"] == lbl]
    summary_rows.append({
        "group_type": "Chất lượng",
        "label": lbl,
        "count": q_summary[lbl],
        "percentage": round(q_summary[lbl] * 100.0 / total, 2),
        "mean_area_px": round(float(sub["shape_area"].mean()), 2) if not sub["shape_area"].dropna().empty else np.nan,
        "mean_length_px": round(float(sub["shape_length"].mean()), 2) if not sub["shape_length"].dropna().empty else np.nan,
    })
for lbl in COLOR_LABELS:
    sub = df_grains[df_grains["color_label"] == lbl]
    summary_rows.append({
        "group_type": "Màu sắc",
        "label": lbl,
        "count": c_summary[lbl],
        "percentage": round(c_summary[lbl] * 100.0 / total, 2),
        "mean_area_px": round(float(sub["shape_area"].mean()), 2) if not sub["shape_area"].dropna().empty else np.nan,
        "mean_length_px": round(float(sub["shape_length"].mean()), 2) if not sub["shape_length"].dropna().empty else np.nan,
    })
df_summary = pd.DataFrame(summary_rows)
df_q_chart = df_summary[df_summary["group_type"] == "Chất lượng"].set_index("label")["count"]
df_c_chart = df_summary[df_summary["group_type"] == "Màu sắc"].set_index("label")["count"]

q_cols = st.columns(7)
q_cols[0].metric("Tổng", f"{len(grains)}")
for i, lbl in enumerate(QUALITY_LABELS, start=1):
    q_cols[i].metric(lbl, f"{q_summary[lbl]}", f"{q_summary[lbl] * 100.0 / total:.1f}%")

c_cols = st.columns(7)
avg_area = float(df_grains["shape_area"].mean()) if not df_grains["shape_area"].dropna().empty else 0.0
avg_len = float(df_grains["shape_length"].mean()) if not df_grains["shape_length"].dropna().empty else 0.0
avg_wid = float(df_grains["shape_width"].mean()) if not df_grains["shape_width"].dropna().empty else 0.0
c_cols[0].metric("DT TB (px²)", f"{avg_area:.1f}")
c_cols[1].metric("Dài TB (px)", f"{avg_len:.1f}")
c_cols[2].metric("Rộng TB (px)", f"{avg_wid:.1f}")
for i, lbl in enumerate(COLOR_LABELS, start=3):
    c_cols[i].metric(f"Màu: {lbl}", f"{c_summary[lbl]}", f"{c_summary[lbl] * 100.0 / total:.1f}%")

t_res, t_pre, t_mask, t_data = st.tabs(["Kết quả", "Tiền xử lý", "Mặt nạ", "Dữ liệu"])
with t_res:
    c1, c2 = st.columns(2)
    c1.image(cv2.cvtColor(vis_color, cv2.COLOR_BGR2RGB), caption="Ảnh màu sạch (viền theo nhãn TV4)", use_container_width=True)
    c2.image(cv2.cvtColor(vis_gray, cv2.COLOR_BGR2RGB), caption="Ảnh xám tăng cường", use_container_width=True)
    ch1, ch2 = st.columns(2)
    ch1.markdown("**Phân bố chất lượng (TV4)**")
    ch1.bar_chart(df_q_chart)
    ch2.markdown("**Phân bố màu sắc (TV4)**")
    ch2.bar_chart(df_c_chart)
    st.caption(
        f"Mốc mẻ gạo (Q65 TV4): `area={batch_meta['batch_base_area']} px²`, `length={batch_meta['batch_base_length']} px` | "
        f"HSV TB ± STD: `H={hsv_stats['H_mean']}±{hsv_stats['H_std']}`, "
        f"`S={hsv_stats['S_mean']}±{hsv_stats['S_std']}`, `V={hsv_stats['V_mean']}±{hsv_stats['V_std']}`"
    )
with t_pre:
    c1, c2, c3 = st.columns(3)
    c1.image(cv2.cvtColor(img_resized, cv2.COLOR_BGR2RGB), caption="Gốc 800x800", use_container_width=True)
    c2.image(cv2.cvtColor(img_color_clean, cv2.COLOR_BGR2RGB), caption="color_clean (TV1)", use_container_width=True)
    c3.image(img_gray_enhanced, caption="gray_enhanced (TV1)", use_container_width=True)
with t_mask:
    c1, c2 = st.columns(2)
    c1.image(work_img, caption="CLAHE + Top-Hat (TV2)", use_container_width=True)
    c2.image(final_mask, caption="Watershed mask (TV2)", use_container_width=True)
with t_data:
    st.dataframe(df_summary, use_container_width=True, hide_index=True)
    if df_ref_ranges is not None and not df_ref_ranges.empty:
        with st.expander("Phạm vi đặc trưng mẫu TV3 đang dùng"):
            st.dataframe(df_ref_ranges, use_container_width=True, hide_index=True)
    if not df_grains.empty:
        f1, f2 = st.columns(2)
        picked_q = f1.multiselect("Lọc chất lượng:", list(QUALITY_LABELS), default=list(QUALITY_LABELS))
        picked_c = f2.multiselect("Lọc màu sắc:", list(COLOR_LABELS), default=list(COLOR_LABELS))
        df_view = df_grains[df_grains["quality_label"].isin(picked_q) & df_grains["color_label"].isin(picked_c)]
        st.dataframe(df_view, use_container_width=True, height=340)

        report_md = build_summary_report_md(
            image_name=image_name,
            total_grains=len(grains),
            summary=q_summary,
            mean_area=avg_area,
            preset_name=st.session_state.get("active_preset"),
        )
        d1, d2, d3, d4 = st.columns(4)
        d1.download_button("CSV hạt (TV3+TV4)", df_grains.to_csv(index=False, encoding="utf-8-sig").encode("utf-8-sig"), f"{image_name}_classified_grains.csv", "text/csv")
        d2.download_button("CSV thống kê (TV4)", df_summary.to_csv(index=False, encoding="utf-8-sig").encode("utf-8-sig"), f"{image_name}_quality_color_summary.csv", "text/csv")
        if png_bytes:
            d3.download_button("PNG", png_bytes, f"{image_name}_classified.png", "image/png")
        d4.download_button("Báo cáo MD", report_md.encode("utf-8"), f"{image_name}_report.md", "text/markdown")