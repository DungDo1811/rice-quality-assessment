"""
Quản lý preset cấu hình JSON và xuất báo cáo tóm tắt.

Kiểm tra tên preset an toàn, đọc/ghi bộ tham số (tiền xử lý, phân đoạn,
phân loại, tạp chất tối màu) trong thư mục presets/, và tạo báo cáo
Markdown tổng hợp chất lượng mẻ gạo.
"""
import json
import os
import re
from datetime import datetime

from src.config import PROJECT_ROOT

PRESETS_DIR = os.path.join(PROJECT_ROOT, "presets")
_SAFE_NAME_RE = re.compile(r"^[a-zA-Z0-9_-]{1,40}$")


def ensure_presets_dir() -> str:
    os.makedirs(PRESETS_DIR, exist_ok=True)
    return PRESETS_DIR


def list_presets() -> list[str]:
    ensure_presets_dir()
    names = []
    for fname in os.listdir(PRESETS_DIR):
        if fname.lower().endswith(".json"):
            stem = fname[:-5]
            if _SAFE_NAME_RE.match(stem):
                names.append(stem)
    return sorted(names)


def _resolve_preset_path(name: str) -> str:
    clean = (name or "").strip()
    if not _SAFE_NAME_RE.match(clean):
        raise ValueError("Tên preset chỉ được dùng chữ, số, `-`, `_` (tối đa 40 ký tự).")
    base_real = os.path.realpath(ensure_presets_dir())
    target_real = os.path.realpath(os.path.join(base_real, f"{clean}.json"))
    if os.path.commonpath([base_real, target_real]) != base_real:
        raise ValueError("Đường dẫn preset không hợp lệ.")
    return target_real


def save_preset(name: str, payload: dict) -> str:
    path = _resolve_preset_path(name)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    return path


def load_preset(name: str) -> dict:
    path = _resolve_preset_path(name)
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, dict):
        raise ValueError("File preset không đúng định dạng JSON object.")
    return data


def build_summary_report_md(
    image_name: str,
    total_grains: int,
    summary: dict[str, int],
    mean_area: float,
    preset_name: str | None = None,
) -> str:
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    denom = max(1, total_grains)
    lines = [
        f"# Báo cáo kiểm định chất lượng mẻ gạo: `{image_name}`",
        f"- Thời gian: {now}",
        f"- Preset áp dụng: `{preset_name or 'mặc định'}`",
        f"- Tổng số hạt ghi nhận: **{total_grains}**",
        f"- Diện tích trung bình: **{mean_area:.1f} px²**",
        "",
        "| Loại | Số lượng | Tỷ lệ (%) |",
        "|---|---:|---:|",
    ]
    for k, v in summary.items():
        lines.append(f"| {k} | {v} | {v * 100.0 / denom:.2f}% |")
    return "\n".join(lines) + "\n"