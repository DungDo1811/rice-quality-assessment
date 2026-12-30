"""Công cụ gán nhãn hạt bằng tay. Chạy: python -m streamlit run label_app.py"""
import inspect
import re

import cv2
import numpy as np
import pandas as pd
import streamlit as st

from src.config import PROJECT_ROOT, TARGET_LONG_SIDE
from src.pipeline import read_batch_image

LABEL_DIR = PROJECT_ROOT / "labels"
CHOICES = (
    ("Tốt", "Nguyên, màu bình thường"),
    ("Vỡ", "Gãy: một đầu bị cắt phẳng hoặc ngắn hẳn, dù màu gì"),
    ("Kém", "Nguyên, hơi vàng hoặc hơi sẫm"),
    ("Tệ", "Nguyên, vàng đậm, sẫm hoặc hỏng nặng"),
    ("Tạp chất", "Không phải gạo: hạt cỏ, sạn, vụn"),
    ("Lỗi tách", "Nhiều hạt dính nhau, hoặc khung không có hạt"),
    ("Không rõ", "Nhìn không ra, bỏ qua khi chấm"),
)

st.set_page_config(page_title="Gán nhãn hạt gạo", page_icon="🏷️", layout="wide")
st.title("🏷️ Gán nhãn hạt gạo")

if not (LABEL_DIR / "samples.csv").exists():
    st.error("Chưa có danh sách hạt. Chạy `python make_label_samples.py` trước.")
    st.stop()


@st.cache_data(max_entries=3, show_spinner="Đang đọc ảnh...")
def load(name: str) -> np.ndarray:
    return cv2.cvtColor(read_batch_image(name), cv2.COLOR_BGR2RGB)


def crop(img: np.ndarray, row, margin: float, width: int, box: bool) -> np.ndarray:
    scale = max(img.shape[:2]) / TARGET_LONG_SIDE
    cx, cy = (row.bbox_x + row.bbox_w / 2) * scale, (row.bbox_y + row.bbox_h / 2) * scale
    half = int(max(row.bbox_w, row.bbox_h) * scale / 2 + margin * scale)
    padded = cv2.copyMakeBorder(img[max(0, int(cy) - half):int(cy) + half, max(0, int(cx) - half):int(cx) + half],
                                max(0, half - int(cy)), 0, max(0, half - int(cx)), 0, cv2.BORDER_CONSTANT)
    zoom = width / (2 * half)
    out = cv2.resize(padded, None, fx=zoom, fy=zoom, interpolation=cv2.INTER_CUBIC)
    if box:
        w, h = (row.bbox_w / 2 + 4) * scale * zoom, (row.bbox_h / 2 + 4) * scale * zoom
        cv2.rectangle(out, (int(width / 2 - w), int(width / 2 - h)), (int(width / 2 + w), int(width / 2 + h)), (255, 220, 0), 2)
    return out


name = st.sidebar.text_input("Tên người gán (không dấu, viết liền)").strip()
people = st.sidebar.number_input("Số người cùng gán", 1, 10, 1)
turn = st.sidebar.number_input("Bạn là người thứ", 1, int(people), 1)
if not re.fullmatch(r"[A-Za-z0-9_-]{1,30}", name):
    st.info("Nhập tên ở thanh bên trái để bắt đầu.")
    st.stop()

samples = pd.read_csv(LABEL_DIR / "samples.csv", encoding="utf-8-sig")
mine = samples[(samples.sample_id - 1) % int(people) == int(turn) - 1]
path = LABEL_DIR / f"labels_{name}.csv"
done = pd.read_csv(path, encoding="utf-8-sig") if path.exists() else pd.DataFrame(columns=["sample_id", "label"])


def save(sample_id: int, label: str) -> None:
    row = pd.DataFrame([{"sample_id": sample_id, "label": label}])
    pd.concat([done, row], ignore_index=True).to_csv(path, index=False, encoding="utf-8-sig")


def undo() -> None:
    done.iloc[:-1].to_csv(path, index=False, encoding="utf-8-sig")


todo = mine[~mine.sample_id.isin(done.sample_id)]
finished = len(mine) - len(todo)
st.progress(finished / max(1, len(mine)), f"Đã gán {finished}/{len(mine)} hạt")
st.sidebar.button("↩ Sửa hạt vừa gán", on_click=undo, disabled=done.empty)
if todo.empty:
    st.success(f"Xong phần của bạn! Nhãn nằm ở `labels/{path.name}`. Chấm điểm: `python evaluate_labels.py`")
    st.stop()

row = todo.iloc[0]
img = load(row.image)
left, right = st.columns(2)
left.image(crop(img, row, 12, 480, False), caption="Hạt cần gán")
right.image(crop(img, row, 130, 480, True), caption="Các hạt xung quanh, để so chiều dài và màu")

has_shortcut = "shortcut" in inspect.signature(st.button).parameters
for i, (col, (label, note)) in enumerate(zip(st.columns(len(CHOICES)), CHOICES), 1):
    extra = {"shortcut": str(i)} if has_shortcut else {}
    col.button(label, key=f"b{i}", on_click=save, args=(int(row.sample_id), label), **extra)
    col.caption(note)
