"""
Chọn ngẫu nhiên các hạt để gán nhãn tay, ghi ra labels/samples.csv. Chỉ cần chạy một lần.
  python make_label_samples.py

Nhãn hiếm được lấy nhiều hơn tỷ lệ thật; cột weight dùng để bù lại khi chấm điểm.
"""
import hashlib
import sys
from concurrent.futures import ProcessPoolExecutor

import pandas as pd

from src.config import BATCH_RICE_DIR, PROJECT_ROOT, SUPPORTED_EXTS
from src.pipeline import analyze_image, read_batch_image

SAMPLES = PROJECT_ROOT / "labels" / "samples.csv"
PER_LABEL = {"Tốt": 100, "Vỡ": 100, "Kém": 40, "Tệ": 40, "Tạp chất": 40}


def objects_in(name: str) -> list[dict]:
    keys = ("centroid_x", "centroid_y", "bbox_x", "bbox_y", "bbox_w", "bbox_h")
    return [{"image": name, **{k: g[k] for k in keys}, "stratum": g["quality_label"]} for g in analyze_image(read_batch_image(name))]


def main() -> None:
    if SAMPLES.exists():
        sys.exit(f"{SAMPLES} đã có. Tạo lại sẽ làm nhãn đã gán không còn khớp nên dừng ở đây.")
    names, seen = [], set()
    for path in sorted(BATCH_RICE_DIR.iterdir()):
        if path.suffix.lower() in SUPPORTED_EXTS:
            digest = hashlib.md5(path.read_bytes()).hexdigest()
            if digest not in seen:  # bỏ ảnh trùng
                seen.add(digest)
                names.append(path.name)
    with ProcessPoolExecutor(3) as ex:
        df = pd.DataFrame([row for rows in ex.map(objects_in, names) for row in rows])
    parts = []
    for label, limit in PER_LABEL.items():
        group = df[df.stratum == label]
        if len(group):
            picked = group.sample(min(limit, len(group)), random_state=0)
            parts.append(picked.assign(weight=len(group) / len(picked)))
    # Trộn trước rồi mới xếp theo ảnh, để thứ tự trong ảnh không để lộ nhãn máy.
    out = pd.concat(parts).sample(frac=1, random_state=1).sort_values("image", kind="stable").reset_index(drop=True)
    out.insert(0, "sample_id", range(1, len(out) + 1))
    SAMPLES.parent.mkdir(exist_ok=True)
    out.to_csv(SAMPLES, index=False, encoding="utf-8-sig")
    print(f"Đã chọn {len(out)} hạt từ {len(names)} ảnh:", out.stratum.value_counts().to_dict())


if __name__ == "__main__":
    main()
