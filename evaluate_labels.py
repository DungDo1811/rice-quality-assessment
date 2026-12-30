"""
Chấm điểm code hiện tại bằng nhãn gán tay trong labels/labels_*.csv.
  python evaluate_labels.py            (khi mỗi hạt chỉ có một người gán)
  python evaluate_labels.py tuan huy   (chỉ chấm theo nhãn của tuan và huy)
Kết quả in ra màn hình và lưu ở labels/evaluation.txt.
"""
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from src.config import PROJECT_ROOT, QUALITY_LABELS
from src.pipeline import analyze_image, read_batch_image

LABEL_DIR = PROJECT_ROOT / "labels"
CLASSES = QUALITY_LABELS[:5]
MISSED = "Không tìm thấy"


def predictions_in(name: str) -> list[tuple[float, float, str]]:
    return [(g["centroid_x"], g["centroid_y"], g["quality_label"]) for g in analyze_image(read_batch_image(name))]


def score(df: pd.DataFrame) -> str:
    """df cần các cột label, pred, weight. Số có trọng số ước lượng cho toàn bộ các hạt máy tách được."""
    ok = df.label == df.pred
    rows = []
    for c in CLASSES:
        truth, pred = df.label == c, df.pred == c
        tp = df.weight[truth & pred].sum()
        rows.append({"nhãn": c, "số hạt thật": int(truth.sum()),
                     "precision": tp / df.weight[pred].sum() if pred.any() else np.nan,
                     "recall": tp / df.weight[truth].sum() if truth.any() else np.nan})
    table = pd.DataFrame(rows)
    matrix = pd.crosstab(df.label, df.pred).reindex(index=CLASSES, fill_value=0)
    matrix = matrix[[c for c in (*QUALITY_LABELS, MISSED) if c in matrix]]
    return (f"Số hạt được chấm: {len(df)}\n"
            f"Accuracy (có trọng số): {np.average(ok, weights=df.weight):.1%}\n"
            f"Recall trung bình các nhãn: {table.recall.mean():.1%}\n\n"
            f"{table.round(3).to_string(index=False)}\n\nBảng nhầm lẫn (hàng: nhãn người gán, cột: máy, số hạt chưa nhân trọng số)\n{matrix.to_string()}\n")


def main() -> None:
    files = sorted(LABEL_DIR.glob("labels_*.csv"))
    if not files:
        sys.exit("Chưa có file nhãn. Chạy: python -m streamlit run label_app.py")
    everyone = [f.stem.removeprefix("labels_") for f in files]
    chosen = sys.argv[1:]
    if set(chosen) - set(everyone):
        sys.exit(f"Không có nhãn của {set(chosen) - set(everyone)}. Hiện có: {everyone}")
    labels = pd.concat([pd.read_csv(f, encoding="utf-8-sig").assign(annotator=n) for f, n in zip(files, everyone)], ignore_index=True)
    shared = labels.groupby("sample_id").label.agg(["size", "nunique"]).query("size > 1")
    text = f"Chấm theo nhãn của: {', '.join(chosen or everyone)}\n"
    if len(shared):
        text += f"Hạt có từ 2 người gán: {len(shared)}, giống nhau {np.mean(shared['nunique'] == 1):.1%}\n"
    if chosen:
        labels = labels[labels.annotator.isin(chosen)]
    if labels.sample_id.duplicated().any():
        sys.exit(text + "Có hạt được nhiều người gán. Hãy ghi rõ chấm theo ai: python evaluate_labels.py <tên>")
    df = pd.read_csv(LABEL_DIR / "samples.csv", encoding="utf-8-sig").merge(labels, on="sample_id")

    names = sorted(df.image.unique())
    with ProcessPoolExecutor(3) as ex:
        found = dict(zip(names, ex.map(predictions_in, names)))
    preds = []
    for r in df.itertuples():
        near = min(found[r.image], key=lambda g: np.hypot(g[0] - r.centroid_x, g[1] - r.centroid_y), default=None)
        hit = near and np.hypot(near[0] - r.centroid_x, near[1] - r.centroid_y) <= 8
        preds.append(near[2] if hit else MISSED)
    df["pred"] = preds

    bad = df.label == "Lỗi tách"
    text += f"Lỗi tách hạt (có trọng số): {np.average(bad, weights=df.weight):.1%}; không rõ: {(df.label == 'Không rõ').sum()} hạt\n"
    df = df[df.label.isin(CLASSES)]
    text += score(df) if len(df) else "Chưa có hạt nào được gán một trong 5 nhãn.\n"
    text += "\nLưu ý: chỉ chấm trên các hạt máy tách được, chưa tính hạt bị bỏ sót.\n"
    print(text)
    (LABEL_DIR / "evaluation.txt").write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
