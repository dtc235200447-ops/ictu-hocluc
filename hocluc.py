from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
DATA_FILE = ROOT / "data" / "students.csv"
MODEL_FILE = ROOT / "models" / "hocluc.joblib"
RESULTS_DIR = ROOT / "ket_qua"
RESULTS_FILE = RESULTS_DIR / "danh_gia.json"

LABELS = ("Giỏi", "Khá", "Trung bình", "Yếu")
FEATURES = {
    "ChuyenCan": ("Điểm chuyên cần trực tuyến", 10),
    "KiemTra": ("Điểm kiểm tra trung bình", 10),
    "BaiTap": ("Điểm bài tập trung bình", 10),
    "HoatDongLMS": ("Tổng số lượt tương tác LMS", None),
}


def classify_score(score):
    if score >= 8.5:
        return "Giỏi"
    if score >= 7.0:
        return "Khá"
    if score >= 5.5:
        return "Trung bình"
    return "Yếu"


def learning_features(data):
    missing = [column for column in FEATURES if column not in data]
    if missing:
        raise ValueError(f"Thiếu cột: {', '.join(missing)}.")
    if data.empty:
        raise ValueError("Dữ liệu cần ít nhất một dòng.")

    scores = data[list(FEATURES)].apply(pd.to_numeric, errors="coerce")
    for column, (label, maximum) in FEATURES.items():
        if maximum is None:
            if not (np.isfinite(scores[column]) & scores[column].ge(0)).all():
                raise ValueError(f"{label} phải là số hữu hạn không âm.")
        elif not scores[column].between(0, maximum).all():
            raise ValueError(f"{label} phải là số trong khoảng 0–{maximum}.")
    activity = scores["HoatDongLMS"]
    if not activity.mod(1).eq(0).all():
        raise ValueError("Số hoạt động LMS phải là số nguyên.")
    return scores
