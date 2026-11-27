import argparse
import hashlib
import json
from pathlib import Path
from zipfile import BadZipFile, ZipFile

import pandas as pd

from hocluc import DATA_FILE, FEATURES, classify_score, learning_features


MODULE = "CCC"
PRESENTATION = "2014J"
OBSERVATION_DAYS = 126
SOURCE_URL = "https://archive.ics.uci.edu/static/public/349/open+university+learning+analytics+dataset.zip"
SOURCE_DOI = "https://doi.org/10.24432/C5KK69"
SOURCE_FILE = DATA_FILE.with_name("nguon_oulad.json")


def module_filter(data):
    return data["code_module"].eq(MODULE) & data["code_presentation"].eq(PRESENTATION)


def activity_by_student(archive, student_ids):
    groups = []
    with archive.open("studentVle.csv") as source:
        for chunk in pd.read_csv(
            source, chunksize=500_000,
            usecols=["code_module", "code_presentation", "id_student", "date", "sum_click"],
        ):
            window = chunk.loc[
                module_filter(chunk)
                & chunk["id_student"].isin(student_ids)
                & chunk["date"].between(0, OBSERVATION_DAYS - 1)
                & chunk["sum_click"].gt(0),
                ["id_student", "date", "sum_click"],
            ]
            if not window.empty:
                groups.append(window.groupby(["id_student", "date"])["sum_click"].sum())

    if not groups:
        raise ValueError("Không có dữ liệu LMS trong cửa sổ quan sát của học phần.")
    day_totals = pd.concat(groups).groupby(level=["id_student", "date"]).sum()
    return day_totals.groupby(level="id_student").agg(active_days="size", HoatDongLMS="sum")


def build_dataset(raw_zip):
    with ZipFile(raw_zip) as archive:
        assessments = pd.read_csv(archive.open("assessments.csv"), na_values="?")
        cohort = pd.read_csv(
            archive.open("studentInfo.csv"), usecols=["code_module", "code_presentation", "id_student"],
        )
        cohort = cohort.loc[module_filter(cohort), "id_student"]
        if cohort.empty or cohort.duplicated().any():
            raise ValueError("Không tìm thấy khóa học hoặc danh sách sinh viên có mã trùng.")

        schedule = assessments.loc[module_filter(assessments)]
        scores = pd.read_csv(archive.open("studentAssessment.csv"), na_values="?").merge(
            schedule[["id_assessment", "assessment_type", "date"]],
            on="id_assessment", validate="many_to_one",
        )
        scores = scores.loc[
            scores["id_student"].isin(cohort) & scores["is_banked"].eq(0) & scores["score"].between(0, 100)
        ]
        if scores.duplicated(["id_student", "id_assessment"]).any():
            raise ValueError("Có nhiều điểm cho cùng một bài làm của một sinh viên.")

        exams = scores.loc[
            scores["assessment_type"].eq("Exam") & scores["date_submitted"].ge(OBSERVATION_DAYS),
            ["id_student", "score"],
        ].set_index("id_student", verify_integrity=True)
        if exams.empty:
            raise ValueError("Không có điểm thi kết thúc sau cửa sổ quan sát.")

        early_schedule = schedule.loc[
            schedule["assessment_type"].isin(["TMA", "CMA"]) & schedule["date"].between(0, OBSERVATION_DAYS - 1)
        ]
        expected = early_schedule.groupby("assessment_type").size()
        if expected.to_dict() != {"CMA": 2, "TMA": 2}:
            raise ValueError("Lịch học phần cần có đúng 2 bài CMA và 2 bài TMA trong cửa sổ quan sát.")
        early = scores.loc[
            scores["id_assessment"].isin(early_schedule["id_assessment"])
            & scores["date_submitted"].between(0, OBSERVATION_DAYS - 1)
        ]
        early_counts = early.groupby(["id_student", "assessment_type"]).size().unstack(fill_value=0)
        complete = early_counts.reindex(columns=expected.index, fill_value=0).eq(expected).all(axis=1)
        early_means = early.pivot_table(index="id_student", columns="assessment_type", values="score")
        early_means = early_means.loc[complete].rename(columns={"CMA": "KiemTra", "TMA": "BaiTap"}) / 10

        data = exams.rename(columns={"score": "DiemThiCuoiKy"}).join(early_means, how="inner")
        activity = activity_by_student(archive, data.index)

    data = data.join(activity, how="left")
    data["ChuyenCan"] = (10 * data["active_days"].fillna(0) / OBSERVATION_DAYS).round(2)
    data["HoatDongLMS"] = data["HoatDongLMS"].fillna(0).astype(int)
    data["DiemThiCuoiKy"] = (data["DiemThiCuoiKy"] / 10).round(2)
    data["HocLuc"] = data["DiemThiCuoiKy"].map(classify_score)
    output = data.sort_index()[[*FEATURES, "DiemThiCuoiKy", "HocLuc"]].reset_index(drop=True)
    learning_features(output)

    with raw_zip.open("rb") as source:
        source_sha256 = hashlib.file_digest(source, "sha256").hexdigest()
    metadata = {
        "dataset": "oulad",
        "source": SOURCE_URL,
        "doi": SOURCE_DOI,
        "license": "CC BY 4.0",
        "source_sha256": source_sha256,
        "module": MODULE,
        "presentation": PRESENTATION,
        "observation_days": OBSERVATION_DAYS,
        "registered_students": len(cohort),
        "valid_final_exams": len(exams),
        "complete_early_scores_and_final_exam": len(output),
        "students_without_lms_clicks": int(output["HoatDongLMS"].eq(0).sum()),
        "label_counts": {label: int(count) for label, count in output["HocLuc"].value_counts().items()},
    }
    return output, metadata


def main():
    parser = argparse.ArgumentParser(description="Dựng bộ dữ liệu học lực từ ZIP gốc của OULAD.")
    parser.add_argument("archive", type=Path, help="Tệp ZIP tải từ UCI Machine Learning Repository.")
    args = parser.parse_args()
    try:
        data, metadata = build_dataset(args.archive)
        DATA_FILE.parent.mkdir(parents=True, exist_ok=True)
        data.to_csv(DATA_FILE, index=False, encoding="utf-8-sig")
        SOURCE_FILE.write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    except (BadZipFile, KeyError, OSError, ValueError) as exc:
        parser.exit(1, f"Lỗi: {exc}\n")
    print(f"Đã dựng {len(data)} dòng. Phân bố: {metadata['label_counts']}.")


if __name__ == "__main__":
    main()
