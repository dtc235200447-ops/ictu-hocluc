import argparse
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import joblib
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    ConfusionMatrixDisplay, accuracy_score, classification_report, confusion_matrix, f1_score, make_scorer,
)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from hocluc import (
    DATA_FILE, FEATURES, LABELS, MODEL_FILE, RESULTS_DIR, RESULTS_FILE, learning_features,
)


SEED = 42
N_SPLITS = 5
TEST_SIZE = 0.2
F1_MACRO = make_scorer(f1_score, average="macro", labels=LABELS, pos_label=None, zero_division=0)


def estimators():
    log_lms = ColumnTransformer(
        [("log_lms", FunctionTransformer(np.log1p), ["HoatDongLMS"])],
        remainder="passthrough",
    )
    return {
        "KNN": make_pipeline(clone(log_lms), StandardScaler(), KNeighborsClassifier(n_neighbors=15)),
        "SVM": make_pipeline(clone(log_lms), StandardScaler(), SVC(kernel="rbf")),
        "Decision Tree": DecisionTreeClassifier(max_depth=5, random_state=SEED),
        "Random Forest": RandomForestClassifier(n_estimators=150, max_depth=7, random_state=SEED),
        "Naive Bayes": make_pipeline(clone(log_lms), GaussianNB()),
    }


def macro_f1(y_true, y_pred):
    return float(f1_score(y_true, y_pred, average="macro", labels=LABELS, zero_division=0))


def compare_models(models, x_train, y_train):
    splitter = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
    folds = list(splitter.split(x_train, y_train))
    rows = []
    fold_rows = []
    matrices = {}

    for name, model in models.items():
        model_folds = []
        out_of_fold = np.empty(len(y_train), dtype=object)
        for fold, (fit_rows, validation_rows) in enumerate(folds, start=1):
            trained = clone(model).fit(x_train.iloc[fit_rows], y_train.iloc[fit_rows])
            actual = y_train.iloc[validation_rows]
            predicted = trained.predict(x_train.iloc[validation_rows])
            out_of_fold[validation_rows] = predicted
            model_folds.append({
                "Model": name, "Fold": fold,
                "Accuracy": float(accuracy_score(actual, predicted)),
                "F1_macro": macro_f1(actual, predicted),
            })
        matrices[name] = confusion_matrix(y_train, out_of_fold, labels=LABELS).tolist()

        accuracy = np.array([row["Accuracy"] for row in model_folds])
        f1 = np.array([row["F1_macro"] for row in model_folds])
        rows.append({
            "Model": name,
            "Accuracy_mean": float(accuracy.mean()),
            "Accuracy_std": float(accuracy.std()),
            "F1_macro_mean": float(f1.mean()),
            "F1_macro_std": float(f1.std()),
        })
        fold_rows.extend(model_folds)

    rows.sort(key=lambda row: (-row["F1_macro_mean"], -row["Accuracy_mean"]))
    return rows, fold_rows, matrices


def evaluate_model(model, x_test, y_test):
    predictions = model.predict(x_test)
    matrix = confusion_matrix(y_test, predictions, labels=LABELS)
    per_class = classification_report(y_test, predictions, labels=LABELS, output_dict=True, zero_division=0)
    metrics = [
        {
            "HocLuc": label,
            "Precision": per_class[label]["precision"],
            "Recall": per_class[label]["recall"],
            "F1": per_class[label]["f1-score"],
            "So_mau": int(per_class[label]["support"]),
        }
        for label in LABELS
    ]
    mistakes = sorted(
        (
            {"Thuc_te": actual, "Du_doan": predicted, "So_mau": int(matrix[i, j])}
            for i, actual in enumerate(LABELS)
            for j, predicted in enumerate(LABELS)
            if i != j and matrix[i, j]
        ),
        key=lambda row: -row["So_mau"],
    )

    importance = permutation_importance(
        model, x_test, y_test, scoring=F1_MACRO, n_repeats=30, random_state=SEED,
    )
    ranking = [
        {
            "Dac_trung": feature,
            "Giam_F1_macro": float(mean),
            "Do_lech_chuan": float(std),
        }
        for feature, mean, std in zip(FEATURES, importance.importances_mean, importance.importances_std)
    ]
    ranking.sort(key=lambda row: -row["Giam_F1_macro"])

    return {
        "accuracy": float(accuracy_score(y_test, predictions)),
        "f1_macro": macro_f1(y_test, predictions),
        "confusion_matrix": matrix.tolist(),
        "class_metrics": metrics,
        "confusions": mistakes,
        "feature_importance": ranking,
    }


def save_results(result, fold_rows):
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_FILE.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    matrix = pd.DataFrame(result["confusion_matrix"], index=LABELS, columns=LABELS)
    matrix.to_csv(RESULTS_DIR / "ma_tran_nham_lan.csv", index_label="Thuc_te", encoding="utf-8-sig")

    figure = Figure(figsize=(6.8, 5.5), layout="constrained")
    ax = figure.subplots()
    ConfusionMatrixDisplay(matrix.to_numpy(), display_labels=LABELS).plot(ax=ax, cmap="Blues", colorbar=False)
    ax.set(
        title=f"{result['best_model']} · Tập kiểm tra ({result['test_count']} mẫu)",
        xlabel="Nhãn dự đoán", ylabel="Nhãn thực tế",
    )
    figure.savefig(RESULTS_DIR / "ma_tran_nham_lan.png", dpi=180)

    oof_cells = [
        {"Model": name, "Thuc_te": actual, "Du_doan": predicted, "So_mau": matrix[i][j]}
        for name, matrix in result["cv_confusion_matrices"].items()
        for i, actual in enumerate(LABELS)
        for j, predicted in enumerate(LABELS)
    ]
    tables = {
        "ma_tran_nham_lan_cv": oof_cells,
        "so_sanh_mo_hinh": result["comparison"],
        "ket_qua_tung_fold": fold_rows,
        "chi_so_tung_lop": result["class_metrics"],
        "phan_tich_nham_lan": result["confusions"],
        "do_quan_trong_dac_trung": result["feature_importance"],
    }
    for name, rows in tables.items():
        columns = ["Thuc_te", "Du_doan", "So_mau"] if name == "phan_tich_nham_lan" else None
        pd.DataFrame(rows, columns=columns).to_csv(
            RESULTS_DIR / f"{name}.csv", index=False, encoding="utf-8-sig", float_format="%.6f",
        )


def train(data_path=None):
    data = pd.read_csv(data_path or DATA_FILE)
    features = learning_features(data)
    if "HocLuc" not in data:
        raise ValueError("Cần cột HocLuc với nhãn Giỏi, Khá, Trung bình hoặc Yếu.")
    labels = data["HocLuc"].astype("string").str.strip()
    if not labels.isin(LABELS).all():
        raise ValueError("Cột HocLuc chỉ chấp nhận các nhãn Giỏi, Khá, Trung bình và Yếu.")
    counts = labels.value_counts().reindex(LABELS, fill_value=0)
    if counts.min() < 7:
        raise ValueError("Mỗi lớp cần ít nhất 7 mẫu để chia 80/20 và kiểm định chéo 5 fold.")

    x_train, x_test, y_train, y_test = train_test_split(
        features, labels, test_size=TEST_SIZE, random_state=SEED, stratify=labels,
    )
    if y_train.value_counts().reindex(LABELS, fill_value=0).min() < N_SPLITS:
        raise ValueError("Tập huấn luyện sau khi chia cần ít nhất 5 mẫu cho mỗi lớp.")
    if y_test.nunique() != len(LABELS):
        raise ValueError("Tập kiểm tra sau khi chia cần có đủ cả 4 lớp.")

    models = estimators()
    comparison, fold_rows, matrices = compare_models(models, x_train, y_train)
    best_name = comparison[0]["Model"]
    heldout_model = clone(models[best_name]).fit(x_train, y_train)
    result = evaluate_model(heldout_model, x_test, y_test)
    majority = DummyClassifier(strategy="most_frequent").fit(x_train, y_train).predict(x_test)
    result.update({
        "dataset": "csv" if data_path else "oulad",
        "seed": SEED,
        "cv_confusion_matrices": matrices,
        "majority_baseline": {
            "accuracy": float(accuracy_score(y_test, majority)),
            "f1_macro": macro_f1(y_test, majority),
        },
        "sample_count": len(data),
        "training_count": len(y_train),
        "test_count": len(y_test),
        "label_counts": {label: int(counts[label]) for label in LABELS},
        "n_splits": N_SPLITS,
        "best_model": best_name,
        "comparison": comparison,
    })

    # Sau khi đo trên tập giữ lại, huấn luyện lại trên toàn bộ dữ liệu để dùng trong ứng dụng.
    final_model = clone(models[best_name]).fit(features, labels)
    MODEL_FILE.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=MODEL_FILE.parent, delete=False) as pending_file:
        pending = Path(pending_file.name)
    try:
        joblib.dump({"model": final_model, "evaluation": result}, pending, compress=3)
        save_results(result, fold_rows)
        pending.replace(MODEL_FILE)
    finally:
        pending.unlink(missing_ok=True)
    return result


def main():
    parser = argparse.ArgumentParser(description="Huấn luyện và đánh giá mô hình phân loại học lực.")
    parser.add_argument("--data", type=Path, help="CSV có 4 đặc trưng và cột HocLuc.")
    args = parser.parse_args()
    try:
        result = train(args.data)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"Lỗi: {exc}\n")

    print(pd.DataFrame(result["comparison"]).to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print(f"\nMô hình được chọn: {result['best_model']}")
    print(f"Tập kiểm tra ({result['test_count']} mẫu): Accuracy = {result['accuracy']:.4f}, "
          f"F1 macro = {result['f1_macro']:.4f}")
    print("Kết quả được lưu trong ket_qua/.")


if __name__ == "__main__":
    main()
