import joblib
import pandas as pd
import streamlit as st

from hocluc import FEATURES, LABELS, MODEL_FILE, learning_features


@st.cache_resource
def load_experiment(version):
    return joblib.load(MODEL_FILE)


def show_prediction(model, dataset):
    st.subheader("Dự báo học lực từ dữ liệu quá trình")
    if dataset == "oulad":
        st.caption(
            "Nhập dữ liệu của 18 tuần đầu. Điểm chuyên cần trực tuyến bằng 10 × số ngày "
            "có tương tác LMS / 126."
        )
    defaults = {"ChuyenCan": 3.33, "KiemTra": 8.65, "BaiTap": 8.70, "HoatDongLMS": 718}
    with st.form("learning_prediction"):
        columns = st.columns(2)
        inputs = {}
        for index, (key, (label, maximum)) in enumerate(FEATURES.items()):
            is_count = key == "HoatDongLMS"
            with columns[index % len(columns)]:
                inputs[key] = st.number_input(
                    label,
                    min_value=0 if is_count else 0.0,
                    max_value=maximum if is_count else float(maximum),
                    value=defaults[key],
                    step=1 if is_count else 0.1,
                )
        submitted = st.form_submit_button("Dự báo học lực", type="primary")

    if submitted:
        prediction = model.predict(learning_features(pd.DataFrame([inputs])))[0]
        st.success(f"Học lực học phần dự báo: **{prediction}**")


def show_matrix(values):
    matrix = pd.DataFrame(values, index=LABELS, columns=LABELS)
    st.caption("Hàng là nhãn thực tế. Cột là nhãn dự đoán.")
    st.dataframe(matrix.rename_axis("Thực tế"), width="stretch")


def show_evaluation(result):
    st.subheader("So sánh năm thuật toán")
    counts = result["label_counts"]
    st.caption("Phân bố nhãn: " + " · ".join(f"{label} {counts[label]}" for label in LABELS))
    st.write(
        f"{result['training_count']} mẫu được dùng cho Stratified {result['n_splits']}-Fold. "
        f"{result['test_count']} mẫu được giữ riêng để đánh giá mô hình có F1 macro trung bình cao nhất."
    )

    comparison = pd.DataFrame(result["comparison"]).rename(columns={
        "Model": "Thuật toán",
        "Accuracy_mean": "Accuracy TB",
        "Accuracy_std": "ĐLC Accuracy",
        "F1_macro_mean": "F1 macro TB",
        "F1_macro_std": "ĐLC F1 macro",
    })
    st.dataframe(comparison.round(4), hide_index=True)
    st.caption("ĐLC là độ lệch chuẩn của điểm số qua 5 fold.")
    with st.expander("Ma trận nhầm lẫn qua 5 fold cho từng thuật toán"):
        matrices = result["cv_confusion_matrices"]
        name = st.selectbox("Thuật toán", [row["Model"] for row in result["comparison"]])
        show_matrix(matrices[name])
        st.caption("Mỗi sinh viên được dự đoán một lần ở fold mà mẫu đó được giữ lại để kiểm định.")

    st.subheader(f"Tập kiểm tra giữ riêng · {result['best_model']}")
    first, second = st.columns(2)
    first.metric("Accuracy", f"{result['accuracy']:.2%}")
    second.metric("F1 macro", f"{result['f1_macro']:.4f}")

    baseline = result["majority_baseline"]
    st.caption(
        f"Mốc so sánh luôn dự đoán lớp đông nhất trong tập huấn luyện đạt "
        f"Accuracy {baseline['accuracy']:.2%} và F1 macro {baseline['f1_macro']:.4f}."
    )

    st.markdown("**Ma trận nhầm lẫn trên tập kiểm tra**")
    show_matrix(result["confusion_matrix"])

    class_metrics = pd.DataFrame(result["class_metrics"]).rename(columns={
        "HocLuc": "Học lực", "So_mau": "Số mẫu",
    })
    st.dataframe(class_metrics.round(4), hide_index=True)
    if result["confusions"]:
        least_recalled = min(result["class_metrics"], key=lambda row: row["Recall"])
        worst_count = result["confusions"][0]["So_mau"]
        common = ", ".join(
            f"{row['Thuc_te']} → {row['Du_doan']}"
            for row in result["confusions"] if row["So_mau"] == worst_count
        )
        st.write(
            f"Nhóm có Recall thấp nhất là **{least_recalled['HocLuc']}** "
            f"({least_recalled['Recall']:.2%}). Nhầm nhiều nhất ở **{common}** "
            f"({worst_count} mẫu mỗi chiều)."
        )
        st.dataframe(pd.DataFrame(result["confusions"]).rename(columns={
            "Thuc_te": "Thực tế", "Du_doan": "Dự đoán", "So_mau": "Số mẫu",
        }), hide_index=True)

    st.markdown("**Độ quan trọng của đặc trưng**")
    importance = pd.DataFrame(result["feature_importance"])
    importance["Dac_trung"] = importance["Dac_trung"].map(
        {key: label for key, (label, _) in FEATURES.items()}
    )
    st.dataframe(importance.rename(columns={
        "Dac_trung": "Đặc trưng",
        "Giam_F1_macro": "Mức giảm F1 macro",
        "Do_lech_chuan": "Độ lệch chuẩn",
    }).round(4), hide_index=True)
    st.caption("Mỗi đặc trưng được xáo trộn 30 lần trên tập kiểm tra để đo mức giảm F1 macro.")


def show_research():
    if not MODEL_FILE.is_file():
        st.info("Chạy lệnh python main.py trong Terminal để tạo mô hình và kết quả đánh giá.")
        return

    experiment = load_experiment(MODEL_FILE.stat().st_mtime_ns)
    result = experiment["evaluation"]
    if result["dataset"] == "oulad":
        st.caption(
            f"Nguồn dữ liệu: {result['sample_count']} sinh viên học phần CCC, kỳ 2014J "
            "của Open University."
        )
        with st.expander("Cách gán nhãn học lực"):
            st.write(
                "Bốn nhãn dựa trên điểm thi cuối kỳ thang 10. Giỏi từ 8,5. Khá từ 7,0 đến "
                "dưới 8,5. Trung bình từ 5,5 đến dưới 7,0. Yếu dưới 5,5."
            )
    prediction_tab, evaluation_tab = st.tabs(["Dự báo", "Kết quả thực nghiệm"])
    with prediction_tab:
        show_prediction(experiment["model"], result["dataset"])
    with evaluation_tab:
        show_evaluation(result)
