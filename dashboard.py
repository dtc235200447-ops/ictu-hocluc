from pathlib import Path
import hashlib
import hmac
import json
import re
import secrets
import sqlite3
import sys
from getpass import getpass
from html import escape
from io import BytesIO
from tempfile import NamedTemporaryFile
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import altair as alt
import joblib
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, make_scorer, classification_report
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

import database as db

ROOT = Path(__file__).resolve().parent
OLD_DB = Path(db.DB_NAME)
LOCAL_DB = ROOT / "ictu_dashboard.db"
MODEL = ROOT / "models" / "ictu_grades.joblib"
LABELS = ["Giỏi", "Khá", "Trung bình", "Yếu"]
FEATURES = {
    "TDL": "Điểm chuyên cần",
    "TBKT": "Kiểm tra kỹ năng",
    "TBTN1": "Điểm 15 phút",
    "THI": "Điểm thi KTHP",
}
WEIGHTS = np.array([0.05, 0.30, 0.15, 0.50])
MODEL_NAMES = ["KNN", "SVM", "Decision Tree", "Random Forest", "Naive Bayes"]
SEED = 42
CLOUDFLARE_MODEL = "@cf/meta/llama-3.3-70b-instruct-fp8-fast"


def connection():
    return sqlite3.connect(str(LOCAL_DB), timeout=30)


def init_database():
    if not LOCAL_DB.exists() and OLD_DB.is_file() and OLD_DB != LOCAL_DB:
        with sqlite3.connect(str(OLD_DB)) as old, connection() as new:
            old.backup(new)
    db.DB_NAME = str(LOCAL_DB)
    db.init_db()
    with connection() as con:
        con.execute("CREATE TABLE IF NOT EXISTS admin_account (username TEXT PRIMARY KEY, salt TEXT NOT NULL, digest TEXT NOT NULL)")
        con.execute("CREATE TABLE IF NOT EXISTS locked_students (mssv TEXT PRIMARY KEY)")


def password_digest(password, salt):
    return hashlib.pbkdf2_hmac("sha256", password.encode(), bytes.fromhex(salt), 600_000).hex()


def create_admin():
    with connection() as con:
        if con.execute("SELECT 1 FROM admin_account WHERE username='admin'").fetchone():
            print("Tài khoản admin đã tồn tại.")
            return
    password = getpass("Tạo mật khẩu admin (ít nhất 10 ký tự): ")
    if len(password) < 10 or password != getpass("Nhập lại mật khẩu admin: "):
        raise SystemExit("Mật khẩu chưa hợp lệ hoặc không trùng khớp. Chạy lại lệnh setup.")
    salt = secrets.token_hex(16)
    digest = password_digest(password, salt)
    with connection() as con:
        con.execute("INSERT OR IGNORE INTO admin_account VALUES (?, ?, ?)", ("admin", salt, digest))
    print("Đã tạo tài khoản admin.")


def verify_admin(password):
    with connection() as con:
        row = con.execute("SELECT salt, digest FROM admin_account WHERE username='admin'").fetchone()
    return bool(row and hmac.compare_digest(password_digest(password, row[0]), row[1]))


def is_locked(mssv):
    with connection() as con:
        return bool(con.execute("SELECT 1 FROM locked_students WHERE mssv=?", (mssv,)).fetchone())


def label_for_score(score):
    return LABELS[0] if score >= 8.5 else LABELS[1] if score >= 7 else LABELS[2] if score >= 5.5 else LABELS[3]


def course_score(data):
    return (data[list(FEATURES)].to_numpy() @ WEIGHTS).round(2)


def grade_info(score):
    if score >= 8.5:
        return 4.0, "A"
    if score >= 7:
        return 3.0, "B"
    if score >= 5.5:
        return 2.0, "C"
    if score >= 4:
        return 1.0, "D"
    return 0.0, "F"


def sample_data():
    rng = np.random.default_rng(SEED)
    level = rng.uniform(2, 10, 1000)
    values = (level[:, None] + rng.normal(0, 1.25, (1000, 4))).clip(0, 10).round(1)
    frame = pd.DataFrame(values, columns=list(FEATURES))
    frame.insert(0, "MSSV", [f"DEMO{i:04d}" for i in range(1, len(frame) + 1)])
    frame["HocLuc"] = [label_for_score(v) for v in course_score(frame)]
    return frame


def validate_data(frame, labeled=False):
    required = list(FEATURES) + (["HocLuc"] if labeled else [])
    if frame.empty or any(name not in frame.columns for name in required):
        raise ValueError("Cần dữ liệu có đủ cột: " + ", ".join(required))
    data = frame.copy()
    for name in FEATURES:
        data[name] = pd.to_numeric(data[name], errors="coerce")
        if not data[name].between(0, 10).all():
            raise ValueError(FEATURES[name] + " phải là số từ 0 đến 10.")
    if labeled:
        data["HocLuc"] = data["HocLuc"].astype("string").str.strip()
        if not data["HocLuc"].isin(LABELS).all():
            raise ValueError("HocLuc chỉ nhận Giỏi, Khá, Trung bình hoặc Yếu.")
        if "MSSV" in data:
            ids = data["MSSV"].astype("string").str.strip().str.upper()
            if ids.isna().any() or ids.eq("").any() or ids.duplicated().any():
                raise ValueError("Mỗi mã sinh viên cần có đúng một dòng.")
    return data


def estimators():
    return {
        "KNN": make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5)),
        "SVM": make_pipeline(StandardScaler(), SVC(kernel="rbf")),
        "Decision Tree": DecisionTreeClassifier(max_depth=5, random_state=SEED),
        "Random Forest": RandomForestClassifier(n_estimators=100, max_depth=7, random_state=SEED),
        "Naive Bayes": GaussianNB(),
    }


def macro(y, pred):
    return float(f1_score(y, pred, average="macro", labels=LABELS, zero_division=0))


def train_model(frame, folds, source):
    frame = validate_data(frame, labeled=True)
    x = frame[list(FEATURES)]
    y = frame["HocLuc"].astype(str)
    counts = y.value_counts().reindex(LABELS, fill_value=0)
    if counts.min() < max(folds + 2, 10):
        raise ValueError("Mỗi lớp cần ít nhất " + str(max(folds + 2, 10)) + " mẫu.")
    xtrain, xtest, ytrain, ytest = train_test_split(x, y, test_size=0.2, stratify=y, random_state=SEED)
    if ytrain.value_counts().reindex(LABELS, fill_value=0).min() < folds or ytest.nunique() != 4:
        raise ValueError("Bộ dữ liệu chưa đủ mẫu ở từng lớp cho số fold đã chọn.")
    splits = list(StratifiedKFold(n_splits=folds, shuffle=True, random_state=SEED).split(xtrain, ytrain))
    models = estimators()
    comparison, fold_results, matrices = [], [], {}
    for name, estimator in models.items():
        predicted = np.empty(len(ytrain), dtype=object)
        accuracies, f1s = [], []
        for idx, (a, b) in enumerate(splits, start=1):
            fitted = clone(estimator).fit(xtrain.iloc[a], ytrain.iloc[a])
            pred = fitted.predict(xtrain.iloc[b])
            predicted[b] = pred
            acc = accuracy_score(ytrain.iloc[b], pred)
            f1 = macro(ytrain.iloc[b], pred)
            accuracies.append(acc)
            f1s.append(f1)
            fold_results.append({"Thuật toán": name, "Fold": idx, "Accuracy": acc, "F1 macro": f1})
        matrices[name] = confusion_matrix(ytrain, predicted, labels=LABELS)
        comparison.append({"Thuật toán": name, "Accuracy": np.mean(accuracies), "F1 macro": np.mean(f1s), "ĐLC Accuracy": np.std(accuracies), "ĐLC F1": np.std(f1s)})
    comparison = pd.DataFrame(comparison).sort_values(["F1 macro", "Accuracy"], ascending=False).reset_index(drop=True)
    best = comparison.iloc[0]["Thuật toán"]
    heldout = clone(models[best]).fit(xtrain, ytrain)
    pred = heldout.predict(xtest)
    scorer = make_scorer(f1_score, average="macro", labels=LABELS, pos_label=None, zero_division=0)
    perm = permutation_importance(heldout, xtest, ytest, scoring=scorer, n_repeats=20, random_state=SEED)
    importance = pd.DataFrame({"Đặc trưng": list(FEATURES.values()), "Mức giảm F1 macro": perm.importances_mean, "Độ lệch chuẩn": perm.importances_std}).sort_values("Mức giảm F1 macro", ascending=False)
    final = clone(models[best]).fit(x, y)
    result = {
        "data": frame,
        "source": source,
        "folds": folds,
        "training": len(xtrain),
        "testing": len(xtest),
        "model": final,
        "best": best,
        "accuracy": accuracy_score(ytest, pred),
        "f1": macro(ytest, pred),
        "comparison": comparison,
        "fold_results": pd.DataFrame(fold_results),
        "cv_matrices": matrices,
        "matrix": confusion_matrix(ytest, pred, labels=LABELS),
        "report": classification_report(ytest, pred, labels=LABELS, output_dict=True, zero_division=0),
        "importance": importance,
    }
    MODEL.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=MODEL.parent, delete=False) as handle:
        pending = Path(handle.name)
    try:
        joblib.dump(result, pending, compress=3)
        pending.replace(MODEL)
    finally:
        pending.unlink(missing_ok=True)
    return result


def setup():
    init_database()
    create_admin()
    if not MODEL.exists():
        print("Đang huấn luyện 5 thuật toán trên bộ dữ liệu mô phỏng...")
        result = train_model(sample_data(), 5, "Dữ liệu mô phỏng theo quy tắc điểm")
        print("Mô hình được chọn:", result["best"])
    print("Thiết lập hoàn tất. Chạy streamlit run dashboard.py.")


def load_bundle():
    if MODEL.exists():
        return joblib.load(MODEL)
    return None


def css():
    st.markdown("""
    <style>
    :root {
      --ictu-ink:#102548; --ictu-navy:#0c2852; --ictu-line:#c7d8e9;
      --ictu-teal:#159f9a; --ictu-blue:#daeaff;
    }
    .stApp, [data-testid="stAppViewContainer"], [data-testid="stMain"] {
      background:linear-gradient(130deg,#eef6ff 0%,#dceafb 100%) !important;
      color:var(--ictu-ink) !important;
      font-family:"Segoe UI",Arial,sans-serif;
    }
    [data-testid="stHeader"] { background:transparent!important; }
    [data-testid="stAppDeployButton"], #MainMenu { display:none!important; }
    .block-container,[data-testid="stMainBlockContainer"] {
      max-width:1600px!important;
      padding:1.7rem 1.45rem 2rem!important;
    }
    [data-testid="stMainBlockContainer"] h1,
    [data-testid="stMainBlockContainer"] h2,
    [data-testid="stMainBlockContainer"] h3 {
      color:var(--ictu-ink)!important;letter-spacing:-.025em;
    }
    [data-testid="stMainBlockContainer"] h3 {
      font-size:1.3rem!important; font-weight:750!important;
      padding:.12rem 0 .45rem!important;
    }
    [data-testid="stMainBlockContainer"] [data-testid="stVerticalBlock"] { gap:.85rem; }
    [data-testid="stMainBlockContainer"] [data-testid="stHorizontalBlock"] { gap:.9rem; }
    [data-testid="stSidebar"] {
      background:linear-gradient(150deg,#0e2447 0%,#071637 96%)!important;
    }
    [data-testid="stSidebar"] [data-testid="stSidebarContent"] {
      padding:0!important;
    }
    [data-testid="stSidebar"] [data-testid="stSidebarUserContent"] {
      padding:9px 14px 25px!important;
    }
    [data-testid="stSidebar"] [data-testid="stSidebarHeader"] {
      padding:8px 12px!important;
    }
    [data-testid="stSidebar"] [data-testid="stVerticalBlock"] {gap:6px!important;}
    [data-testid="stSidebar"] h1,[data-testid="stSidebar"] h2,
    [data-testid="stSidebar"] h3,[data-testid="stSidebar"] p,
    [data-testid="stSidebar"] label,[data-testid="stSidebar"] span {
      color:#f5f8ff!important;
    }
    .ictu-brand {
      display:flex;align-items:center;justify-content:flex-start!important;gap:11px;
      padding:11px 10px 22px;color:white;font-size:17px;font-weight:750;line-height:1.25;text-align:left;
      border-bottom:1px solid rgba(207,226,247,.12);margin-bottom:8px;
    }
    .ictu-brand svg {flex-shrink:0;width:37px;height:37px;color:white;}
    .st-key-sidebar_nav [data-testid="stVerticalBlock"],
    .st-key-sidebar_logout [data-testid="stVerticalBlock"] {
      gap:5px!important;
    }
    .st-key-sidebar_nav [data-testid="stButton"],
    .st-key-sidebar_logout [data-testid="stButton"] {
      width:100%!important;
    }
    .st-key-sidebar_nav button,
    .st-key-sidebar_logout button {
      display:flex!important;flex-direction:row!important;
      justify-content:flex-start!important;align-items:center!important;
      width:100%!important;min-height:46px!important;gap:12px!important;
      padding:9px 12px!important;border-radius:8px!important;
      text-align:left!important;background:transparent!important;
      color:#edf5ff!important;border:1px solid transparent!important;box-shadow:none!important;
    }
    .st-key-sidebar_nav button > div,
    .st-key-sidebar_logout button > div {
      display:flex!important;flex:1 1 auto!important;min-width:0!important;
      justify-content:flex-start!important;align-items:center!important;
      text-align:left!important;gap:12px!important;
    }
    .st-key-sidebar_nav button [data-testid="stMarkdownContainer"],
    .st-key-sidebar_logout button [data-testid="stMarkdownContainer"] {
      flex:1!important;display:block!important;min-width:0!important;
      margin:0!important;padding:0!important;text-align:left!important;
    }
    .st-key-sidebar_nav button p,
    .st-key-sidebar_logout button p {
      display:block!important;width:100%!important;text-align:left!important;
      margin:0!important;padding:0!important;font-size:14px!important;
      font-weight:500!important;line-height:1.4!important;white-space:nowrap!important;
    }
    .st-key-sidebar_nav button [data-testid="stIconMaterial"],
    .st-key-sidebar_logout button [data-testid="stIconMaterial"] {
      flex:0 0 23px!important;width:23px!important;text-align:center!important;
      font-size:21px!important;line-height:1!important;margin:0!important;
    }
    .st-key-sidebar_nav button:hover,
    .st-key-sidebar_logout button:hover {background:#183c62!important;}
    .st-key-sidebar_nav button[data-testid^="stBaseButton-primary"],
    .st-key-sidebar_nav button[kind="primary"] {
      background:#125d84!important;border-color:#1b7094!important;
    }
    .st-key-sidebar_nav button[data-testid^="stBaseButton-primary"] p,
    .st-key-sidebar_nav button[kind="primary"] p {font-weight:700!important;}
    [data-testid="stSidebar"] hr {
      border-color:#536c8b!important;margin:12px 0 9px!important;
    }
    .ictu-heading {display:flex;align-items:flex-start;justify-content:space-between;
      gap:16px;padding:5px 0 4px;}
    .ictu-heading h1 {margin:0!important;padding:0!important;
      color:var(--ictu-ink)!important;font-size:clamp(1.7rem,2.5vw,2.2rem)!important;font-weight:780!important;}
    .ictu-heading .subtitle {font-size:15.5px;color:#607187;margin-top:4px;}
    .ictu-account {display:flex;align-items:center;gap:10px;flex-shrink:0;
      color:var(--ictu-ink);padding-top:3px;}
    .ictu-account .avatar {width:38px;height:38px;display:grid;place-items:center;
      border-radius:50%;background:#c4dcfb;border:2px solid white;font-size:17px;font-weight:800;color:#174678;}
    .ictu-account strong {display:block;font-size:14px;line-height:1.25;}
    .ictu-account .role {display:block;font-size:11px;color:#65758c;}
    .ictu-kpi {display:flex;gap:13px;align-items:center;background:rgba(255,255,255,.97);
      border:1px solid var(--ictu-line);border-radius:12px;padding:16px 13px;
      min-height:103px;box-shadow:0 2px 9px rgba(32,65,106,.045);}
    .ictu-kpi-icon {width:51px;height:51px;flex-shrink:0;border-radius:12px;
      display:grid;place-items:center;}
    .ictu-kpi-icon svg {width:29px;height:29px;}
    .ictu-kpi-label {color:#314763;font-size:13.5px;font-weight:500;margin-bottom:5px;white-space:nowrap;}
    .ictu-kpi-value {color:#0b2145;font-size:clamp(17px,1.7vw,27px);
      font-weight:780;line-height:1;letter-spacing:-.025em;white-space:nowrap;}
    .ictu-kpi-value.model {font-size:clamp(15px,1.45vw,23px);}
    .ictu-section-title {color:#0c2852;font-weight:750;font-size:18px;
      display:flex;align-items:center;gap:10px;margin:2px 0 9px;}
    .ictu-section-title svg {width:22px;height:22px;color:#164d78;flex-shrink:0;}
    [data-testid="stMainBlockContainer"] [class*="st-key-card_"] {
      background:#fff!important;border:1px solid var(--ictu-line)!important;
      border-radius:12px!important;padding:15px 17px!important;
      box-shadow:0 3px 12px rgba(29,65,106,.035)!important;
    }
    .st-key-card_compare,.st-key-card_quick {min-height:320px;}
    .st-key-card_matrix,.st-key-card_importance {min-height:295px;}
    [data-testid="stMetric"] {
      background:#fff!important;border:1px solid var(--ictu-line)!important;
      border-radius:12px!important;padding:14px!important;
    }
    [data-testid="stMetricValue"] {color:#0b2145!important;font-weight:750!important;}
    [data-testid="stMainBlockContainer"] [data-testid="stCaptionContainer"] p {
      color:#556b83!important;font-size:11.5px!important;
    }
    [data-testid="stMainBlockContainer"] [data-testid="stWidgetLabel"] p {
      color:#182e49!important;font-size:14px!important;font-weight:530!important;
    }
    [data-testid="stMainBlockContainer"] [data-baseweb="input"] {
      background:#fff!important;border:1px solid #b1c1d2!important;
      border-radius:8px!important;min-height:41px;
    }
    [data-testid="stMainBlockContainer"] [data-baseweb="input"] input {
      background:transparent!important;color:#142c4c!important;font-size:15px!important;
    }
    [data-testid="stMainBlockContainer"] [data-testid="stNumberInput"] button {
      background:#edf3fa!important;color:#17385a!important;
    }
    [data-testid="stMainBlockContainer"] [data-baseweb="select"] > div {
      background:#fff!important;border:1px solid #b1c1d2!important;border-radius:8px!important;
    }
    [data-testid="stMainBlockContainer"] button[data-testid^="stBaseButton-primary"],
    [data-testid="stMainBlockContainer"] button[kind="primary"] {
      background:#102e5c!important;border:1px solid #102e5c!important;
      border-radius:8px!important;color:#fff!important;min-height:42px!important;font-weight:700!important;
      box-shadow:0 3px 8px rgba(16,46,92,.11);
    }
    [data-testid="stMainBlockContainer"] button[data-testid^="stBaseButton-primary"]:hover,
    [data-testid="stMainBlockContainer"] button[kind="primary"]:hover {
      background:#1b5882!important;border-color:#1b5882!important;
    }
    [data-testid="stMainBlockContainer"] button[data-testid^="stBaseButton-primary"] p,
    [data-testid="stMainBlockContainer"] button[kind="primary"] p {color:#fff!important;font-weight:700!important;}
    [data-testid="stMainBlockContainer"] button[data-testid^="stBaseButton-secondary"],
    [data-testid="stMainBlockContainer"] button[kind="secondary"] {
      background:#fff!important;color:#16436c!important;border:1px solid #a8bdd3!important;border-radius:8px!important;
    }
    [data-testid="stMainBlockContainer"] [data-testid="stForm"] {border-radius:10px;}
    .st-key-floating_chatbot {
      position:fixed!important;right:24px!important;bottom:24px!important;
      width:max-content!important;max-width:calc(100vw - 48px)!important;
      z-index:999990!important;gap:0!important;
    }
    .st-key-floating_chat_launcher {
      width:max-content!important;
    }
    [data-testid="stMainBlockContainer"] .st-key-floating_chat_launcher button {
      display:flex!important;align-items:center!important;gap:10px!important;
      height:54px!important;min-width:152px!important;padding:0 19px!important;
      background:linear-gradient(125deg,#0e2b56,#116985)!important;
      color:white!important;border:1px solid #236287!important;border-radius:30px!important;
      box-shadow:0 8px 24px rgba(8,38,76,.28)!important;
    }
    .st-key-floating_chat_launcher button p {font-size:15px!important;font-weight:700!important;}
    .st-key-floating_chat_launcher [data-testid="stIconMaterial"] {font-size:24px!important;}
    .st-key-floating_chat_panel {
      width:min(390px,calc(100vw - 48px))!important;max-width:100%!important;
      max-height:calc(100dvh - 48px)!important;overflow-y:auto!important;
      background:#fff!important;border:1px solid #b8cde2!important;
      border-radius:18px!important;padding:13px 14px!important;
      box-shadow:0 16px 48px rgba(13,36,70,.24)!important;
    }
    .st-key-floating_chat_panel [data-testid="stVerticalBlock"] {gap:.5rem!important;}
    .ictu-chat-title {display:flex;align-items:center;gap:10px;min-height:42px;}
    .ictu-chat-title strong {display:block;font-size:17px;line-height:1.25;color:#102e5c;}
    .ictu-chat-title span {display:block;font-size:11px;color:#61788f;}
    .ictu-chat-avatar {display:grid;place-items:center;flex-shrink:0;width:40px;height:40px;
      border-radius:13px;background:#d9f0ef;color:#116a77;font-size:22px;}
    .st-key-floating_chat_panel [data-testid="stChatMessage"] {
      background:#f0f5fd!important;border:1px solid #e5edf6!important;border-radius:12px!important;
      padding:10px!important;
    }
    .st-key-floating_chat_panel [data-testid="stChatMessage"] p {font-size:13.5px!important;line-height:1.5!important;}
    .st-key-floating_chat_panel [data-testid="stChatInput"] textarea {font-size:14px!important;}
    .st-key-floating_chat_panel [data-testid="stChatInput"] {
      width:100%!important;background:#fff!important;border-radius:10px!important;
    }
    #root:has(.st-key-floating_chatbot) [data-testid="stMainBlockContainer"] {padding-bottom:5.3rem!important;}
    @media(max-width:1100px) {
      .ictu-kpi {padding:13px 9px;gap:8px;}
      .ictu-kpi-icon {width:37px;height:37px;}
      .ictu-kpi-icon svg {width:24px;height:24px;}
      .ictu-kpi-label {font-size:11.5px;white-space:normal;}
      .ictu-kpi-value {white-space:normal;}
    }
    @media(max-width:700px) {
      .block-container,[data-testid="stMainBlockContainer"] {padding:1.3rem .8rem!important;}
      .ictu-heading {flex-wrap:wrap;}
      .ictu-kpi {min-height:83px;}
      .st-key-floating_chatbot {right:13px!important;bottom:13px!important;max-width:calc(100vw - 26px)!important;}
      .st-key-floating_chat_panel {width:min(390px,calc(100vw - 26px))!important;max-height:calc(100dvh - 26px)!important;}
    }
    </style>
    """, unsafe_allow_html=True)


ICONS = {
    "cap": '<path d="M2 9.5 12 4l10 5.5L12 15 2 9.5Z" fill="currentColor" stroke="none"/><path d="M6 13v5c3 2.2 9 2.2 12 0v-5M21 10v6" stroke="currentColor" fill="none" stroke-width="1.8" stroke-linecap="round"/>',
    "database": '<ellipse cx="12" cy="5" rx="8" ry="3"/><path d="M4 5v7c0 4 16 4 16 0V5M4 12v7c0 4 16 4 16 0v-7"/>',
    "target": '<circle cx="12" cy="12" r="9"/><circle cx="12" cy="12" r="5"/><path d="m12 12 8-8"/>',
    "chart": '<rect x="3" y="14" width="4" height="7" rx="1" fill="currentColor" stroke="none"/><rect x="10" y="9" width="4" height="12" rx="1" fill="currentColor" stroke="none"/><rect x="17" y="3" width="4" height="18" rx="1" fill="currentColor" stroke="none"/>',
    "trophy": '<path d="M7 3h10v6c0 4-2 6-5 6s-5-2-5-6V3ZM7 5H3c0 5 2 7 5 7M17 5h4c0 5-2 7-5 7M12 15v5M7 21h10"/>',
    "pen": '<path d="m4 16 12-12 4 4L8 20l-5 1 1-5Z"/><path d="m14 6 4 4"/>',
    "grid": '<rect x="3" y="3" width="18" height="18" rx="2"/><path d="M3 9h18M3 15h18M9 3v18M15 3v18"/>',
    "layers": '<path d="m12 3 10 6-10 6L2 9l10-6ZM2 13l10 6 10-6M2 17l10 6 10-6"/>',
    "people": '<circle cx="9" cy="8" r="3"/><path d="M3 21v-4c0-4 12-4 12 0v4M16 5a3 3 0 0 1 0 6M17 14c3 0 4 1 4 4v3"/>',
    "code": '<path d="m8 6-6 6 6 6m8-12 6 6-6 6m-3-14-2 16"/>',
}


def icon(name):
    return f'<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">{ICONS[name]}</svg>'


def panel_title(title, image):
    st.markdown(f'<div class="ictu-section-title">{icon(image)}{escape(title)}</div>', unsafe_allow_html=True)


def metric_card(label, value, image, background, foreground):
    extra = " model" if label == "Mô hình tốt nhất" else ""
    st.markdown(
        f'<div class="ictu-kpi"><div class="ictu-kpi-icon" style="background:{background};color:{foreground}">{icon(image)}</div>'
        f'<div><div class="ictu-kpi-label">{escape(str(label))}</div>'
        f'<div class="ictu-kpi-value{extra}">{escape(str(value))}</div></div></div>',
        unsafe_allow_html=True,
    )


def auth_page():
    _, middle, _ = st.columns([1, 1.25, 1])
    with middle:
        st.title("ICTU · Phân loại học lực")
        with st.container(key="card_auth"):
            login, register = st.tabs(["Đăng nhập", "Đăng ký"])
            with login:
                with st.form("login"):
                    username = st.text_input("MSSV, Email hoặc tên quản trị")
                    password = st.text_input("Mật khẩu", type="password")
                    submitted = st.form_submit_button("Đăng nhập", type="primary", width="stretch")
                if submitted:
                    if username.strip().lower() == "admin":
                        if verify_admin(password):
                            st.session_state["account"] = {"role": "admin", "name": "Quản trị viên"}
                            st.rerun()
                        st.error("Sai tài khoản hoặc mật khẩu.")
                    else:
                        user = db.login_user(username, password)
                        if user and not is_locked(user[1]):
                            st.session_state["account"] = {"role": "student", "name": user[0], "mssv": user[1], "email": user[2], "faculty": user[3]}
                            st.rerun()
                        st.error("Không đăng nhập được. Kiểm tra tài khoản hoặc liên hệ quản trị viên.")
            with register:
                with st.form("register"):
                    name = st.text_input("Họ tên")
                    mssv = st.text_input("Mã sinh viên")
                    email = st.text_input("Email")
                    pw = st.text_input("Mật khẩu (ít nhất 6 ký tự)", type="password")
                    faculty = st.selectbox("Khoa", ["Công nghệ thông tin", "Kỹ thuật và Công nghệ", "Kinh tế và Quản trị", "Nghệ thuật và Truyền thông", "Khoa học liên ngành"])
                    submitted = st.form_submit_button("Đăng ký", type="primary", width="stretch")
                if submitted:
                    if not all([name.strip(), mssv.strip(), email.strip(), pw]) or "@" not in email or len(pw) < 6 or mssv.strip().lower() == "admin":
                        st.error("Vui lòng nhập thông tin hợp lệ.")
                    else:
                        success, message = db.register_user(name, mssv, email, pw, faculty)
                        (st.success if success else st.error)(message)


def export_excel(data, name, label):
    output = BytesIO()
    data.to_excel(output, index=False)
    st.download_button(label, output.getvalue(), name + ".xlsx", mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", key="download_" + name)


def read_upload(file):
    file.seek(0)
    return pd.read_csv(file) if file.name.lower().endswith(".csv") else pd.read_excel(file)


def heading(title, account):
    name = escape(account["name"])
    role = "Quản trị viên" if account["role"] == "admin" else "Sinh viên ICTU"
    initial = escape(account["name"].strip()[:1].upper() or "S")
    subtitle = "Quản lý dữ liệu học tập" if account["role"] == "admin" else "Phân tích dữ liệu học tập"
    st.markdown(
        f'<div class="ictu-heading"><div><h1>{escape(title)}</h1><div class="subtitle">{subtitle}</div></div>'
        f'<div class="ictu-account"><div class="avatar">{initial}</div><div><strong>{name}</strong><span class="role">{role}</span></div></div></div>',
        unsafe_allow_html=True,
    )


def stats(bundle):
    cards = [
        ("Dữ liệu học tập", len(bundle["data"]), "database", "#d9e9fc", "#144d88"),
        ("Accuracy", f'{bundle["accuracy"]:.2%}', "target", "#c9f2ee", "#138f87"),
        ("F1 macro", f'{bundle["f1"]:.4f}', "chart", "#ccf1f4", "#168e9f"),
        ("Mô hình tốt nhất", bundle["best"], "trophy", "#d3f2e4", "#16916c"),
    ]
    for column, card in zip(st.columns(4), cards):
        with column:
            metric_card(*card)


def source_note(bundle):
    note = bundle["source"] + f" · {len(bundle['data'])} hồ sơ"
    if bundle["source"].startswith("Dữ liệu mô phỏng"):
        note += " · Nhãn theo quy tắc điểm 5% + 30% + 15% + 50%"
    st.caption(note)


def chart_style(chart):
    return chart.configure(background="#ffffff").configure_view(stroke=None).configure_axis(
        labelFont="Segoe UI", labelFontSize=12, labelColor="#27435f",
        titleFont="Segoe UI", titleFontSize=12, titleColor="#27435f",
        gridColor="#e6edf5", domainColor="#9baec0", tickColor="#9baec0",
        labelLimit=200,
    ).configure_legend(labelFontSize=12, labelColor="#27435f")


def comparison_chart(bundle):
    table = bundle["comparison"]
    bars = table.melt(id_vars="Thuật toán", value_vars=["Accuracy", "F1 macro"], var_name="Chỉ số", value_name="Giá trị")
    base = alt.Chart(bars).encode(
        y=alt.Y("Thuật toán:N", sort=table["Thuật toán"].tolist(), title=None),
        yOffset=alt.YOffset("Chỉ số:N", sort=["Accuracy", "F1 macro"]),
        x=alt.X("Giá trị:Q", scale=alt.Scale(domain=[0, 1.13]), axis=alt.Axis(format="%", values=[0,.2,.4,.6,.8,1]), title=None),
        tooltip=["Thuật toán", "Chỉ số", alt.Tooltip("Giá trị:Q", format=".2%")],
    )
    bar = base.mark_bar(cornerRadiusEnd=3).encode(
        color=alt.Color("Chỉ số:N", scale=alt.Scale(domain=["Accuracy", "F1 macro"], range=["#104a80", "#18a89e"]), legend=alt.Legend(orient="bottom", title=None)),
    )
    labels = base.mark_text(align="left", dx=5, fontSize=10.5, color="#18324e").encode(text=alt.Text("Giá trị:Q", format=".1%"))
    st.altair_chart(chart_style((bar + labels).properties(height=205)), width="stretch", theme=None)
    st.caption(f"Stratified {bundle['folds']}-Fold trên tập huấn luyện.")


def matrix_chart(matrix):
    rows = [{"Thực tế": a, "Dự đoán": b, "Số mẫu": int(matrix[i, j])} for i, a in enumerate(LABELS) for j, b in enumerate(LABELS)]
    data = pd.DataFrame(rows)
    base = alt.Chart(data).encode(
        x=alt.X("Dự đoán:N", sort=LABELS, axis=alt.Axis(orient="top", labelAngle=0, title=None, domain=False, ticks=False)),
        y=alt.Y("Thực tế:N", sort=LABELS, axis=alt.Axis(title=None, domain=False, ticks=False)),
    )
    cells = base.mark_rect(stroke="white", strokeWidth=1).encode(
        color=alt.Color("Số mẫu:Q", scale=alt.Scale(range=["#e7f1ff","#99c3ed","#2f75b9","#0a3972"]), legend=None),
        tooltip=["Thực tế", "Dự đoán", "Số mẫu"],
    )
    text = base.mark_text(fontSize=14, fontWeight="bold").encode(
        text="Số mẫu:Q",
        color=alt.condition("datum['Số mẫu'] > " + str(float(matrix.max()) * .60), alt.value("white"), alt.value("#102c4f")),
    )
    st.altair_chart(chart_style((cells + text).properties(height=205)), width="stretch", theme=None)
    st.caption("Hàng: thực tế · Cột: dự đoán")


def importance_chart(bundle):
    data = bundle["importance"]
    field = "Mức giảm F1 macro"
    lo, hi = min(0, float(data[field].min())), max(0, float(data[field].max()))
    padding = max((hi - lo) * .17, .015)
    base = alt.Chart(data).encode(
        y=alt.Y("Đặc trưng:N", sort=data["Đặc trưng"].tolist(), title=None),
        x=alt.X(field + ":Q", title="Mức giảm F1 macro", scale=alt.Scale(domain=[lo-padding, hi+padding])),
        tooltip=["Đặc trưng", alt.Tooltip(field + ":Q", format=".4f")],
    )
    bars = base.mark_bar(cornerRadiusEnd=3, size=27).encode(
        color=alt.Color("Đặc trưng:N", scale=alt.Scale(domain=data["Đặc trưng"].tolist(), range=["#104a80","#18a8a1","#4cbea9","#9be0d0"]), legend=None),
    )
    positive = base.transform_filter(alt.datum[field] >= 0).mark_text(align="left", dx=5, color="#18324e", fontSize=12).encode(text=alt.Text(field + ":Q", format=".3f"))
    negative = base.transform_filter(alt.datum[field] < 0).mark_text(align="right", dx=-5, color="#18324e", fontSize=12).encode(text=alt.Text(field + ":Q", format=".3f"))
    st.altair_chart(chart_style((bars + positive + negative).properties(height=205)), width="stretch", theme=None)


def classification_form(bundle, account, full=False):
    with st.form("grade_form_" + str(full), border=False):
        first, second = st.columns(2)
        values = {}
        for index, (name, label) in enumerate(FEATURES.items()):
            with (first if index % 2 == 0 else second):
                values[name] = st.number_input(label, 0.0, 10.0, [8.5, 8.0, 7.5, 7.0][index], 0.1)
        subject, credits, save = "Học phần chưa đặt tên", 3, False
        if full and account["role"] == "student":
            subject = st.text_input("Tên học phần")
            credits = st.number_input("Số tín chỉ", 1, 10, 3)
            save = st.checkbox("Lưu vào lịch sử học tập", value=True)
        clicked = st.form_submit_button("▶ Phân loại học lực", type="primary", width="stretch")
    if clicked:
        x = pd.DataFrame([values], columns=list(FEATURES))
        predicted = str(bundle["model"].predict(x)[0])
        score = float(course_score(x)[0])
        grade, letter = grade_info(score)
        st.session_state["ai_learning_context"] = {
            **{FEATURES[key]: float(value) for key, value in values.items()},
            "Điểm học phần tham khảo": score,
            "Học lực phân loại": predicted,
        }
        if save:
            db.save_academic_record(account["mssv"], subject.strip() or "Học phần chưa đặt tên", int(credits),
                                    values["TDL"], values["TBTN1"], values["TBKT"], values["THI"], score, grade, letter, predicted)
        st.success(f"Kết quả phân loại học lực: {predicted}")
        st.write(f"Điểm học phần tham khảo: {score:.2f}/10 · Điểm chữ {letter}")


def student_overview(bundle, account):
    source_note(bundle)
    stats(bundle)
    left, right = st.columns([1.2, 1])
    with left:
        with st.container(key="card_compare"):
            panel_title("So sánh 5 thuật toán", "chart")
            comparison_chart(bundle)
    with right:
        with st.container(key="card_quick"):
            panel_title("Phân loại học lực", "pen")
            classification_form(bundle, account)
    left, right = st.columns([1, 1.08])
    with left:
        with st.container(key="card_matrix"):
            panel_title("Ma trận nhầm lẫn", "grid")
            matrix_chart(bundle["matrix"])
    with right:
        with st.container(key="card_importance"):
            panel_title("Đặc trưng ảnh hưởng", "layers")
            importance_chart(bundle)


def evaluation(bundle):
    source_note(bundle)
    stats(bundle)
    st.write(f"Huấn luyện: {bundle['training']} mẫu · Kiểm tra giữ riêng: {bundle['testing']} mẫu")
    comparison_chart(bundle)
    st.dataframe(bundle["comparison"], hide_index=True, width="stretch")
    with st.expander("Chi tiết từng fold"):
        st.dataframe(bundle["fold_results"], hide_index=True)
        export_excel(bundle["fold_results"], "ket_qua_tung_fold", "Tải kết quả từng fold")
    model = st.selectbox("Ma trận ngoài fold của thuật toán", MODEL_NAMES)
    matrix_chart(bundle["cv_matrices"][model])
    st.subheader("Ma trận nhầm lẫn trên tập kiểm tra")
    matrix_chart(bundle["matrix"])
    report = pd.DataFrame(bundle["report"]).T.loc[LABELS]
    st.dataframe(report, width="stretch")
    worst = report["recall"].idxmin()
    st.write(f"Nhóm có Recall thấp nhất là **{worst}** ({report.loc[worst, 'recall']:.2%}).")
    matrix = bundle["matrix"]
    errors = [(a, b, int(matrix[i, j])) for i, a in enumerate(LABELS) for j, b in enumerate(LABELS) if i != j and matrix[i, j]]
    if errors:
        actual, predicted, count = max(errors, key=lambda row: row[2])
        st.write(f"Chiều nhầm nhiều nhất: **{actual} → {predicted}** ({count} mẫu).")
    st.subheader("Đặc trưng ảnh hưởng")
    importance_chart(bundle)
    st.dataframe(bundle["importance"], hide_index=True)
    top_feature = bundle["importance"].iloc[0]["Đặc trưng"]
    st.write(f"Đặc trưng có mức giảm F1 macro lớn nhất khi hoán vị: **{top_feature}**.")
    st.caption("Mỗi đặc trưng được hoán vị 20 lần trên tập kiểm tra để đo mức giảm F1 macro.")
    export_excel(bundle["comparison"], "so_sanh_mo_hinh", "Tải bảng so sánh")
    with st.expander("Nghiên cứu OULAD · Dữ liệu công khai có LMS"):
        from hocluc import MODEL_FILE
        from research_ui import show_evaluation
        if MODEL_FILE.exists():
            old = joblib.load(MODEL_FILE)["evaluation"]
            if old.get("dataset") == "oulad":
                st.caption("Thí nghiệm riêng về hoạt động LMS, chuyên cần trực tuyến, kiểm tra và bài tập.")
                show_evaluation(old)
            else:
                st.info("Bộ kết quả OULAD chưa được tạo.")
        else:
            st.info("Chạy main.py trong dự án gốc để tạo kết quả OULAD.")


def batch(bundle):
    st.subheader("Phân loại hàng loạt")
    sample = pd.DataFrame([[8.5, 8, 7.5, 7]], columns=list(FEATURES))
    export_excel(sample, "mau_phan_loai", "Tải file Excel mẫu")
    file = st.file_uploader("Nhập Excel hoặc CSV", type=["xlsx", "csv"])
    if file:
        try:
            data = validate_data(read_upload(file))
            data["DiemTongKet"] = course_score(data)
            data["HocLucDuDoan"] = bundle["model"].predict(data[list(FEATURES)])
            st.dataframe(data, width="stretch")
            counts = data["HocLucDuDoan"].value_counts().reindex(LABELS, fill_value=0)
            st.bar_chart(counts)
            export_excel(data, "ket_qua_phan_loai", "Xuất kết quả Excel")
        except (ValueError, OSError) as exc:
            st.error(str(exc))


def training_panel(frame, source):
    panel_title("Huấn luyện mô hình", "code")
    for name in MODEL_NAMES:
        st.markdown(f"**✓**  {name}")
    folds = st.selectbox("Kiểm định chéo", [3, 5, 10], index=1, format_func=lambda x: f"Stratified {x}-Fold")
    if st.button("▶ Bắt đầu huấn luyện", type="primary", width="stretch", disabled=frame is None):
        try:
            with st.spinner("Đang kiểm định và huấn luyện 5 thuật toán..."):
                train_model(frame, folds, source)
            st.session_state["training_completed"] = True
            st.rerun()
        except (ValueError, OSError) as exc:
            st.error(str(exc))


def admin_data(bundle):
    if st.session_state.pop("training_completed", False):
        st.success("Huấn luyện hoàn tất. Đã cập nhật mô hình và kết quả.")
    with connection() as con:
        count = con.execute("SELECT COUNT(*) FROM users").fetchone()[0]
    cards = [
        ("Sinh viên", count, "people", "#d9e9fc", "#144d88"),
        ("Dữ liệu huấn luyện", len(bundle["data"]), "database", "#c9f2ee", "#138f87"),
        ("Thuật toán", 5, "code", "#ccf1f4", "#168e9f"),
        ("Nhóm học lực", 4, "trophy", "#d3f2e4", "#16916c"),
    ]
    for column, card in zip(st.columns(4), cards):
        with column:
            metric_card(*card)
    left, right = st.columns([1.6, 1])
    frame, source = bundle["data"], bundle["source"]
    with left:
        with st.container(key="card_dataset"):
            panel_title("Bộ dữ liệu học tập", "database")
            export_excel(sample_data().head(20), "mau_du_lieu_huan_luyen", "Tải cấu trúc dữ liệu mẫu")
            upload = st.file_uploader("Nhập Excel/CSV đã gán nhãn HocLuc", type=["csv", "xlsx"])
            if upload:
                try:
                    frame = validate_data(read_upload(upload), labeled=True)
                    source = "Dữ liệu do quản trị viên nhập"
                    st.info("Dữ liệu hợp lệ. Bấm Bắt đầu huấn luyện để cập nhật.")
                except (ValueError, OSError) as exc:
                    st.error(str(exc))
                    frame = None
            if frame is not None:
                st.caption(source)
                st.dataframe(frame, hide_index=True, width="stretch", height=265, column_config={key: label for key, label in FEATURES.items()})
    with right:
        with st.container(key="card_training"):
            training_panel(frame, source)
    left, right = st.columns(2)
    with left:
        with st.container(key="card_distribution"):
            panel_title("Phân bố học lực", "chart")
            if frame is not None:
                st.bar_chart(frame["HocLuc"].value_counts().reindex(LABELS, fill_value=0))
    with right:
        with st.container(key="card_current_eval"):
            panel_title("Kết quả đánh giá hiện tại", "target")
            st.caption(bundle["source"])
            a, b = st.columns(2)
            a.metric("Accuracy", f'{bundle["accuracy"]:.2%}')
            b.metric("F1 macro", f'{bundle["f1"]:.4f}')


def manage_students():
    with connection() as con:
        data = pd.read_sql_query(
            "SELECT u.full_name AS HoTen,u.mssv AS MSSV,u.email AS Email,u.faculty AS Khoa,CASE WHEN l.mssv IS NULL THEN 'Hoạt động' ELSE 'Đã khóa' END AS TrangThai FROM users u LEFT JOIN locked_students l ON u.mssv=l.mssv ORDER BY u.full_name",
            con
        )
    query = st.text_input("Tìm tên hoặc mã sinh viên")
    visible = data
    if query:
        visible = data[data["HoTen"].str.contains(query, case=False, regex=False) | data["MSSV"].str.contains(query, case=False, regex=False)]
    st.dataframe(visible, hide_index=True, width="stretch")
    if not visible.empty:
        mssv = st.selectbox("Chọn sinh viên", visible["MSSV"].tolist())
        locked = is_locked(mssv)
        if st.button("Mở khóa tài khoản" if locked else "Khóa tài khoản", type="primary"):
            with connection() as con:
                if locked:
                    con.execute("DELETE FROM locked_students WHERE mssv=?", (mssv,))
                else:
                    con.execute("INSERT OR IGNORE INTO locked_students VALUES (?)", (mssv,))
            st.rerun()


def history(account):
    if account["role"] == "admin":
        with connection() as con:
            data = pd.read_sql_query("SELECT mssv,subject_name,credits,tdl,tbkt,tbtn1,thi,diem_10,diem_4,diem_chu,xep_loai,created_at FROM academic_records ORDER BY id DESC", con)
    else:
        records = db.get_records_by_mssv(account["mssv"])
        data = pd.DataFrame(records, columns=["ID","Tên học phần","Tín chỉ","TDL","TBTN1","TBKT","THI","Điểm 10","Điểm 4","Điểm chữ","Học lực","Ngày lưu"])
        if not data.empty:
            passed = data[data["Điểm 4"] > 0]
            credits = passed["Tín chỉ"].sum()
            gpa = (passed["Điểm 4"] * passed["Tín chỉ"]).sum() / credits if credits else 0
            a, b = st.columns(2)
            a.metric("Tín chỉ đã đạt", int(credits))
            b.metric("GPA tham khảo", f"{gpa:.2f}/4.00")
            data = data.drop(columns="ID")
    if data.empty:
        st.info("Chưa có dữ liệu phân loại được lưu.")
    else:
        st.dataframe(data, width="stretch", hide_index=True)
        export_excel(data, "lich_su_hoc_luc", "Xuất lịch sử Excel")


def cloudflare_reply(account_id, api_token, history, learning_context=None):
    if not re.fullmatch(r"[0-9a-fA-F]{32}", account_id):
        raise ValueError("Account ID của Cloudflare cần gồm 32 ký tự hệ thập lục phân.")
    if not api_token.strip():
        raise ValueError("Chưa thiết lập API Token của Cloudflare.")

    system = (
        "Bạn là trợ lý tư vấn học tập cho sinh viên. Trả lời bằng tiếng Việt, rõ ràng và thực tế. "
        "Hỗ trợ giải thích học lực, tìm điểm cần cải thiện, xây dựng kế hoạch học tập "
        "và giải thích các chỉ số Accuracy, F1 macro, ma trận nhầm lẫn. "
        "Nếu có kết quả phân loại từ hệ thống, dùng làm ngữ cảnh tư vấn, không tự đổi nhãn "
        "hoặc khẳng định đó là xếp loại chính thức. Không yêu cầu dữ liệu định danh hay mật khẩu. "
        "Không bịa quy chế của trường. Khi không biết, nói rõ giới hạn và hướng dẫn hỏi giảng viên."
    )
    if learning_context:
        system += "\nDữ liệu phân loại tham khảo do sinh viên cho phép sử dụng:\n"
        system += json.dumps(learning_context, ensure_ascii=False)

    messages = [{"role": "system", "content": system}, *history[-9:]]
    body = json.dumps({
        "messages": messages,
        "max_tokens": 600,
        "temperature": 0.4,
        "stream": False,
    }, ensure_ascii=False).encode("utf-8")
    url = f"https://api.cloudflare.com/client/v4/accounts/{account_id}/ai/run/{CLOUDFLARE_MODEL}"
    req = Request(
        url,
        data=body,
        headers={
            "Authorization": f"Bearer {api_token}",
            "Content-Type": "application/json",
            "Accept": "application/json",
        },
        method="POST",
    )
    try:
        with urlopen(req, timeout=60) as response:
            payload = json.load(response)
    except HTTPError as exc:
        if exc.code in (401, 403):
            raise RuntimeError("Cloudflare từ chối xác thực. Kiểm tra Account ID, API Token và quyền Workers AI.") from None
        if exc.code == 429:
            raise RuntimeError("Đã đạt giới hạn gọi Workers AI. Hãy thử lại sau hoặc kiểm tra hạn mức.") from None
        raise RuntimeError(f"Cloudflare trả về lỗi HTTP {exc.code}. Hãy thử lại sau.") from None
    except (URLError, TimeoutError):
        raise RuntimeError("Không kết nối được Cloudflare. Kiểm tra Internet rồi thử lại.") from None
    except (ValueError, OSError):
        raise RuntimeError("Không đọc được phản hồi từ Cloudflare.") from None

    if not isinstance(payload, dict) or not payload.get("success"):
        raise RuntimeError("Workers AI chưa xử lý được yêu cầu. Kiểm tra cấu hình và hoạt động của dịch vụ.")
    result = payload.get("result", {})
    answer = result.get("response") if isinstance(result, dict) else None
    if not isinstance(answer, str) or not answer.strip():
        raise RuntimeError("Cloudflare không trả về nội dung tư vấn.")
    return answer.strip()


def clear_ai_chat():
    st.session_state.pop("cloudflare_chat", None)


def set_chatbot_open(is_open):
    st.session_state["floating_chat_open"] = is_open


def show_ai_assistant():
    try:
        settings = st.secrets["cloudflare"]
        account_id = str(settings["account_id"]).strip()
        api_token = str(settings["api_token"]).strip()
    except (KeyError, FileNotFoundError):
        st.info("Chưa cấu hình Workers AI. Hãy điền Account ID và API Token trong secrets.toml.")
        return
    if not account_id or not api_token or "DAN_" in account_id or "DAN_" in api_token:
        st.info("Hãy điền Account ID và API Token của bạn vào secrets.toml rồi chạy lại.")
        return

    latest = st.session_state.get("ai_learning_context")
    use_context = False
    if latest:
        use_context = st.checkbox(
            "Sử dụng điểm phân loại gần nhất để tư vấn",
            value=False,
            key="cloudflare_use_context",
        )
    st.caption("Câu hỏi được gửi tới Cloudflare. Tránh nhập thông tin cá nhân và mật khẩu.")

    history = st.session_state.setdefault("cloudflare_chat", [])
    if history:
        st.button("Xóa cuộc trò chuyện", key="cloudflare_clear",
                  icon=":material/delete_outline:", on_click=clear_ai_chat)

    messages = st.container(key="floating_chat_messages", height=290, border=False, autoscroll=True)
    with messages:
        if not history:
            with st.chat_message("assistant"):
                st.write("Chào bạn! Mình có thể giúp phân tích điểm, giải thích học lực và lập kế hoạch học tập. Bạn muốn hỏi gì?")
        for item in history:
            with st.chat_message(item["role"]):
                st.markdown(item["content"])

    prompt = st.chat_input("Nhập câu hỏi về học tập...", max_chars=1500, key="floating_chat_input")
    if not prompt or not prompt.strip():
        return
    current = {"role": "user", "content": prompt.strip()}
    with messages:
        with st.chat_message("user"):
            st.markdown(current["content"])
        with st.chat_message("assistant"):
            try:
                with st.spinner("Trợ lý AI đang phân tích..."):
                    answer = cloudflare_reply(
                        account_id, api_token, history + [current], latest if use_context else None,
                    )
            except (RuntimeError, ValueError) as exc:
                st.error(str(exc))
                return
            st.markdown(answer)
    history.extend([current, {"role": "assistant", "content": answer}])
    st.session_state["cloudflare_chat"] = history[-20:]


@st.fragment
def floating_chatbot():
    with st.container(key="floating_chatbot", width="content"):
        if not st.session_state.get("floating_chat_open", False):
            with st.container(key="floating_chat_launcher", width="content"):
                st.button(
                    "Trợ lý AI",
                    icon=":material/smart_toy:",
                    type="primary",
                    key="open_floating_chat",
                    on_click=set_chatbot_open,
                    args=(True,),
                )
            return

        with st.container(key="floating_chat_panel", width="content"):
            left, right = st.columns([3.5, 1.5], vertical_alignment="center")
            with left:
                st.markdown(
                    '<div class="ictu-chat-title"><div class="ictu-chat-avatar">✦</div>'
                    '<div><strong>Trợ lý học tập AI</strong><span>Cloudflare Workers AI</span></div></div>',
                    unsafe_allow_html=True,
                )
            with right:
                st.button(
                    "Đóng",
                    icon=":material/close:",
                    key="close_floating_chat",
                    on_click=set_chatbot_open,
                    args=(False,),
                    width="stretch",
                )
            show_ai_assistant()


def run():
    st.set_page_config(page_title="ICTU · Phân loại học lực", page_icon="🎓", layout="wide", initial_sidebar_state="expanded")
    init_database()
    css()
    account = st.session_state.get("account")
    if account and account["role"] == "student" and is_locked(account["mssv"]):
        st.session_state.clear()
        st.rerun()
    if not account:
        auth_page()
        return
    admin = account["role"] == "admin"
    with st.sidebar:
        st.markdown(f'<div class="ictu-brand">{icon("cap")}<span>ICTU · Phân loại<br>học lực</span></div>', unsafe_allow_html=True)
        pages = ["Tổng quan","Quản lý sinh viên","Quản lý dữ liệu","Phân loại hàng loạt","Huấn luyện mô hình","Đánh giá mô hình","Lịch sử phân loại"] if admin else ["Tổng quan","Phân loại học lực","Kết quả thực nghiệm","Phân loại hàng loạt","Lịch sử & GPA"]
        icons = {
            "Tổng quan": ":material/home:",
            "Quản lý sinh viên": ":material/group:",
            "Quản lý dữ liệu": ":material/database:",
            "Phân loại hàng loạt": ":material/layers:",
            "Huấn luyện mô hình": ":material/settings:",
            "Đánh giá mô hình": ":material/analytics:",
            "Lịch sử phân loại": ":material/history:",
            "Phân loại học lực": ":material/trending_up:",
            "Kết quả thực nghiệm": ":material/science:",
            "Lịch sử & GPA": ":material/history:",
        }
        page = st.session_state.get("navigation", "Tổng quan")
        if page not in pages:
            page = "Tổng quan"
        with st.container(key="sidebar_nav"):
            for name in pages:
                if st.button(name, icon=icons[name], key="nav_" + name, type="primary" if page == name else "secondary", width="stretch"):
                    st.session_state["navigation"] = name
                    st.rerun()
        st.divider()
        with st.container(key="sidebar_logout"):
            if st.button("Đăng xuất", icon=":material/logout:", width="stretch"):
                st.session_state.clear()
                st.rerun()
    heading("Quản trị hệ thống" if admin and page in ["Tổng quan", "Quản lý dữ liệu", "Huấn luyện mô hình"] else "Tổng quan học lực" if page == "Tổng quan" else page, account)
    bundle = load_bundle()
    if bundle is None:
        st.info("Chạy lệnh python dashboard.py --setup trong Terminal trước khi dùng.")
        floating_chatbot()
        return
    if admin:
        if page in ["Tổng quan", "Quản lý dữ liệu", "Huấn luyện mô hình"]:
            admin_data(bundle)
        elif page == "Quản lý sinh viên":
            manage_students()
        elif page == "Đánh giá mô hình":
            evaluation(bundle)
        elif page == "Phân loại hàng loạt":
            batch(bundle)
        else:
            history(account)
    else:
        if page == "Tổng quan":
            student_overview(bundle, account)
        elif page == "Phân loại học lực":
            source_note(bundle)
            with st.container(key="card_full_grade"):
                panel_title("Nhập điểm thành phần", "pen")
                classification_form(bundle, account, full=True)
        elif page == "Kết quả thực nghiệm":
            evaluation(bundle)
        elif page == "Phân loại hàng loạt":
            batch(bundle)
        else:
            history(account)


    floating_chatbot()

if __name__ == "__main__":
    if "--setup" in sys.argv:
        setup()
    else:
        run()
