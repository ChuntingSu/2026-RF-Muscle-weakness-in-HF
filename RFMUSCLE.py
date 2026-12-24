import os
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import shap
import streamlit as st

st.set_page_config(page_title="心力叫瘁 (Muscle Call in Heart failure) 風險預測系統", layout="wide")

BASE_DIR = Path(__file__).resolve().parent
REPO_BUNDLE_PATH = BASE_DIR / "rf_top8_bundle.joblib"
LOCAL_BUNDLE_PATH = Path(r"C:\Users\sandr\rf_top8_bundle.joblib")
DEFAULT_BUNDLE_PATH = str(REPO_BUNDLE_PATH if REPO_BUNDLE_PATH.exists() else LOCAL_BUNDLE_PATH)

# 前 7 個連續變項：中文 / 英文縮寫 / 英文全文 / 單位 / 預設值 / 範圍 / 步長
VAR_META = {
    "Age": ("年齡", "Age", "Age", "years", 68.0, 18.0, 110.0, 1.0),
    "Hb": ("血紅素", "Hb", "Hemoglobin", "g/dL", 12.0, 4.0, 22.0, 0.1),
    "BMI-連續": ("身體質量指數", "BMI", "Body Mass Index", "kg/m²", 23.5, 10.0, 60.0, 0.1),
    "CRP": ("C-反應蛋白", "CRP", "C-Reactive Protein", "mg/dL", 1.0, 0.0, 50.0, 0.05),
    "HbA1C": ("糖化血色素", "HbA1c", "Glycated Hemoglobin", "%", 6.2, 3.0, 18.0, 0.1),
    "ALB": ("白蛋白", "ALB", "Albumin", "g/dL", 3.8, 1.0, 6.0, 0.05),
    "eGFR": ("腎絲球過濾率", "eGFR", "Estimated Glomerular Filtration Rate", "mL/min/1.73m²", 60.0, 1.0, 150.0, 0.5),
}

# 第 8 個類別變項：中文 / 英文縮寫 / 英文全文
CAT_META = {
    "NYHA-FC": ("紐約心臟學會功能分級", "NYHA-FC", "New York Heart Association Functional Class"),
    "NYHA": ("紐約心臟學會功能分級", "NYHA-FC", "New York Heart Association Functional Class"),
}

NYHA_NOTE = (
    "**NYHA 各層級的解釋**："
    "I級:一般身體活動 (Ordinary physical activity) 不受限制，日常活動不引起疲憊 (fatigue)、心悸 (palpitation)、呼吸困難 (dyspnea) 或胸痛 (anginal pain)；"
    "II級:一般身體活動輕度受限 (slight limitation of physical activity)，休息時無症狀，但日常活動 (Ordinary physical activity) 即引發疲憊、心悸、呼吸困難或胸痛；"
    "III級:低於一般程度之活動即明顯受限 (marked limitation of physical activity)，休息時無症狀，但輕度活動 (Less than ordinary activity) 便出現疲憊、心悸、呼吸困難或胸痛；"
    "IV級:無法從事任何身體活動，休息狀態下即出現疲憊、心悸、呼吸困難或胸痛 (present even at rest)。"
)


def fmt_var(col: str) -> str:
    if col in VAR_META:
        zh, abbr, en, unit, *_ = VAR_META[col]
        return f"{zh}（{abbr} / {en}）[{unit}]"
    zh, abbr, en = CAT_META.get(col, (col, col, col))
    return f"{zh}（{abbr} / {en}）"


@st.cache_resource
def load_bundle(path: str):
    return joblib.load(path)


@st.cache_resource
def get_shap_explainer(_rf_model):
    return shap.TreeExplainer(_rf_model)


st.title("心力叫瘁（Muscle Call in Heart Failure）風險預測系統")
st.caption(
    "採用前 8 個核心變項之隨機森林（Random Forest, RF）輸出 0–100 分，三層門檻由訓練集 5-Fold OOF ROC 導出；"
    "SHAP 僅供單筆邊際貢獻解釋，不等同線性加權公式。"
)

bundle_path = st.sidebar.text_input("Top-8 模型封存檔路徑 (.joblib)", value=DEFAULT_BUNDLE_PATH)
if not os.path.exists(bundle_path):
    st.error("找不到 rf_top8_bundle.joblib，請先執行第一部分訓練封存腳本，或確認檔案已上傳至專案根目錄。")
    st.stop()

bundle = load_bundle(bundle_path)
pipe = bundle["pipeline"]

thr_rule_out = float(bundle.get("thr_rule_out", 0.37))
thr_youden = float(bundle.get("threshold", 0.54))
thr_rule_in = float(bundle.get("thr_rule_in", 0.62))

cont_cols = bundle["continuous_cols"]
cat_cols = bundle["categorical_cols"]
cat_options = bundle.get("cat_options", {"NYHA-FC": ["1", "2", "3", "4"], "NYHA": ["1", "2", "3", "4"]})
raw_feat_names = bundle.get("raw_feat_names", [])

# ==========================================
# 1. 自填輸入區塊（即時連動下方總分）
# ==========================================
st.subheader("1. 病人臨床資料自填區（Top 8，修改數值後下方總分即時更新）")

input_data = {}
col_left, col_right = st.columns([1.3, 1.0])

with col_left:
    st.markdown("**連續變項（7 項，可勾選缺漏以交由訓練集 MICE 填補）**")
    for c in cont_cols:
        zh, abbr, en, unit, default_val, min_v, max_v, step_v = VAR_META.get(
            c, (c, c, c, "", 0.0, 0.0, 100.0, 1.0)
        )
        c_num, c_miss = st.columns([3, 1])
        with c_miss:
            is_missing = st.checkbox("缺漏", key=f"miss_{c}", value=False)
        with c_num:
            if is_missing:
                st.text_input(fmt_var(c), value="使用訓練集 MICE 估算", disabled=True, key=f"disp_{c}")
                input_data[c] = np.nan
            else:
                val = st.number_input(
                    fmt_var(c),
                    min_value=float(min_v),
                    max_value=float(max_v),
                    value=float(default_val),
                    step=float(step_v),
                    key=f"num_{c}",
                )
                input_data[c] = float(val)

with col_right:
    st.markdown("**類別變項（1 項，可勾選缺漏以交由訓練集眾數填補）**")
    for c in cat_cols:
        opts = cat_options.get(c) or cat_options.get("NYHA-FC") or cat_options.get("NYHA") or ["1", "2", "3", "4"]
        c_sel, c_miss = st.columns([3, 1])
        with c_miss:
            is_missing = st.checkbox("缺漏", key=f"miss_{c}", value=False)
        with c_sel:
            if is_missing:
                st.text_input(fmt_var(c), value="使用訓練集眾數估算", disabled=True, key=f"disp_{c}")
                input_data[c] = np.nan
            else:
                sel = st.selectbox(fmt_var(c), options=opts, index=0, key=f"cat_{c}")
                input_data[c] = sel

    st.info(NYHA_NOTE)

patient_df = pd.DataFrame([input_data])[cont_cols + cat_cols]

# ==========================================
# 2. 即時總分與三層風險燈號
# ==========================================
st.divider()
st.subheader("2. 即時風險總分與三層分級結果")

prob = float(pipe.predict_proba(patient_df)[:, 1][0])
score_0_100 = prob * 100.0
s_out = thr_rule_out * 100.0
s_youden = thr_youden * 100.0
s_in = thr_rule_in * 100.0

if prob >= thr_rule_in:
    tier, badge, advice = "高風險（Rule-in）", "🔴 紅燈", "優先照會復健與營養評估，啟動高強度肌力與防跌介入。"
elif prob >= thr_rule_out:
    tier, badge, advice = "中風險（灰色地帶）", "🟡 黃燈", "建議補齊缺漏檢驗並於短期內複評 MRC 肌力與握力。"
else:
    tier, badge, advice = "低風險（Rule-out）", "🟢 綠燈", "維持常規心衰竭照護與衛教。"

m1, m2, m3 = st.columns(3)
m1.metric("RF 風險總分（0–100）", f"{score_0_100:.1f} 分", delta=f"較 Youden {score_0_100 - s_youden:+.1f}")
m2.metric("預測機率（P(Y=1)）", f"{prob:.4f}")
m3.metric("風險燈號分級", f"{badge} {tier}")

st.info(
    f"**三層門檻（5-Fold OOF 導出）**：Rule-out < {s_out:.1f} 分（p < {thr_rule_out:.2f}）｜"
    f"Youden 參考 = {s_youden:.1f} 分（p = {thr_youden:.2f}）｜"
    f"Rule-in ≥ {s_in:.1f} 分（p ≥ {thr_rule_in:.2f}）｜**建議處置**：{advice}"
)

# ==========================================
# 3. SHAP 單筆解釋（同類別 One-Hot 欄位加總）
# ==========================================
st.divider()
st.subheader("3. SHAP 個別化貢獻度解析（TreeExplainer）")

preprocessor = pipe.named_steps["preprocessor"]
rf_model = pipe.named_steps["classifier"]
x_patient_trans = preprocessor.transform(patient_df)

if not raw_feat_names:
    raw_feat_names = preprocessor.get_feature_names_out().tolist()

explainer = get_shap_explainer(rf_model)
shap_vals = explainer.shap_values(x_patient_trans)

if isinstance(shap_vals, list):
    sv_pos = np.asarray(shap_vals[1])[0]
elif np.asarray(shap_vals).ndim == 3:
    sv_pos = np.asarray(shap_vals)[0, :, 1]
else:
    sv_pos = np.asarray(shap_vals)[0]

agg_contrib = {c: 0.0 for c in cont_cols + cat_cols}
for raw_name, val in zip(raw_feat_names, sv_pos):
    clean = str(raw_name).replace("num__", "").replace("cat__", "").strip()
    matched = None
    for c in cont_cols + cat_cols:
        if clean == c or clean.startswith(c + "_"):
            matched = c
            break
    if matched is None and (clean == "NYHA-FC" or clean.startswith("NYHA-FC_") or clean == "NYHA" or clean.startswith("NYHA_")):
        for c in cat_cols:
            if "NYHA" in c:
                matched = c
                break
    if matched is not None:
        agg_contrib[matched] += float(val)

shap_df = pd.DataFrame([
    {
        "變項": fmt_var(c),
        "SHAP_貢獻度": agg_contrib[c],
        "方向": "推升無力風險 (+)" if agg_contrib[c] >= 0 else "降低無力風險 (-)",
    }
    for c in cont_cols + cat_cols
])
shap_df["abs_val"] = shap_df["SHAP_貢獻度"].abs()
shap_df_plot = shap_df.sort_values("abs_val", ascending=True)

plt.rcParams["font.sans-serif"] = ["Microsoft JhengHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

fig, ax = plt.subplots(figsize=(9.5, 4.5), dpi=150)
colors = ["#E45756" if v >= 0 else "#4C78A8" for v in shap_df_plot["SHAP_貢獻度"]]
ax.barh(shap_df_plot["變項"], shap_df_plot["SHAP_貢獻度"], color=colors)
ax.axvline(0, color="#333333", linewidth=1)
ax.set_xlabel("SHAP Value (Contribution to Muscle Weakness Prediction)")
ax.set_title("Top-8 Individual SHAP Contributions (NYHA-FC One-Hot Aggregated)")
plt.tight_layout()
st.pyplot(fig)
plt.close(fig)

with st.expander("查看完整 8 項 SHAP 貢獻明細表"):
    st.dataframe(
        shap_df.sort_values("abs_val", ascending=False)[["變項", "方向", "SHAP_貢獻度"]],
        use_container_width=True,
        hide_index=True,
    )
