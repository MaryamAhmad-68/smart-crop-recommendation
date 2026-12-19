"""
Dashboard: streamlit run app.py   (run train.py first)
Tabs: Overview | Data Explorer | Model Performance | Predict
"""
import json
import joblib
import pandas as pd
import plotly.express as px
import streamlit as st

import features  # noqa: F401  (needed so joblib can load the custom transformer)

st.set_page_config(page_title="Smart Crop Advisor", page_icon="🌾", layout="wide")
FEATURES = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]
UNITS = {"N": "kg/ha", "P": "kg/ha", "K": "kg/ha", "temperature": "°C",
         "humidity": "%", "ph": "", "rainfall": "mm"}


# ---------- Load files once ----------
@st.cache_data
def load_data():
    return (pd.read_csv("Crop_recommendation.csv"), json.load(open("metrics.json")),
            pd.read_csv("cv_results.csv"), pd.read_csv("test_predictions.csv"))


@st.cache_resource
def load_model():
    return joblib.load("model.joblib")


df, m, cv, preds = load_data()
model = load_model()

# ---------- Header + sidebar ----------
st.title("🌾 Smart Crop Advisor")
st.caption("Recommends the best crop from soil nutrients and weather, using a scikit-learn Pipeline.")
with st.sidebar:
    st.header("About")
    st.write("**Pipeline:** custom features → StandardScaler → model")
    st.write("**Tuning:** GridSearchCV, 5-fold CV")
    st.write("**Evaluation:** 20% held-out test set")
    st.divider()
    crops = st.multiselect("Filter crops (Explorer tab)", sorted(df.label.unique()),
                           default=sorted(df.label.unique())[:6])

tab1, tab2, tab3, tab4 = st.tabs(["📊 Overview", "🔍 Data Explorer", "🧠 Model Performance", "🌱 Predict"])

# ================= TAB 1: OVERVIEW =================
with tab1:
    c = st.columns(5)
    c[0].metric("Samples", f"{len(df):,}")
    c[1].metric("Crops", df.label.nunique())
    c[2].metric("Features", len(FEATURES))
    c[3].metric("CV accuracy", f"{m['cv_accuracy']:.1%}")
    c[4].metric("Test accuracy", f"{m['test_accuracy']:.1%}")

    left, right = st.columns(2)
    with left:
        st.subheader("Samples per crop")
        counts = df.label.value_counts().reset_index()
        counts.columns = ["crop", "samples"]
        st.plotly_chart(px.bar(counts, x="crop", y="samples"), width="stretch")
    with right:
        st.subheader("Average conditions per crop")
        feat = st.selectbox("Feature", FEATURES, index=6, key="ov_feat")
        avg = df.groupby("label")[feat].mean().sort_values().reset_index()
        st.plotly_chart(px.bar(avg, x=feat, y="label", orientation="h"), width="stretch")
    st.subheader("Dataset preview")
    st.dataframe(df.head(10), width="stretch")

# ================= TAB 2: DATA EXPLORER =================
with tab2:
    sub = df[df.label.isin(crops)] if crops else df
    st.subheader("Key findings")
    f1, f2, f3 = st.columns(3)
    f1.info(f"🌧️ Wettest crop: **{df.groupby('label').rainfall.mean().idxmax()}**")
    f2.info(f"🌡️ Hottest crop: **{df.groupby('label').temperature.mean().idxmax()}**")
    corr = df[FEATURES].corr().abs().where(lambda x: x < 1).stack()
    a, b = corr.idxmax()
    f3.info(f"🔗 Strongest feature link: **{a} & {b}** ({corr.max():.2f})")

    g1, g2 = st.columns(2)
    with g1:
        st.subheader("Distribution")
        feat = st.selectbox("Feature", FEATURES, key="dist_feat")
        st.plotly_chart(px.histogram(sub, x=feat, color="label", barmode="overlay", opacity=0.6),
                        width="stretch")
    with g2:
        st.subheader("Spread by crop")
        feat2 = st.selectbox("Feature", FEATURES, index=3, key="box_feat")
        st.plotly_chart(px.box(sub, x="label", y=feat2, color="label"), width="stretch")

    g3, g4 = st.columns(2)
    with g3:
        st.subheader("Correlation heatmap")
        st.plotly_chart(px.imshow(df[FEATURES].corr(), text_auto=".2f",
                                  color_continuous_scale="RdBu_r", zmin=-1, zmax=1),
                        width="stretch")
    with g4:
        st.subheader("Scatter: compare two features")
        x_ax = st.selectbox("X axis", FEATURES, index=3, key="sx")
        y_ax = st.selectbox("Y axis", FEATURES, index=6, key="sy")
        st.plotly_chart(px.scatter(sub, x=x_ax, y=y_ax, color="label", opacity=0.7),
                        width="stretch")

# ================= TAB 3: MODEL PERFORMANCE =================
with tab3:
    st.subheader("Pipeline & search result")
    st.write(f"**Best model:** {m['best_model']} &nbsp;|&nbsp; **Best parameters:** `{m['best_params']}`"
             f" &nbsp;|&nbsp; **Baseline:** {m['baseline_accuracy']:.1%}"
             f" &nbsp;|&nbsp; Train/Test = {m['n_train']}/{m['n_test']}")

    p1, p2 = st.columns(2)
    with p1:
        st.subheader("Model comparison (cross-validation)")
        comp = cv.groupby("model").mean_test_score.max().reset_index()
        st.plotly_chart(px.bar(comp, x="model", y="mean_test_score", text_auto=".3f",
                               range_y=[max(0, comp.mean_test_score.min() - 0.05), 1]),
                        width="stretch")
    with p2:
        st.subheader("Feature importance")
        imp = pd.Series(m["importance"]).sort_values().reset_index()
        imp.columns = ["feature", "importance"]
        st.plotly_chart(px.bar(imp, x="importance", y="feature", orientation="h"),
                        width="stretch")

    p3, p4 = st.columns(2)
    with p3:
        st.subheader("Confusion matrix (test set)")
        st.plotly_chart(px.imshow(m["confusion_matrix"], x=m["labels"], y=m["labels"],
                                  labels=dict(x="Predicted", y="Actual", color="Count"),
                                  color_continuous_scale="Greens"), width="stretch")
    with p4:
        st.subheader("F1-score per crop")
        f1 = pd.DataFrame({"crop": m["labels"],
                           "f1": [m["report"][l]["f1-score"] for l in m["labels"]]})
        st.plotly_chart(px.bar(f1, x="crop", y="f1", range_y=[0, 1.05]), width="stretch")

    with st.expander("All hyperparameter results"):
        st.dataframe(cv.sort_values("rank_test_score"), width="stretch")
    st.download_button("⬇️ Download test predictions (CSV)", preds.to_csv(index=False),
                       "test_predictions.csv", "text/csv")

# ================= TAB 4: PREDICT =================
with tab4:
    st.subheader("Enter your field conditions")
    cols = st.columns(4)
    vals = {}
    for i, f in enumerate(FEATURES):
        lo, hi, mean = float(df[f].min()), float(df[f].max()), float(df[f].mean())
        vals[f] = cols[i % 4].slider(f"{f} {UNITS[f]}".strip(), lo, hi, round(mean, 1))

    row = pd.DataFrame([vals])
    proba = model.predict_proba(row)[0]
    top = pd.DataFrame({"crop": model.classes_, "probability": proba}) \
            .sort_values("probability", ascending=False).head(5)

    r1, r2 = st.columns([1, 2])
    with r1:
        st.success(f"### 🌱 Best crop: **{top.iloc[0].crop}**")
        st.metric("Confidence", f"{top.iloc[0].probability:.0%}")
        st.write("**Runner-ups:** " + ", ".join(top.crop.iloc[1:3]))
    with r2:
        st.plotly_chart(px.bar(top, x="probability", y="crop", orientation="h",
                               title="Top 5 recommendations", range_x=[0, 1])
                        .update_yaxes(autorange="reversed"), width="stretch")

    st.subheader(f"Your input vs typical {top.iloc[0].crop} conditions")
    typical = df[df.label == top.iloc[0].crop][FEATURES].mean()
    st.dataframe(pd.DataFrame({"your input": row.iloc[0], "typical": typical.round(1)}).T,
                 width="stretch")