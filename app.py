import joblib
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import confusion_matrix, precision_score, recall_score, roc_curve

st.set_page_config(page_title="Churn Radar", page_icon="📡", layout="wide")
TEAL, ROSE, AMBER = "#0f766e", "#be123c", "#d97706"
COLORS = {"No": TEAL, "Yes": ROSE}
st.markdown("""<style>
[data-testid="stMetric"]{border-left:4px solid #0f766e;padding:8px 14px;background:rgba(15,118,110,.08)}
.block-container{padding-top:3rem}
</style>""", unsafe_allow_html=True)

@st.cache_data
def load_data():
    return pd.read_csv("data/telco_churn_processed.csv")

@st.cache_resource
def load_model():
    return joblib.load("model/churn_model.joblib")

df, B = load_data(), load_model()
model, thr, features = B["model"], B["threshold"], B["features"]

def show(fig, height=340):
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=50, b=10))
    st.plotly_chart(fig, width="stretch")

st.title("📡 Churn Radar")
st.caption("Find customers likely to leave, see why, and decide what to do.")
overview, predict, batch, perf = st.tabs(["Dashboard", "Predict a customer", "Bulk prediction", "Model comparison"])

with overview:
    with st.expander("Filters", expanded=False):
        cols = st.columns(3)
        picks = {c: cols[i].multiselect(c, sorted(df[c].unique()), placeholder="All")
                 for i, c in enumerate(["Contract", "InternetService", "PaymentMethod"])}
    d = df
    for c, v in picks.items():
        if v:
            d = d[d[c].isin(v)]
    if d.empty:
        st.info("No customers match these filters. Remove a filter to see data.")
    else:
        gone = d["Churn"] == "Yes"
        k = st.columns(4)
        k[0].metric("Customers", f"{len(d):,}")
        k[1].metric("Churn rate", f"{gone.mean():.1%}")
        k[2].metric("Avg monthly charge", f"${d['MonthlyCharges'].mean():.2f}")
        k[3].metric("Monthly revenue lost", f"${d.loc[gone, 'MonthlyCharges'].sum():,.0f}")
        a, b = st.columns(2)
        with a:
            show(px.pie(d, names="Churn", hole=.6, color="Churn", color_discrete_map=COLORS, title="Stayed vs churned"))
        with b:
            by = st.selectbox("Compare churn rate by", ["Contract", "InternetService", "PaymentMethod",
                              "TechSupport", "OnlineSecurity", "SeniorCitizen", "PaperlessBilling"])
            r = gone.groupby(d[by]).mean().mul(100).round(1).reset_index(name="Churn %")
            show(px.bar(r, x=by, y="Churn %", text="Churn %", color_discrete_sequence=[TEAL]), 300)
        a, b = st.columns(2)
        with a:
            show(px.histogram(d, x="tenure", color="Churn", nbins=36, barmode="overlay",
                              color_discrete_map=COLORS, title="Tenure (months)"))
        with b:
            show(px.box(d, x="Churn", y="MonthlyCharges", color="Churn",
                        color_discrete_map=COLORS, title="Monthly charges"))
        imp = pd.read_csv("reports/feature_importance.csv", index_col=0).head(10).iloc[::-1]
        show(px.bar(imp, x="importance", y=imp.index, orientation="h", title="What drives churn (model-wide)",
                    color_discrete_sequence=[ROSE]), 400)

def advice(r):
    tips = []
    if r.get("Contract") == "Month-to-month":
        tips.append("Offer a discount for moving to a 1 or 2 year contract.")
    if r.get("tenure", 99) <= 12:
        tips.append("New customer: schedule onboarding calls and a welcome benefit.")
    if r.get("InternetService") != "No" and r.get("TechSupport") == "No":
        tips.append("Give a free trial of Tech Support.")
    if r.get("InternetService") != "No" and r.get("OnlineSecurity") == "No":
        tips.append("Bundle Online Security at a reduced price.")
    if r.get("PaymentMethod") == "Electronic check":
        tips.append("Encourage automatic payment with a small cashback.")
    if r.get("MonthlyCharges", 0) > 70:
        tips.append("Review the plan and suggest a better-value bundle.")
    return tips or ["Keep in touch with loyalty rewards and regular feedback."]

with predict:
    st.subheader("Customer details")
    row, cols = {}, st.columns(3)
    for i, c in enumerate(features):
        box = cols[i % 3]
        if c == "tenure":
            row[c] = box.slider("Tenure (months)", 0, 72, 5)
        elif c in ("MonthlyCharges", "TotalCharges"):
            continue
        else:
            opts = sorted(df[c].unique())
            row[c] = box.selectbox(c, opts, index=opts.index(B["baseline"][c]))
    monthly = st.slider("Monthly charges ($)", 18.0, 120.0, 80.0, 0.5)
    if "MonthlyCharges" in features:
        row["MonthlyCharges"] = monthly
    if "TotalCharges" in features:
        row["TotalCharges"] = st.number_input("Total charges ($)", 0.0, 10000.0, float(monthly * row.get("tenure", 1)),
                                              help="Filled as monthly × tenure. You can change it.")
    # Keep internet add-ons consistent with the internet service choice
    for c in ["OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies"]:
        if c in row:
            if row.get("InternetService") == "No":
                row[c] = "No internet service"
            elif row[c] == "No internet service":
                row[c] = "No"
    if row.get("PhoneService") == "No" and "MultipleLines" in row:
        row["MultipleLines"] = "No phone service"

    X = pd.DataFrame([row])[features]
    p = model.predict_proba(X)[0, 1]
    level, color = (("High risk", ROSE) if p >= max(thr, .5) else
                    ("Medium risk", AMBER) if p >= thr else ("Low risk", TEAL))
    st.divider()
    a, b = st.columns(2)
    with a:
        show(go.Figure(go.Indicator(mode="gauge+number", value=p * 100, number={"suffix": "%"},
             title={"text": f"Churn probability: {level}"},
             gauge={"axis": {"range": [0, 100]}, "bar": {"color": color},
                    "threshold": {"value": thr * 100, "line": {"color": "gray", "width": 4}}})), 300)
        st.markdown(f"**Prediction:** {'Likely to churn' if p >= thr else 'Likely to stay'} (cut-off {thr:.0%})")
    with b:
        # Effect = change in probability compared with a typical customer's value
        eff = pd.Series({c: (p - model.predict_proba(X.assign(**{c: B['baseline'][c]}))[0, 1]) * 100 for c in features})
        eff = eff[eff.abs() > .5]
        if eff.empty:
            st.info("This customer is close to the typical profile, so no single factor stands out.")
        else:
            eff = eff.loc[eff.abs().sort_values().index].tail(7)
            fig = go.Figure(go.Bar(x=eff.values, y=[f"{c} = {row[c]}" for c in eff.index], orientation="h",
                                   marker_color=[ROSE if v > 0 else TEAL for v in eff]))
            fig.update_layout(title="Why this score (red raises risk, green lowers)", xaxis_title="Percentage points")
            show(fig, 300)
    st.subheader("What all 3 models say")
    for col, (name, m) in zip(st.columns(3), B["models"].items()):
        q = m.predict_proba(X)[0, 1]
        col.metric(name, f"{q:.1%}", "Likely to churn" if q >= B["thresholds"][name] else "Likely to stay",
                   delta_color="off", delta_arrow="off")
    st.subheader("Retention actions")
    if p >= thr:
        for t in advice(row):
            st.markdown(f"- {t}")
    else:
        st.success("No urgent action needed. Keep the customer engaged with loyalty rewards.")

with batch:
    st.write("Upload a CSV with the same columns as the Telco dataset.")
    st.download_button("Download sample CSV", df.head(50).to_csv(index=False), "sample_customers.csv")
    up = st.file_uploader("Customer CSV", type="csv")
    if up:
        new = pd.read_csv(up)
        missing = [c for c in features if c not in new.columns]
        if missing:
            st.error(f"Add these columns and upload again: {', '.join(missing)}")
        else:
            Z = new[features].copy()
            if "TotalCharges" in Z:
                Z["TotalCharges"] = pd.to_numeric(Z["TotalCharges"], errors="coerce")
            if "SeniorCitizen" in Z:
                Z["SeniorCitizen"] = Z["SeniorCitizen"].replace({0: "No", 1: "Yes"})
            new.insert(0, "Churn probability %", (model.predict_proba(Z)[:, 1] * 100).round(1))
            new = new.sort_values("Churn probability %", ascending=False)
            st.metric("Customers at risk", int((new["Churn probability %"] >= thr * 100).sum()))
            st.dataframe(new, width="stretch", hide_index=True)
            st.download_button("Download predictions", new.to_csv(index=False), "predictions.csv")

with perf:
    res = pd.read_csv("reports/model_comparison.csv")
    probs = pd.read_csv("reports/test_predictions.csv")
    names = list(B["models"])
    palette = dict(zip(names, [TEAL, AMBER, ROSE]))
    st.success(f"Selected model: {B['best']} (highest cross-validation ROC-AUC)")
    st.dataframe(res, width="stretch", hide_index=True)

    metrics = ["Accuracy", "Precision", "Recall", "F1", "Test ROC-AUC"]
    m = res.melt("Model", metrics, "Metric", "Score")
    a, b = st.columns(2)
    with a:
        show(px.bar(m, x="Metric", y="Score", color="Model", barmode="group",
                    color_discrete_map=palette, title="Scores side by side"), 420)
    with b:
        fig = go.Figure()
        for n in names:
            fpr, tpr, _ = roc_curve(probs["actual"], probs[n])
            fig.add_scatter(x=fpr, y=tpr, name=n, line=dict(color=palette[n]))
        fig.add_scatter(x=[0, 1], y=[0, 1], name="Random guess", line=dict(color="gray", dash="dash"))
        fig.update_layout(title="ROC curves", xaxis_title="False positive rate", yaxis_title="True positive rate")
        show(fig, 420)

    st.subheader("Try a different cut-off")
    cut = st.slider("Mark a customer as churn when probability is at least", 0.10, 0.90, 0.30, 0.01)
    st.caption("For exploring only. The model's own cut-offs were chosen on training data.")
    for col, n in zip(st.columns(3), names):
        pred = (probs[n] >= cut).astype(int)
        with col:
            st.markdown(f"**{n}**")
            fig = px.imshow(confusion_matrix(probs["actual"], pred), text_auto=True, color_continuous_scale="Teal",
                            x=["Stay", "Churn"], y=["Stay", "Churn"], labels=dict(x="Predicted", y="Actual"))
            fig.update_coloraxes(showscale=False)
            show(fig, 280)
            st.write(f"Precision {precision_score(probs['actual'], pred, zero_division=0):.1%}, "
                     f"recall {recall_score(probs['actual'], pred):.1%}")
