"""Interactive historical income classification demo."""

import json

import pandas as pd
import streamlit as st
from threadpoolctl import threadpool_limits

from income import CAT, EDUCATION, FEATURES, REPORT, archive, candidate, read_split

st.set_page_config(page_title="Income explorer | John Annish Colin", layout="wide")


@st.cache_resource(
    show_spinner="Preparing the verified UCI training split and fitting the selected model…"
)
def load(name):
    data, y = read_split(archive(), "data")
    with threadpool_limits(limits=2):
        model = candidate(name).fit(data[FEATURES], y)
    return model, {c: sorted(data[c].unique()) for c in CAT}


report = json.loads(REPORT.read_text(encoding="utf8"))
t = report["threshold"]
m = report["test"]
st.caption("UCI ADULT   /   UNITED STATES   /   1994")
st.title("Income explorer")
st.write(
    "Explore how a classifier groups historical census records by annual income above or below the $50,000 boundary."
)
st.caption(
    "Educational use only. Historical patterns can reflect discrimination. Do not use this model for hiring, pay or financial decisions."
)
demo, evidence = st.tabs(["Explore a profile", "Evaluate the model"])
with demo:
    try:
        model, choices = load(report["model"])
    except (OSError, ValueError) as error:
        st.error(
            f"Could not prepare the model. Check access to UCI and the local archive. {error}"
        )
        st.stop()
    left, right = st.columns([2, 3], gap="large")
    with left:
        st.subheader("Census profile")
        age = st.slider("Age", 17, 90, 35)
        level = st.selectbox(
            "Education", range(1, 17), index=12, format_func=lambda i: EDUCATION[i - 1]
        )
        hours = st.slider("Weekly hours", 1, 99, 40)

        def choose(label, key, default):
            values = choices[key]
            return st.selectbox(
                label,
                values,
                index=values.index(default),
                format_func=lambda s: s.replace("-", " "),
            )

        work = choose("Employment type", "workclass", "Private")
        job = choose("Occupation", "occupation", "Prof-specialty")
    with right:
        row = {
            "age": age,
            "level": level,
            "hours": hours,
            "workclass": work,
            "occupation": job,
        }
        grid = pd.DataFrame([row] + [dict(row, hours=h) for h in range(1, 100)])
        with threadpool_limits(limits=2):
            scores = model.predict_proba(grid)[:, 1]
        score = scores[0]
        with st.container(border=True):
            a, b = st.columns(2)
            a.metric("Score for income over $50K", f"{score:.1%}")
            b.metric("Predicted band", "> $50K" if score >= t else "≤ $50K")
            st.progress(float(score))
            st.caption(
                f"The classifier assigns the upper band at a score of {t:.2%} or higher. Scores are estimates and may be poorly calibrated."
            )
        st.subheader("What changes with weekly hours?")
        curve = pd.DataFrame(
            {"Model score": scores[1:] * 100, "Decision threshold": t * 100},
            index=pd.Index(range(1, 100), name="Weekly hours"),
        )
        st.line_chart(
            curve, y_label="Score (%)", color=["#008980", "#c27834"], height=235
        )
        st.caption(
            "All other inputs stay fixed. This shows model behavior. It cannot tell you what working longer would do to income."
        )
with evidence:
    st.subheader(report["model"] + " on the official test split")
    for col, key, label in zip(
        st.columns(4),
        ["auc", "ap", "precision", "recall"],
        ["ROC AUC", "Average precision", "Precision", "Recall"],
    ):
        col.metric(label, f"{m[key]:.3f}")
    st.write(
        f"Of {m['n']:,} test records, {m['prevalence']:.1%} exceeded $50K. The threshold maximizes F1 on out-of-fold training scores."
    )
    st.subheader("How the threshold changes errors")
    rows = []
    for label, r in [
        (f"Selected ({t:.3f})", m),
        ("Default (0.500)", report["default_threshold"]),
    ]:
        rows.append(
            {
                "Threshold": label,
                "False positives": r["fp"],
                "Missed positives": r["fn"],
                "Precision": f"{r['precision']:.1%}",
                "Recall": f"{r['recall']:.1%}",
                "F1": f"{r['f1']:.3f}",
            }
        )
    st.table(rows)
    st.subheader("Five-fold training comparison")
    st.table(
        [
            {
                "Model": k,
                "Average precision": round(v["ap"], 4),
                "ROC AUC": round(v["auc"], 4),
            }
            for k, v in report["cv"].items()
        ]
    )
    st.caption(
        "Original inputs uses logistic regression on age, education and hours. Prior uses the training class frequency."
    )
    st.subheader("Error rates by recorded sex")
    st.table(
        [
            {
                "UCI category": k,
                "Records": v["n"],
                "Recall": f"{v['recall']:.1%}",
                "False positive rate": f"{v['fpr']:.1%}",
            }
            for k, v in report["by_recorded_sex"].items()
        ]
    )
    st.caption(
        "Sex is excluded from prediction. Other features can still encode historical disparities. These two categories reflect the source dataset and limit the audit."
    )
    st.download_button(
        "Download evaluation JSON",
        REPORT.read_bytes(),
        "metrics.json",
        "application/json",
    )
st.divider()
st.caption(
    "John Annish Colin  ·  [Source code](https://github.com/JohnAnnish/census-income-classification)  ·  [Becker & Kohavi, UCI Adult (CC BY 4.0)](https://doi.org/10.24432/C5XW20)"
)
