"""Streamlit dashboard.  Run:  python -m streamlit run streamlit_app.py

The user enters only the CURRENT month. The previous 2 months (needed for customer value)
are taken automatically from the history file when available.
"""
import datetime as dt

import pandas as pd
import streamlit as st

from predictor import Predictor, attach_history, load_history

st.set_page_config(page_title="Customer Intelligence", page_icon="🛍️", layout="wide")


@st.cache_resource
def load_predictor():
    return Predictor()


@st.cache_data
def load_bundled_history():
    return load_history()  # artifacts/history.csv.gz (or None)


def first_of_month(d: dt.date) -> dt.date:
    return d.replace(day=1)


pred = load_predictor()
meta = pred.meta
d = meta["numeric_defaults"]

# ------------------------------------------------------------ history source
history = load_bundled_history()
with st.sidebar:
    st.header("Customer history")
    up_hist = st.file_uploader("Upload history file (optional)", type=["csv", "gz"], key="hist")
    if up_hist is not None:
        try:
            history = load_history(up_hist)
        except Exception as e:
            st.error(f"Could not read history file: {e}")
    if history is None:
        st.warning("No history loaded — customer value can't be calculated.")
    else:
        months = sorted(history["snapshot_date"].unique())
        st.success(
            f"{history['customer_id'].nunique():,} customers · "
            f"{pd.Timestamp(months[0]):%Y-%m} → {pd.Timestamp(months[-1]):%Y-%m}"
        )
        with st.expander("Sample customer IDs"):
            st.code("\n".join(history["customer_id"].drop_duplicates().head(5).tolist()))

default_month = (
    (pd.Timestamp(history["snapshot_date"].max()) + pd.DateOffset(months=1)).date()
    if history is not None else first_of_month(dt.date.today())
)

st.title("🛍️ E-Commerce Customer Intelligence Platform")
st.caption("Purchase prediction • Customer value • Repeat purchase — next 30 days")

tab_single, tab_batch = st.tabs(["Single customer", "Batch (CSV)"])

# ------------------------------------------------------------------ single
with tab_single:
    a1, a2 = st.columns(2)
    cust_id = a1.text_input("Customer ID (to load history)", value="")
    month = first_of_month(a2.date_input("Current month", value=default_month))

    b1, b2, b3 = st.columns(3)
    age = b1.number_input("Age", 0, 120, int(d["age"]))
    member = b2.selectbox("Club member status", meta["categories"]["club_member_status"])
    news = b3.selectbox("Fashion news frequency", meta["categories"]["fashion_news_frequency"])

    c1, c2, c3 = st.columns(3)
    rows = c1.number_input("Transaction rows (365d)", 0, 10_000, int(d["transaction_rows_365d"]))
    days = c1.number_input("Purchase days (365d)", 0, 365, int(d["purchase_days_365d"]))
    spend = c2.number_input("Total spend (365d)", 0.0, 1e6, float(d["total_spend_365d"]), format="%.4f")
    arts = c2.number_input("Unique articles (365d)", 0, 10_000, int(d["unique_articles_365d"]))
    rec = c2.number_input("Recency (days since last purchase)", 0, 365, int(d["recency_days"]))
    ch1 = c3.number_input("Channel 1 rows (365d)", 0, 10_000, int(d["channel_1_rows_365d"]))
    ch2 = c3.number_input("Channel 2 rows (365d)", 0, 10_000, int(d["channel_2_rows_365d"]))

    current_row = pd.DataFrame([{
        "customer_id": cust_id.strip() or "customer",
        "snapshot_date": month.isoformat(),
        "age": age, "club_member_status": member, "fashion_news_frequency": news,
        "transaction_rows_365d": rows, "purchase_days_365d": days,
        "total_spend_365d": spend, "unique_articles_365d": arts, "recency_days": rec,
        "channel_1_rows_365d": ch1, "channel_2_rows_365d": ch2,
    }])

    full = attach_history(current_row, history)
    n_prev = len(full) - 1
    if history is None:
        st.info("No history file → only purchase and repeat predictions.")
    elif n_prev >= 2:
        st.success("✅ Found the previous 2 months in history → customer value will be calculated.")
    else:
        st.info(
            "ℹ️ No 2-month history found for this customer and month "
            "→ only purchase and repeat predictions."
        )

    if st.button("Predict", type="primary"):
        r = pred.predict_snapshots(full).iloc[0]
        m1, m2, m3 = st.columns(3)
        m1.metric("Purchase probability", f"{r['purchase_probability']:.1%}")
        m1.write("✅ Likely to buy" if r["will_purchase_30d"] else "❌ Unlikely to buy")
        if pd.isna(r["expected_value_30d"]):
            m2.metric("Expected value (30d)", "—")
            m2.caption("Needs the previous 2 months in history")
        else:
            m2.metric("Expected value (30d)", f"{r['expected_value_30d']:.4f}")
            if pd.notna(r["value_if_purchase"]):
                m2.caption(
                    f"P(buy)={r['value_stage1_probability']:.1%} × "
                    f"value if buys={r['value_if_purchase']:.4f}"
                )
        m3.metric("Repeat probability", f"{r['repeat_probability']:.1%}")
        m3.write("🔁 Likely to repeat" if r["will_repeat_30d"] else "➖ Unlikely to repeat")

# ------------------------------------------------------------------- batch
with tab_batch:
    st.write(
        "Upload a CSV with **one row per customer** for the **current month**. "
        "The previous 2 months are loaded from history automatically (if available). "
        "Required columns: `customer_id`, `snapshot_date` (e.g. 2026-11-01) and the features below."
    )
    st.code(", ".join(["customer_id", "snapshot_date"] + pred.features))

    tmpl = pd.DataFrame([{
        "customer_id": "c1", "snapshot_date": default_month.isoformat(),
        **{c: d[c] for c in pred.num}, **{c: meta["categories"][c][0] for c in pred.cat},
    }])
    st.download_button("Download CSV template", tmpl.to_csv(index=False).encode(), "template.csv", "text/csv")

    up = st.file_uploader("CSV file", type="csv", key="batch")
    if up is not None:
        data = pd.read_csv(up)

        missing = [c for c in pred.features if c not in data.columns]
        unknown = [c for c in data.columns if c not in pred.features + ["customer_id", "snapshot_date"]]
        if missing:
            st.warning("Missing columns (will be filled with typical values): " + ", ".join(missing))
        if unknown:
            st.info("Ignored columns: " + ", ".join(unknown))
        if "customer_id" not in data.columns or "snapshot_date" not in data.columns:
            st.warning(
                "Without `customer_id` and `snapshot_date`, customer value can't be computed."
            )

        out = pred.predict_snapshots(attach_history(data, history))
        st.dataframe(out, use_container_width=True)
        st.download_button(
            "Download predictions", out.to_csv(index=False).encode(), "predictions.csv", "text/csv"
        )
