"""Streamlit dashboard.  Run:  python -m streamlit run streamlit_app.py"""
import datetime as dt

import pandas as pd
import streamlit as st

from predictor import Predictor

st.set_page_config(page_title="Customer Intelligence", page_icon="🛍️", layout="wide")


@st.cache_resource
def load_predictor():
    return Predictor()


def shift_month(d: dt.date, back: int) -> dt.date:
    y, m = divmod(d.year * 12 + d.month - 1 - back, 12)
    return dt.date(y, m + 1, 1)


pred = load_predictor()
meta = pred.meta
d = meta["numeric_defaults"]

st.title("🛍️ E-Commerce Customer Intelligence Platform")
st.caption("Purchase prediction • Customer value • Repeat purchase — next 30 days")
st.info(
    "Purchase & repeat predictions use the **current month** only. "
    "Customer value needs the **last 3 consecutive months**."
)

tab_single, tab_batch = st.tabs(["Single customer", "Batch (CSV)"])

# ------------------------------------------------------------------ single
with tab_single:
    a1, a2, a3, a4 = st.columns(4)
    age = a1.number_input("Age", 0, 120, int(d["age"]))
    member = a2.selectbox("Club member status", meta["categories"]["club_member_status"])
    news = a3.selectbox("Fashion news frequency", meta["categories"]["fashion_news_frequency"])
    current = a4.date_input("Current month", value=dt.date.today().replace(day=1))
    current = current.replace(day=1)

    has_hist = st.checkbox(
        "I have the previous 2 months too (needed for customer value)", value=True
    )
    n = 3 if has_hist else 1
    titles = ["Month t-2", "Month t-1", "Current month (t)"][-n:]

    snaps = []
    for k, (col, title) in enumerate(zip(st.columns(n), titles)):
        month_date = shift_month(current, n - 1 - k)
        with col:
            st.markdown(f"**{title}** — {month_date:%Y-%m}")
            rows = st.number_input("Transaction rows (365d)", 0, 10_000, int(d["transaction_rows_365d"]), key=f"rows{k}")
            days = st.number_input("Purchase days (365d)", 0, 365, int(d["purchase_days_365d"]), key=f"days{k}")
            spend = st.number_input("Total spend (365d)", 0.0, 1e6, float(d["total_spend_365d"]), format="%.4f", key=f"spend{k}")
            arts = st.number_input("Unique articles (365d)", 0, 10_000, int(d["unique_articles_365d"]), key=f"arts{k}")
            rec = st.number_input("Recency (days since last purchase)", 0, 365, int(d["recency_days"]), key=f"rec{k}")
            ch1 = st.number_input("Channel 1 rows (365d)", 0, 10_000, int(d["channel_1_rows_365d"]), key=f"ch1{k}")
            ch2 = st.number_input("Channel 2 rows (365d)", 0, 10_000, int(d["channel_2_rows_365d"]), key=f"ch2{k}")
        snaps.append({
            "customer_id": "customer", "snapshot_date": month_date.isoformat(),
            "age": age, "club_member_status": member, "fashion_news_frequency": news,
            "transaction_rows_365d": rows, "purchase_days_365d": days,
            "total_spend_365d": spend, "unique_articles_365d": arts, "recency_days": rec,
            "channel_1_rows_365d": ch1, "channel_2_rows_365d": ch2,
        })

    if st.button("Predict", type="primary"):
        r = pred.predict_snapshots(pd.DataFrame(snaps)).iloc[0]
        m1, m2, m3 = st.columns(3)
        m1.metric("Purchase probability", f"{r['purchase_probability']:.1%}")
        m1.write("✅ Likely to buy" if r["will_purchase_30d"] else "❌ Unlikely to buy")
        if pd.isna(r["expected_value_30d"]):
            m2.metric("Expected value (30d)", "—")
            m2.caption("Needs 3 consecutive months of data")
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
        "Upload a CSV with **one row per customer per month**. Required columns: "
        "`customer_id`, `snapshot_date` (e.g. 2026-11-01) and the features below. "
        "Predictions are made from each customer's latest month."
    )
    st.code(", ".join(["customer_id", "snapshot_date"] + pred.features))

    tmpl = pd.DataFrame([
        {"customer_id": "c1", "snapshot_date": shift_month(dt.date.today().replace(day=1), b).isoformat(),
         **{c: d[c] for c in pred.num}, **{c: meta["categories"][c][0] for c in pred.cat}}
        for b in (2, 1, 0)
    ])
    st.download_button("Download CSV template", tmpl.to_csv(index=False).encode(), "template.csv", "text/csv")

    up = st.file_uploader("CSV file", type="csv")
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
                "Without `customer_id` and `snapshot_date`, customer value can't be computed "
                "(it needs 3 consecutive months per customer)."
            )

        out = pred.predict_snapshots(data)
        st.dataframe(out, use_container_width=True)
        st.download_button(
            "Download predictions", out.to_csv(index=False).encode(), "predictions.csv", "text/csv"
        )
