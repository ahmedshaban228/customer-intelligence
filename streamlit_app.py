"""Streamlit dashboard.  Run:  streamlit run streamlit_app.py"""
import pandas as pd
import streamlit as st

from predictor import Predictor

st.set_page_config(page_title="Customer Intelligence", page_icon="🛍️", layout="wide")


@st.cache_resource
def load_predictor():
    return Predictor()


pred = load_predictor()
meta = pred.meta
d = meta["numeric_defaults"]

st.title("🛍️ E-Commerce Customer Intelligence Platform")
st.caption("Purchase prediction • Customer value • Repeat purchase — next 30 days")

tab_single, tab_batch = st.tabs(["Single customer", "Batch (CSV)"])

# ------------------------------------------------------------------ single
with tab_single:
    c1, c2, c3 = st.columns(3)
    with c1:
        age = st.number_input("Age", 0, 120, int(d["age"]))
        member = st.selectbox("Club member status", meta["categories"]["club_member_status"])
        news = st.selectbox("Fashion news frequency", meta["categories"]["fashion_news_frequency"])
        recency = st.number_input("Recency (days since last purchase)", 0, 365, int(d["recency_days"]))
    with c2:
        rows = st.number_input("Transaction rows (365d)", 0, 10_000, int(d["transaction_rows_365d"]))
        days = st.number_input("Purchase days (365d)", 0, 365, int(d["purchase_days_365d"]))
        spend = st.number_input("Total spend (365d)", 0.0, 1e6, float(d["total_spend_365d"]), format="%.4f")
        articles = st.number_input("Unique articles (365d)", 0, 10_000, int(d["unique_articles_365d"]))
    with c3:
        ch1 = st.number_input("Channel 1 rows (365d)", 0, 10_000, int(d["channel_1_rows_365d"]))
        ch2 = st.number_input("Channel 2 rows (365d)", 0, 10_000, int(d["channel_2_rows_365d"]))

    if st.button("Predict", type="primary"):
        r = pred.predict([{
            "age": age, "club_member_status": member, "fashion_news_frequency": news,
            "transaction_rows_365d": rows, "purchase_days_365d": days,
            "total_spend_365d": spend, "unique_articles_365d": articles,
            "recency_days": recency, "channel_1_rows_365d": ch1, "channel_2_rows_365d": ch2,
        }])[0]

        m1, m2, m3 = st.columns(3)
        m1.metric("Purchase probability", f"{r['purchase_probability']:.1%}")
        m1.write("✅ Likely to buy" if r["will_purchase_30d"] else "❌ Unlikely to buy")
        m2.metric("Expected value (30d)", f"{r['expected_value_30d']:.4f}")
        m2.caption(f"P(buy)={r['value_stage1_probability']:.1%} × value if buys={r['value_if_purchase']:.4f}")
        m3.metric("Repeat probability", f"{r['repeat_probability']:.1%}")
        m3.write("🔁 Likely to repeat" if r["will_repeat_30d"] else "➖ Unlikely to repeat")

# ------------------------------------------------------------------- batch
with tab_batch:
    st.write("ارفع CSV فيه الأعمدة دي (الناقص بيتعوّض بالـ median):")
    st.code(", ".join(pred.features))
    up = st.file_uploader("CSV file", type="csv")
    if up is not None:
        data = pd.read_csv(up)
        out = pd.DataFrame(pred.predict(data.to_dict("records")))
        res = pd.concat([data.reset_index(drop=True), out], axis=1)
        st.dataframe(res, use_container_width=True)
        st.download_button(
            "Download predictions", res.to_csv(index=False).encode(), "predictions.csv", "text/csv"
        )
