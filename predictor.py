"""Shared inference logic — used by both the FastAPI service and the Streamlit app.

Models 1 & 3 use the customer's LATEST monthly snapshot.
Model 2 (customer value) needs 3 CONSECUTIVE monthly snapshots ending at the latest one;
the 2 previous months can come automatically from a history file (artifacts/history.csv.gz).
"""
import json
import math
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ART_DIR = Path(__file__).parent / "artifacts"


def _unpack(spec, art_dir: Path):
    if spec is None:
        return None
    if "obj" in spec:
        return spec["obj"]
    from xgboost import XGBClassifier, XGBRegressor

    est = XGBClassifier() if spec["xgb"] == "classifier" else XGBRegressor()
    est.load_model(str(art_dir / spec["file"]))
    return est


def _prob1(model, Xp):
    classes = list(getattr(model, "classes_", [0, 1]))
    return model.predict_proba(Xp)[:, classes.index(1)]


def build_sequence_row(window: pd.DataFrame, num, cat, trend) -> dict:
    """window = 3 consecutive monthly snapshots (oldest -> latest). Same logic as the notebook."""
    cur_date = window.iloc[-1]["snapshot_date"]
    row = {
        "snapshot_month_num": int(cur_date.year * 12 + cur_date.month),
        "snapshot_month_sin": float(np.sin(2 * np.pi * cur_date.month / 12)),
        "snapshot_month_cos": float(np.cos(2 * np.pi * cur_date.month / 12)),
    }
    for lag, (_, r) in zip((2, 1, 0), window.iterrows()):
        for f in num + cat:
            row[f"{f}_t_minus_{lag}"] = r[f]
    for f in trend:
        oldest = pd.to_numeric(window.iloc[0][f], errors="coerce")
        prev = pd.to_numeric(window.iloc[1][f], errors="coerce")
        cur = pd.to_numeric(window.iloc[2][f], errors="coerce")
        row[f"{f}_change_last_month"] = cur - prev
        row[f"{f}_change_3_months"] = cur - oldest
    return row


class Predictor:
    def __init__(self, art_dir: Path = ART_DIR):
        self.meta = json.loads((art_dir / "metadata.json").read_text())
        self.num = self.meta["numerical_features"]
        self.cat = self.meta["categorical_features"]
        self.features = self.num + self.cat
        self.trend = self.meta["trend_features"]
        self.temporal = self.meta["temporal_features"]
        self.t1 = self.meta["thresholds"]["model1"]
        self.t3 = self.meta["thresholds"]["model3"]

        m1 = joblib.load(art_dir / "model1_purchase.joblib")
        self.m1_pre, self.m1 = m1["preprocessor"], _unpack(m1["model"], art_dir)

        m3 = joblib.load(art_dir / "model3_repeat.joblib")
        self.m3_pre, self.m3 = m3["preprocessor"], _unpack(m3["model"], art_dir)

        m2 = joblib.load(art_dir / "model2_value.joblib")
        self.m2_mode = m2["mode"]
        self.m2_pre = m2["preprocessor"]
        self.m2_log1p = m2.get("log1p", False)
        self.m2_reg = _unpack(m2.get("regressor"), art_dir)
        self.m2_clf = _unpack(m2.get("classifier"), art_dir)
        self.m2_const = m2.get("constant_prob")
        self.m2_cond = _unpack(m2.get("conditional"), art_dir)

    # ---------- preparation ----------
    def _derive(self, df: pd.DataFrame) -> pd.DataFrame:
        for c in self.features:
            if c not in df.columns:
                df[c] = np.nan
        for c in self.num:
            df[c] = pd.to_numeric(df[c], errors="coerce")

        rows = df["transaction_rows_365d"]
        m = df["avg_row_price_365d"].isna() & (rows > 0)
        df.loc[m, "avg_row_price_365d"] = df.loc[m, "total_spend_365d"] / rows[m]

        ch_total = df["channel_1_rows_365d"] + df["channel_2_rows_365d"]
        m = df["channel_1_ratio_365d"].isna() & (ch_total > 0)
        df.loc[m, "channel_1_ratio_365d"] = df.loc[m, "channel_1_rows_365d"] / ch_total[m]

        for c in self.cat:
            s = df[c].astype(object)
            df[c] = s.where(s.notna(), np.nan)
        return df

    # ---------- Model 2 ----------
    def _predict_m2(self, seq_df: pd.DataFrame):
        Xp = self.m2_pre.transform(seq_df[self.temporal])
        n = len(seq_df)
        p_stage = np.full(n, np.nan)
        cond = np.full(n, np.nan)
        if self.m2_mode == "single":
            pred = self.m2_reg.predict(Xp)
            if self.m2_log1p:
                pred = np.expm1(pred)
            expected = np.maximum(pred, 0)
        else:
            p_stage = (
                _prob1(self.m2_clf, Xp) if self.m2_clf is not None
                else np.full(n, float(self.m2_const))
            )
            cond = np.maximum(np.expm1(self.m2_cond.predict(Xp)), 0)
            expected = p_stage * cond
        return expected, p_stage, cond

    # ---------- main entry ----------
    def predict_snapshots(self, snapshots: pd.DataFrame) -> pd.DataFrame:
        """snapshots: one row per customer-month (customer_id, snapshot_date + features).
        Returns one row per customer (based on the latest snapshot)."""
        df = snapshots.copy()
        if "customer_id" not in df.columns:
            df["customer_id"] = np.arange(len(df))
        if "snapshot_date" not in df.columns:
            df["snapshot_date"] = pd.NaT
        df["snapshot_date"] = pd.to_datetime(df["snapshot_date"], errors="coerce")
        df = self._derive(df)
        df = df.sort_values(["customer_id", "snapshot_date"], kind="stable")

        latest = df.groupby("customer_id", sort=False).tail(1).reset_index(drop=True)
        X = latest[self.features]

        p1 = _prob1(self.m1, self.m1_pre.transform(X))
        p3 = _prob1(self.m3, self.m3_pre.transform(X))

        # --- Model 2: needs 3 consecutive months ending at the latest snapshot ---
        pos = {cid: i for i, cid in enumerate(latest["customer_id"])}
        seq_rows, seq_pos = [], []
        for cid, g in df.groupby("customer_id", sort=False):
            if len(g) < 3 or g["snapshot_date"].tail(3).isna().any():
                continue
            w = g.tail(3)
            mn = (w["snapshot_date"].dt.year * 12 + w["snapshot_date"].dt.month).to_numpy()
            if mn[1] - mn[0] == 1 and mn[2] - mn[1] == 1:
                seq_rows.append(build_sequence_row(w, self.num, self.cat, self.trend))
                seq_pos.append(pos[cid])

        n = len(latest)
        expected = np.full(n, np.nan)
        p_stage = np.full(n, np.nan)
        cond = np.full(n, np.nan)
        if seq_rows:
            seq_df = pd.DataFrame(seq_rows)
            for c in self.temporal:
                if c not in seq_df.columns:
                    seq_df[c] = np.nan
            for c in seq_df.columns:
                if seq_df[c].dtype == object:
                    seq_df[c] = seq_df[c].where(seq_df[c].notna(), np.nan)
            e, ps, cd = self._predict_m2(seq_df)
            expected[seq_pos], p_stage[seq_pos], cond[seq_pos] = e, ps, cd

        out = pd.DataFrame(
            {
                "customer_id": latest["customer_id"],
                "snapshot_date": latest["snapshot_date"].dt.strftime("%Y-%m-%d"),
                "purchase_probability": np.round(p1, 4),
                "will_purchase_30d": p1 >= self.t1,
                "expected_value_30d": np.round(expected, 4),
                "value_if_purchase": np.round(cond, 4),
                "value_stage1_probability": np.round(p_stage, 4),
                "repeat_probability": np.round(p3, 4),
                "will_repeat_30d": p3 >= self.t3,
            }
        )
        out["value_note"] = np.where(
            np.isnan(expected), "needs 3 consecutive monthly snapshots", ""
        )
        return out

    def predict_records(self, customers: list[dict]) -> list[dict]:
        """customers: [{"customer_id": "...", "snapshots": [{snapshot_date, ...features}, ...]}]"""
        rows = []
        for i, c in enumerate(customers):
            cid = c.get("customer_id") or f"customer_{i}"
            for s in c["snapshots"]:
                rows.append({**s, "customer_id": cid})
        res = self.predict_snapshots(pd.DataFrame(rows))
        res = res.astype(object).where(res.notna(), None)
        out = []
        for r in res.to_dict("records"):
            out.append(
                {
                    k: (v.item() if hasattr(v, "item") else v)
                    for k, v in r.items()
                    if not (isinstance(v, float) and math.isnan(v))
                }
            )
        return out


# ====================================================================
# History support: the user enters only the CURRENT month, the previous
# 2 months are looked up from a history file when available.
# ====================================================================
HISTORY_FILE = ART_DIR / "history.csv.gz"


def month_start(s):
    """Series of dates -> Series of month-start Timestamps."""
    return pd.to_datetime(s, errors="coerce").dt.to_period("M").dt.to_timestamp()


def load_history(source=None):
    """source: path or uploaded file (CSV / CSV.GZ). None -> bundled artifacts/history.csv.gz.
    Returns a DataFrame, or None if no history is available."""
    if source is None:
        if not HISTORY_FILE.exists():
            return None
        source = HISTORY_FILE
    name = str(getattr(source, "name", source))
    h = pd.read_csv(source, compression="gzip" if name.endswith(".gz") else "infer")
    if not {"customer_id", "snapshot_date"}.issubset(h.columns):
        raise ValueError("History file needs the columns: customer_id, snapshot_date")
    h["customer_id"] = h["customer_id"].astype(str)
    h["snapshot_date"] = month_start(h["snapshot_date"])
    h = h.dropna(subset=["snapshot_date"])
    h = h.drop_duplicates(["customer_id", "snapshot_date"], keep="last")
    return h.reset_index(drop=True)


def attach_history(data: pd.DataFrame, history, n_prev: int = 2) -> pd.DataFrame:
    """For every customer in `data` (its latest month = current month), add the previous
    `n_prev` months found in `history`. Rows in `data` override history rows."""
    d = data.copy()
    if history is None or "customer_id" not in d.columns or "snapshot_date" not in d.columns:
        return d
    d["customer_id"] = d["customer_id"].astype(str)
    d["snapshot_date"] = month_start(d["snapshot_date"])
    cur = d.groupby("customer_id")["snapshot_date"].max()
    cur_m = cur.dt.year * 12 + cur.dt.month
    h = history[history["customer_id"].isin(cur.index)].copy()
    if h.empty:
        return d
    h_m = h["snapshot_date"].dt.year * 12 + h["snapshot_date"].dt.month
    c_m = h["customer_id"].map(cur_m)
    h = h[(h_m < c_m) & (h_m >= c_m - n_prev)]
    out = pd.concat([h, d], ignore_index=True)
    return out.drop_duplicates(["customer_id", "snapshot_date"], keep="last").reset_index(drop=True)
