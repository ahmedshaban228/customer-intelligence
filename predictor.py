"""Shared inference logic — used by both the FastAPI service and the Streamlit app."""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ART_DIR = Path(__file__).parent / "artifacts"


class Predictor:
    def __init__(self, art_dir: Path = ART_DIR):
        self.meta = json.loads((art_dir / "metadata.json").read_text())
        self.num = self.meta["numerical_features"]
        self.cat = self.meta["categorical_features"]
        self.features = self.num + self.cat
        self.t1 = self.meta["thresholds"]["model1"]
        self.t3 = self.meta["thresholds"]["model3"]

        self.m1 = joblib.load(art_dir / "model1_purchase.joblib")
        self.m2 = joblib.load(art_dir / "model2_value.joblib")
        if self.m2.get("stage1_model") is None:
            from xgboost import XGBClassifier

            xgb = XGBClassifier()
            xgb.load_model(str(art_dir / "model2_xgb.json"))
            self.m2["stage1_model"] = xgb
        self.m3 = joblib.load(art_dir / "model3_repeat.joblib")

    # ---------- feature preparation ----------
    def _prepare(self, records: list[dict]) -> pd.DataFrame:
        df = pd.DataFrame(records)

        for c in self.features:
            if c not in df.columns:
                df[c] = np.nan

        for c in self.num:
            df[c] = pd.to_numeric(df[c], errors="coerce")

        # derived features (لو المستخدم ما بعتهمش)
        rows = df["transaction_rows_365d"]
        mask = df["avg_row_price_365d"].isna() & (rows > 0)
        df.loc[mask, "avg_row_price_365d"] = (
            df.loc[mask, "total_spend_365d"] / rows[mask]
        )

        ch_total = df["channel_1_rows_365d"] + df["channel_2_rows_365d"]
        mask = df["channel_1_ratio_365d"].isna() & (ch_total > 0)
        df.loc[mask, "channel_1_ratio_365d"] = (
            df.loc[mask, "channel_1_rows_365d"] / ch_total[mask]
        )

        for c in self.cat:
            s = df[c].astype(object)
            df[c] = s.where(s.notna(), np.nan)

        return df[self.features]

    # ---------- inference ----------
    def predict(self, records: list[dict]) -> list[dict]:
        X = self._prepare(records)

        # Model 1 — purchase in next 30d
        p1 = self.m1["model"].predict_proba(
            self.m1["preprocessor"].transform(X)
        )[:, 1]

        # Model 2 — two-stage expected value
        p_buy = self.m2["stage1_model"].predict_proba(
            self.m2["stage1_preprocessor"].transform(X)
        )[:, 1]
        cond = np.maximum(
            self.m2["stage2_model"].predict(
                self.m2["stage2_preprocessor"].transform(X)
            ),
            0,
        )
        expected = p_buy * cond

        # Model 3 — repeat purchase (>1 distinct day)
        p3 = self.m3["model"].predict_proba(
            self.m3["preprocessor"].transform(X)
        )[:, 1]

        out = []
        for i in range(len(X)):
            out.append(
                {
                    "purchase_probability": round(float(p1[i]), 4),
                    "will_purchase_30d": bool(p1[i] >= self.t1),
                    "expected_value_30d": round(float(expected[i]), 2),
                    "value_if_purchase": round(float(cond[i]), 2),
                    "value_stage1_probability": round(float(p_buy[i]), 4),
                    "repeat_probability": round(float(p3[i]), 4),
                    "will_repeat_30d": bool(p3[i] >= self.t3),
                }
            )
        return out
