"""Inference pipeline for the dashboard.

Uses ONLY the frozen artifacts (no training):
  * alert model  : models/preprocessing.joblib + models/LogisticRegression.joblib (Stage-6 step 2, config SHA 38705dca...)
  * RUL model    : models/C1_RandomForest_regressor.joblib with the Stage-3 global pipeline
                   (models/rul_feature_cols.json + models/rul_minmax_scaler.joblib)
Feature engineering is copied verbatim from the Stage-3 notebook so features match the frozen models.
"""
import json
import os
import hashlib

import joblib
import numpy as np
import pandas as pd

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS = os.path.join(BASE, "models")
DATA = os.path.join(BASE, "data")

# ── Stage-3 constants (verbatim) ──
COLS = (["unit_id", "time_cycle", "op_setting_1", "op_setting_2", "op_setting_3"]
        + [f"sensor_{i}" for i in range(1, 22)])
OP = ["op_setting_1", "op_setting_2", "op_setting_3"]
DROP_SENSORS = ["sensor_1", "sensor_5", "sensor_6", "sensor_10", "sensor_16", "sensor_18", "sensor_19"]
ACTIVE = [f"sensor_{i}" for i in range(1, 22) if f"sensor_{i}" not in DROP_SENSORS]  # 14
ENG_SUFFIX = ("_rmean", "_rstd", "_delta", "_slope")
W = 5
RUL_CAP = 125

FROZEN_CONFIG_SHA = "38705dcac2e210c45c0bf16467fe6cd1519327badfebf34c164305c468dcfce6"
ALERT_THR, ALERT_K = 0.97, 1                      # frozen rule (LogisticRegression)
RUL_DEV_RMSE = 16.28                               # Stage-4 OOF RMSE (development) -> display band

# Readable Hebrew names of the 14 active sensors (C-MAPSS documentation)
SENSOR_HE = {
    "sensor_2": "טמפ' במוצא מדחס נמוך (T24)", "sensor_3": "טמפ' במוצא מדחס גבוה (T30)",
    "sensor_4": "טמפ' במוצא טורבינה נמוכה (T50)", "sensor_7": "לחץ במוצא מדחס גבוה (P30)",
    "sensor_8": "מהירות מאוורר (Nf)", "sensor_9": "מהירות ליבה (Nc)",
    "sensor_11": "לחץ סטטי במוצא מדחס (Ps30)", "sensor_12": "יחס דלק ל-Ps30 (phi)",
    "sensor_13": "מהירות מאוורר מתוקנת (NRf)", "sensor_14": "מהירות ליבה מתוקנת (NRc)",
    "sensor_15": "יחס מעקף (BPR)", "sensor_17": "אנתלפיית דימום (htBleed)",
    "sensor_20": "זרימת קירור טורבינה גבוהה (W31)", "sensor_21": "זרימת קירור טורבינה נמוכה (W32)",
}
SUFFIX_HE = {"_rmean": "ממוצע נע", "_rstd": "תנודתיות", "_delta": "שינוי מהמחזור הקודם", "_slope": "מגמה"}
SENSOR_EN = {
    "sensor_2": "LPC outlet temp. (T24)", "sensor_3": "HPC outlet temp. (T30)",
    "sensor_4": "LPT outlet temp. (T50)", "sensor_7": "HPC outlet pressure (P30)",
    "sensor_8": "Fan speed (Nf)", "sensor_9": "Core speed (Nc)",
    "sensor_11": "HPC outlet static pressure (Ps30)", "sensor_12": "Fuel flow to Ps30 ratio (phi)",
    "sensor_13": "Corrected fan speed (NRf)", "sensor_14": "Corrected core speed (NRc)",
    "sensor_15": "Bypass ratio (BPR)", "sensor_17": "Bleed enthalpy (htBleed)",
    "sensor_20": "HPT coolant bleed (W31)", "sensor_21": "LPT coolant bleed (W32)",
}
SUFFIX_EN = {"_rmean": "rolling mean", "_rstd": "volatility", "_delta": "change from previous cycle", "_slope": "trend"}


def feature_label(f):
    """Human-readable label (Hebrew or English, by the interface language) for an engineered feature."""
    from core.i18n import lang
    en = lang() == "en"
    sensors, suffixes = (SENSOR_EN, SUFFIX_EN) if en else (SENSOR_HE, SUFFIX_HE)
    for suf, name in suffixes.items():
        if f.endswith(suf):
            return f"{sensors.get(f[:-len(suf)], f[:-len(suf)])} — {name}"
    if f in sensors:
        return sensors[f]
    if f == "cycle_norm":
        return "Engine age (cycles)" if en else "גיל המנוע (מחזורים)"
    if f.startswith("op_setting_"):
        return ("Operating setting " if en else "הגדרת הפעלה ") + f[-1]
    return f


# ── Stage-3 feature engineering (verbatim) ──
def _ols_slope(y):
    n = len(y)
    if n < 2:
        return 0.0
    x = np.arange(n, dtype=float)
    xm = x.mean()
    denom = ((x - xm) ** 2).sum()
    if denom == 0:
        return 0.0
    return float(((x - xm) * (y - y.mean())).sum() / denom)


def engineer(df, max_cycle_const):
    df = df.sort_values(["unit_id", "time_cycle"]).reset_index(drop=True)
    g = df.groupby("unit_id")
    feats = {}
    for s in ACTIVE:
        feats[f"{s}_rmean"] = g[s].transform(lambda x: x.rolling(W, min_periods=1).mean())
        feats[f"{s}_rstd"] = g[s].transform(lambda x: x.rolling(W, min_periods=1).std()).fillna(0.0)
        feats[f"{s}_delta"] = g[s].transform(lambda x: x.diff()).fillna(0.0)
        feats[f"{s}_slope"] = g[s].transform(lambda x: x.rolling(W, min_periods=2).apply(_ols_slope, raw=True)).fillna(0.0)
    df = pd.concat([df, pd.DataFrame(feats, index=df.index)], axis=1)
    df["cycle_norm"] = df["time_cycle"] / float(max_cycle_const)
    return df


def _apply_winsor(df, bounds):
    df = df.copy()
    for c, (lo, hi) in bounds.items():
        df[c] = df[c].clip(lo, hi)
    return df


# ── Loading ──
def read_cmapss(path_or_buffer):
    """Read a C-MAPSS style file (26 whitespace- or comma-separated columns, no header) or a CSV with a header."""
    raw = pd.read_csv(path_or_buffer, sep=None, engine="python", header=None)
    if isinstance(raw.iloc[0, 0], str) and not str(raw.iloc[0, 0]).replace(".", "").isdigit():
        raw.columns = raw.iloc[0]; raw = raw.iloc[1:].reset_index(drop=True)
        raw = raw.apply(pd.to_numeric)
        missing = [c for c in COLS if c not in raw.columns and c not in DROP_SENSORS]
        if missing:
            raise ValueError("חסרות עמודות: " + ", ".join(missing))
        return raw
    raw = raw.dropna(axis=1, how="all")
    if raw.shape[1] < len(COLS):
        raise ValueError(f"צפויות {len(COLS)} עמודות (מנוע, מחזור, 3 הגדרות, 21 חיישנים); נמצאו {raw.shape[1]}")
    raw = raw.iloc[:, :len(COLS)]
    raw.columns = COLS
    return raw.apply(pd.to_numeric)


def load_test_set():
    test = read_cmapss(os.path.join(DATA, "test_FD001.txt"))
    rul = pd.read_csv(os.path.join(DATA, "RUL_FD001.txt"), sep=r"\s+", header=None).dropna(axis=1, how="all").iloc[:, 0].values
    last = test.groupby("unit_id")["time_cycle"].max()
    test["RUL_true"] = test["unit_id"].map(dict(zip(range(1, len(rul) + 1), rul))) + (test["unit_id"].map(last) - test["time_cycle"])
    return test


class Models:
    """Frozen alert model + RUL model, with exact linear SHAP for the alert model."""

    def __init__(self):
        cfg_path = os.path.join(MODELS, "stage5_frozen_config.json")
        self.config_sha = hashlib.sha256(open(cfg_path, "rb").read()).hexdigest()
        self.config_ok = self.config_sha == FROZEN_CONFIG_SHA
        pre = joblib.load(os.path.join(MODELS, "preprocessing.joblib"))
        assert pre["winsor_bounds"] is None
        self.scaler, self.max_cycle, self.fc = pre["scaler"], pre["max_cycle_const"], pre["feature_cols"]
        lr = joblib.load(os.path.join(MODELS, "LogisticRegression.joblib"))
        self.lr, self.cal = lr["model"], lr["calibrator"]["model"]
        self.coef = self.lr.coef_.ravel()
        self.background = None                              # mean scaled feature vector (training data), set below
        rfc = json.load(open(os.path.join(MODELS, "rul_feature_cols.json"), encoding="utf-8"))
        self.rul_fc, self.rul_bounds, self.rul_maxc = rfc["feature_cols"], rfc["winsor_bounds"], rfc["max_cycle_const"]
        self.rul_scaler = joblib.load(os.path.join(MODELS, "rul_minmax_scaler.joblib"))
        # same model as Stage 4 (SHA cf2f96cf...), re-saved with xz compression to fit GitHub (<100 MB);
        # predictions are identical (verified single-threaded; multi-threaded differs only by float summation order, 4e-14)
        comp = os.path.join(MODELS, "C1_RandomForest_regressor_compressed.joblib")
        self.rul_model = joblib.load(comp if os.path.exists(comp) else os.path.join(MODELS, "C1_RandomForest_regressor.joblib"))
        bg_path = os.path.join(MODELS, "shap_background.json")
        if os.path.exists(bg_path):
            self.background = np.array(json.load(open(bg_path))["mean_scaled_features"])

    # alert model
    def features(self, raw):
        df = raw.drop(columns=[c for c in DROP_SENSORS if c in raw.columns])
        eng = engineer(df, self.max_cycle)
        X = self.scaler.transform(eng[self.fc])
        return eng, X

    def calibrate(self, p_raw):
        p = np.clip(p_raw, 1e-6, 1 - 1e-6)
        return self.cal.predict_proba(np.log(p / (1 - p))[:, None])[:, 1]

    def predict_proba(self, X):
        return self.calibrate(self.lr.predict_proba(X)[:, 1])

    def shap_values(self, X):
        """Exact SHAP for a linear model (interventional, background = training mean): coef * (x - mean).
        Values are on the model's log-odds scale (before Platt calibration); Platt is monotone, so the ranking holds."""
        bg = self.background if self.background is not None else np.zeros(X.shape[1])
        return self.coef[None, :] * (X - bg[None, :])

    # RUL model (Stage-3 global pipeline: winsorization + MinMax, as trained)
    def rul(self, raw):
        df = raw.drop(columns=[c for c in DROP_SENSORS if c in raw.columns])
        df = _apply_winsor(df, {k: tuple(v) for k, v in self.rul_bounds.items()})
        eng = engineer(df, self.rul_maxc)
        return self.rul_model.predict(self.rul_scaler.transform(eng[self.rul_fc].values))

    def score_all(self, raw, with_rul=True):
        eng, X = self.features(raw)
        out = eng[["unit_id", "time_cycle"]].copy()
        out["prob"] = self.predict_proba(X)
        if with_rul:
            out["rul_pred"] = self.rul(raw.sort_values(["unit_id", "time_cycle"]).reset_index(drop=True))
        return out, X


def rul_band(pred):
    """Display band = point prediction ± 1 development RMSE, floored at 0."""
    lo, hi = max(0.0, pred - RUL_DEV_RMSE), pred + RUL_DEV_RMSE
    return int(round(lo)), int(round(hi))
