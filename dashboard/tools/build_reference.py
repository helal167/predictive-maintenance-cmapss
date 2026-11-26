"""One-off preparation (run once, before the dashboard):
  1. SHAP background  = mean of the scaled TRAINING features (frozen preprocessing)  -> models/shap_background.json
  2. "Watch" threshold = chosen on DEVELOPMENT out-of-fold predictions only           -> models/watch_threshold.json
     Pre-declared rule: the smallest threshold in 0.05..0.95 for which at most 2% of the 100 training engines
     first enter "watch" more than 60 cycles before failure. Informational only; the frozen alert rule is unchanged.
  3. Pipeline check on the test set: reproduce the known Stage-6 numbers (no model is fitted on test data).
"""
import json
import os
import sys

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import MinMaxScaler

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from core.pipeline import (DATA, MODELS, DROP_SENSORS, Models, engineer, read_cmapss, ALERT_THR)  # noqa: E402

M = Models()
print("frozen config SHA ok:", M.config_ok)

# training data with RUL
tr = read_cmapss(os.path.join(DATA, "train_FD001.txt"))
tr["RUL"] = tr["unit_id"].map(tr.groupby("unit_id")["time_cycle"].max()) - tr["time_cycle"]
tr_raw = tr.drop(columns=DROP_SENSORS)

# 1) SHAP background
eng = engineer(tr_raw, M.max_cycle)
Xall = M.scaler.transform(eng[M.fc])
json.dump({"mean_scaled_features": Xall.mean(axis=0).tolist(), "n_rows": int(len(Xall)),
           "source": "train_FD001, frozen preprocessing.joblib"}, open(os.path.join(MODELS, "shap_background.json"), "w"))
print("background saved")

# 2) development OOF of the frozen LogReg recipe (Step-2 harness: outer GroupKFold(5), Platt on inner GroupKFold(3))
def lr_maker():
    return LogisticRegression(max_iter=3000, C=1.0, random_state=42, class_weight="balanced")

def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6); return np.log(p / (1 - p))

def prep(raw_tr, raw_va):
    mc = int(raw_tr["time_cycle"].max())
    a, b = engineer(raw_tr.copy(), mc), engineer(raw_va.copy(), mc)
    sc = MinMaxScaler().fit(a[M.fc]); return a, b, sc.transform(a[M.fc]), sc.transform(b[M.fc])

oof = []
for k, (ia, ib) in enumerate(GroupKFold(5).split(tr_raw, groups=tr_raw["unit_id"]), 1):
    a, b, Xa, Xb = prep(tr_raw.iloc[ia], tr_raw.iloc[ib])
    ya = (a["RUL"] <= 30).astype(int).values
    p = lr_maker().fit(Xa, ya).predict_proba(Xb)[:, 1]
    inner = np.zeros(len(ya))
    for c, d in GroupKFold(3).split(Xa, ya, a["unit_id"].values):
        inner[d] = lr_maker().fit(Xa[c], ya[c]).predict_proba(Xa[d])[:, 1]
    cal = LogisticRegression(C=1e6, max_iter=1000).fit(logit(inner)[:, None], ya)
    oof.append(pd.DataFrame({"unit_id": b["unit_id"].values, "RUL": b["RUL"].values,
                             "p": cal.predict_proba(logit(p)[:, None])[:, 1]}))
    print("fold", k)
oof = pd.concat(oof)

def first_cross(df, thr):
    hit = df[df["p"] >= thr].sort_values("RUL", ascending=False).groupby("unit_id").head(1)
    return hit.set_index("unit_id")["RUL"].reindex(sorted(df["unit_id"].unique()))

chk = first_cross(oof, ALERT_THR)
print(f"check vs Step 2 (alert 0.97): on-time {int(((chk >= 5) & (chk <= 30)).sum())}/100, median lead {chk.median()}")
rows = []
for thr in np.round(np.arange(0.05, 0.951, 0.05), 2):
    f = first_cross(oof, thr)
    rows.append({"thr": float(thr), "early_gt60": int((f > 60).sum()), "median_lead": float(f.median()),
                 "missed": int(f.isna().sum())})
grid = pd.DataFrame(rows)
ok = grid[grid["early_gt60"] <= 2]
WATCH = float(ok["thr"].min())
sel = grid[grid["thr"] == WATCH].iloc[0]
json.dump({"watch_threshold": WATCH, "rule": "smallest thr in 0.05..0.95 with <=2% of dev engines entering watch at RUL>60",
           "dev_median_lead_watch": sel["median_lead"], "dev_engines_watch_gt60": int(sel["early_gt60"]),
           "grid": rows, "data": "train_FD001 out-of-fold only"}, open(os.path.join(MODELS, "watch_threshold.json"), "w"), indent=2)
print(grid.to_string(index=False)); print("WATCH threshold =", WATCH, "| dev median lead", sel["median_lead"])

# 3) pipeline check on the test set (scoring only)
from core.pipeline import load_test_set  # noqa: E402
te = load_test_set()
sc, _ = M.score_all(te.drop(columns=["RUL_true"]))
sc = sc.merge(te[["unit_id", "time_cycle", "RUL_true"]], on=["unit_id", "time_cycle"])
y = (sc["RUL_true"] <= 30).astype(int)
first = sc[sc["prob"] >= ALERT_THR].groupby("unit_id")["RUL_true"].max()
last = sc.sort_values("time_cycle").groupby("unit_id").tail(1)
rmse = float(np.sqrt(np.mean((last["rul_pred"].values - last["RUL_true"].values) ** 2)))
print(f"test check: ROC-AUC {roc_auc_score(y, sc['prob']):.3f} (expected 0.989) | engines alerted {len(first)} "
      f"on time {int(((first >= 5) & (first <= 30)).sum())} (expected 9) | RUL RMSE {rmse:.2f} (expected 18.24)")
