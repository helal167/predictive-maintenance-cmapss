# Predictive Maintenance Dashboard — NASA C-MAPSS FD001

Hebrew (right-to-left) Streamlit dashboard for a turbofan-engine fleet. It replays the 100 test engines cycle by cycle,
raises **watch** (yellow) and **alert** (red) states, keeps an alert open until a technician acknowledges it (**Latch**),
explains every alert with **exact SHAP values**, sends an **e-mail** message ("expected failure in X cycles because of Y"),
and records technician **feedback** (correct alert / false alarm).

Final-year project · Students: סאאיד ק'זל, הלאל עאמר · Supervisor: מר רגא שמא

## Models (frozen, no training in the app)
| Purpose | Files | Source |
|---|---|---|
| Alert (probability of failure within 30 cycles) | `models/preprocessing.joblib`, `models/LogisticRegression.joblib` | Stage 6 / step 2, config SHA-256 `38705dca…` (`models/stage5_frozen_config.json`) |
| Remaining useful life (RUL) | `models/C1_RandomForest_regressor.joblib` + `models/rul_feature_cols.json`, `models/rul_minmax_scaler.joblib` | Stage 4 (Random Forest regressor, test RMSE 18.24) |
| SHAP background, watch threshold | `models/shap_background.json`, `models/watch_threshold.json` | `tools/build_reference.py` (training data only) |

Frozen alert rule: calibrated probability ≥ **0.97** (k = 1). The watch threshold was chosen on development
out-of-fold predictions only and is informational; it does not change the frozen rule.

## Run
```bash
python -m venv .venv
.venv\Scripts\activate            # Windows  (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
python tools/build_reference.py   # once: builds the SHAP background and the watch threshold, checks the pipeline
streamlit run app.py
```

## E-mail alerts
Copy `.streamlit/secrets.toml.example` to `.streamlit/secrets.toml` and fill in the SMTP details
(for Gmail use an **App Password**, not the account password). `secrets.toml` is in `.gitignore`.
Without it the app runs in demo mode: every alert message is shown in the app and saved to `outbox/`.
Use **"שלח מייל בדיקה"** in the "התרעות ויומן" tab to test delivery.

## Screens
| Tab | What it does |
|---|---|
| מסך צי | KPIs, all engines coloured by state and sorted by urgency, open alerts with acknowledge / handled / false-alarm / checked |
| מנוע | probability over time with thresholds, RUL range with a warning, SHAP explanation, the alert message |
| התרעות ויומן | full alert log (CSV export), outbox, test e-mail |
| חיזוי על נתונים חדשים | upload an engine history (C-MAPSS format) or edit the last cycle's sensor values and predict |
| ביצועי המודל | Accuracy, ROC-AUC, PR-AUC, F1, Precision, Recall, RUL RMSE, goals table, feature importance, feedback |

## Data
`data/train_FD001.txt`, `data/test_FD001.txt`, `data/RUL_FD001.txt` from Kaggle `behrad3d/nasa-cmaps` (CC0).
