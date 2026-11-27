# Predictive Maintenance Dashboard — NASA C-MAPSS FD001

Hebrew (right-to-left) Streamlit dashboard for a turbofan-engine fleet. It replays the 100 test engines cycle by cycle,
raises **watch** (yellow) and **alert** (red) states, keeps an alert open until a technician acknowledges it (**Latch**),
explains every alert with **exact SHAP values**, sends a **Slack** message ("expected failure in X cycles because of Y"),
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
**Windows, easiest:** double-click `הפעל_דאשבורד.bat`. The first run creates `.venv` (Python 3.12) and installs the requirements.

Manually:
```bash
py -3.12 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe tools/build_reference.py   # once: SHAP background + watch threshold, checks the pipeline
.venv\Scripts\python.exe -m streamlit run app.py
```
(Plain `streamlit run app.py` works only when the venv is activated.)

## Slack alerts
Create a Slack **Incoming Webhook** for the maintenance channel (steps in `.streamlit/secrets.toml.example`),
copy that file to `.streamlit/secrets.toml` and paste the webhook URL. `secrets.toml` is in `.gitignore`.
Every new alert is posted to the channel as a formatted message: probability, RUL range, opening cycle and the reason (top SHAP factors).
Without the file the app runs in demo mode: every alert message is shown in the app and saved to `outbox/`.
Use **"שלח הודעת בדיקה ל-Slack"** in the "התרעות ויומן" tab to test delivery. E-mail (SMTP) remains an optional second channel.

## Screens
| Tab | What it does |
|---|---|
| מסך צי | KPIs, all engines coloured by state and sorted by urgency, open alerts with acknowledge / handled / false-alarm / checked |
| מנוע | probability over time with thresholds, RUL range with a warning, SHAP explanation, the alert message |
| התרעות ויומן | full alert log (CSV export), sent messages, Slack test message |
| חיזוי על נתונים חדשים | upload an engine history (C-MAPSS format) or edit the last cycle's sensor values and predict |
| ביצועי המודל | Accuracy, ROC-AUC, PR-AUC, F1, Precision, Recall, RUL RMSE, goals table, feature importance, feedback |

## Data
`data/train_FD001.txt`, `data/test_FD001.txt`, `data/RUL_FD001.txt` from Kaggle `behrad3d/nasa-cmaps` (CC0).
