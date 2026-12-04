# Predictive Maintenance for Turbofan Engines (NASA C-MAPSS FD001)

Final-year project — **מערכת תחזוקה חזויה למכונות תעשייתיות באמצעות למידת מכונה**
Students: סאאיד ק'זל, הלאל עאמר · Supervisor: מר רגא שמא

The system predicts, for every operating cycle of every engine, the probability of failure within the next 30 cycles,
raises alerts with an explanation, estimates the remaining useful life (RUL), and presents everything in an English/Hebrew
Streamlit dashboard with Slack alerts, an alert log and technician feedback.

**Live demo:** https://cmapss-maintenance-dashboard.streamlit.app — no install needed (Streamlit Community Cloud;
same results as the local app. Without a Slack webhook in the app's secrets, alerts are kept in the in-app log).
The interface is in English by default; switch to Hebrew in the sidebar, or open https://cmapss-maintenance-dashboard.streamlit.app/?lang=he

## Repository
| Folder | Content |
|---|---|
| `dashboard/` | Streamlit app (`app.py`), inference pipeline (`core/`), frozen models (`models/`), data (`data/`), setup tool (`tools/`) — see `dashboard/README.md` |
| `notebooks/` | The 9 Kaggle notebooks, in run order (below) |
| `docs/` | User Guide (Hebrew), customer requirements specification (Hebrew) |

## Quick start
```bash
cd dashboard
py -3.12 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe tools/build_reference.py
.venv\Scripts\python.exe -m streamlit run app.py
```

## Notebooks (run order, Kaggle)
1. `Notebook_Stage3_Stage4_CMAPSS_fixed.ipynb` — data preparation, leak-free cross-validation, models
2. `Stage5_Step2_Decisions.ipynb` — model, calibration and alert-rule selection; frozen configuration (SHA-256 `38705dca…`)
3. `Stage5_Step2b_Backtest.ipynb` — engine-level backtest on development data
4. `Stage5_Step3_Baselines.ipynb` — baselines (time-based, z-score, single sensor)
5. `Stage5_Step4_Test.ipynb` — the single run on the test set
6. `Stage5_Step4_Record.ipynb` — run record (SHA-256 of all outputs)
7. `Stage5_Step5_Analysis_v2.ipynb` — verification, case studies, operational value
8. `Stage5_Step6_RUL_Test.ipynb` — RUL vs `RUL_FD001.txt` (single run)
9. `Stage5_Step7_Calibration_Gap.ipynb` — calibration isolation gap (development data only)

## Key results (test set)
| Metric | Value |
|---|---|
| ROC-AUC | 0.989 |
| PR-AUC | 0.801 |
| Precision / Recall / F1 (cycle level, threshold 0.97) | 1.000 / 0.111 / 0.201 |
| False alarms | 0 of 12,764 healthy cycles |
| RUL RMSE (last cycle, true RUL) | 18.24 (95% CI 15.24–21.14) |

## Data
NASA C-MAPSS FD001, via Kaggle `behrad3d/nasa-cmaps` (CC0).
