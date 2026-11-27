@echo off
chcp 65001 >nul
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo Creating environment - first run only, a few minutes...
  py -3.12 -m venv .venv || goto :err
  ".venv\Scripts\python.exe" -m pip install -r requirements.txt || goto :err
)
if not exist "models\shap_background.json" ".venv\Scripts\python.exe" tools\build_reference.py
".venv\Scripts\python.exe" -m streamlit run app.py
goto :eof
:err
echo Setup failed. Python 3.12 is required (py -3.12).
pause
