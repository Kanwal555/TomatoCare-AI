@echo off
cd /d "%~dp0"
call .venv\Scripts\activate
set GIT_PYTHON_REFRESH=quiet
start "MLflow UI" /min cmd /c "mlflow ui --backend-store-uri sqlite:///mlflow.db"
streamlit run app.py
