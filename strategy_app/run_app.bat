@echo off
rem Launch Strategy Lab from the repo root so .streamlit\config.toml (localhost only) is picked up.
cd /d "%~dp0.."
python -m streamlit run strategy_app\app.py
