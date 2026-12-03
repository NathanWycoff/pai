@echo off
rem Double-click to start the tutor. Needs uv: https://docs.astral.sh/uv/
cd /d "%~dp0"
where uv >nul 2>nul || (
  echo uv is not installed. In PowerShell run:
  echo   powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
  pause & exit /b 1
)
uv run streamlit run app.py
pause
