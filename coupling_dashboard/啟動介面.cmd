@echo off
setlocal
cd /d "%~dp0"
if exist "%LocalAppData%\Programs\Python\Python313\python.exe" (
  "%LocalAppData%\Programs\Python\Python313\python.exe" -X utf8 "%~dp0serve_dashboard.py" --open
) else (
  python -X utf8 "%~dp0serve_dashboard.py" --open
)
pause
