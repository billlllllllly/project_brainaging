@echo off
chcp 65001 >nul
cd /d "%~dp0.."
python -X utf8 src\serve_coupling_dashboard.py --open
pause
