@echo off
rem Abre el animador en el navegador. Usa el python del PATH (o el de tu venv si lo activas antes).
cd /d "%~dp0"
start "" http://127.0.0.1:8790
python app.py
