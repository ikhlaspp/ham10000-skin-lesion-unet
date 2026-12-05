@echo off
cd /d "%~dp0"
echo Menjalankan DermaSeg Studio di http://127.0.0.1:8000 ...
.\.venv\Scripts\python.exe web\app.py
pause
