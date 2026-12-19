@echo off
cd /d "%~dp0"
"runtime\python.exe" studio.py
if errorlevel 1 pause
