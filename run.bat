@echo off
cd /d "%~dp0"
".venv\Scripts\python.exe" -m src.cli --college-id 25914 --urls https://vit.ac.in --placement-urls https://vit.ac.in/cdc-tracker https://placements-tracker-btech2026.streamlit.app/
pause
