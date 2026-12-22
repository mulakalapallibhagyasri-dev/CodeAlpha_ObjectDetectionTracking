@echo off
cd /d "%~dp0"
if not exist venv python -m venv venv
call venv\Scripts\activate
pip install -r requirements.txt
rem Webcam by default. For a video file: run.bat --source video.mp4
python detect_track.py %*
pause
