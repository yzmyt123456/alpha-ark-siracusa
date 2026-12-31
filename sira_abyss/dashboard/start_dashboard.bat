@echo off
title Alpha-Ark Siracusa Live Dashboard (http://127.0.0.1:8787)
echo Starting Alpha-Ark Siracusa Real-Time Dashboard on http://127.0.0.1:8787 ...
start "" http://127.0.0.1:8787
python "%~dp0server.py" --host 127.0.0.1 --port 8787
pause
