@echo off
title GQ-Proxy
cd /d "%~dp0"
echo Starting GQ-Proxy (GlobalQuake clients on 127.0.0.1:38000, dashboard on http://127.0.0.1:8720/)
python -u -m gqproxy
pause
