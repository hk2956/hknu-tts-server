@echo off
set NGINX_PATH=C:\nginx
set SERVER_DIR=%~dp0

start "TTS Server 9001" cmd /k "cd /d %SERVER_DIR% && .venv\Scripts\python.exe tts_server.py --port 9001"
timeout /t 25 /nobreak >nul
start "TTS Server 9002" cmd /k "cd /d %SERVER_DIR% && .venv\Scripts\python.exe tts_server.py --port 9002"
timeout /t 25 /nobreak >nul
start "TTS Server 9003" cmd /k "cd /d %SERVER_DIR% && .venv\Scripts\python.exe tts_server.py --port 9003"
timeout /t 25 /nobreak >nul

cd /d %NGINX_PATH% && nginx.exe -c %SERVER_DIR%nginx\nginx.conf

echo Load balancer : http://localhost:9000
echo TTS Server 1  : http://localhost:9001
echo TTS Server 2  : http://localhost:9002
echo TTS Server 3  : http://localhost:9003
