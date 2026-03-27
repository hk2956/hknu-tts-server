@echo off
echo TTS 로드밸런서 시작 중...

REM NGINX 경로 설정 (설치 경로에 맞게 수정)
set NGINX_PATH=C:\nginx

REM TTS 서버 3개 실행 (각각 별도 창)
start "TTS Server 9001" cmd /k "cd /d %~dp0 && .venv\Scripts\python.exe tts_server.py --port 9001"
timeout /t 2 /nobreak >nul
start "TTS Server 9002" cmd /k "cd /d %~dp0 && .venv\Scripts\python.exe tts_server.py --port 9002"
timeout /t 2 /nobreak >nul
start "TTS Server 9003" cmd /k "cd /d %~dp0 && .venv\Scripts\python.exe tts_server.py --port 9003"

REM NGINX 실행
echo NGINX 시작 중...
start "NGINX" cmd /k "cd /d %NGINX_PATH% && nginx.exe -c %~dp0nginx\nginx.conf"

echo.
echo 서버 시작 완료!
echo   로드밸런서 : http://localhost:9000
echo   TTS 서버 1 : http://localhost:9001
echo   TTS 서버 2 : http://localhost:9002
echo   TTS 서버 3 : http://localhost:9003
echo.
pause
