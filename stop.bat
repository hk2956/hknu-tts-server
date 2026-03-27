@echo off
echo TTS 서버 종료 중...

REM NGINX 종료
set NGINX_PATH=C:\nginx
cd /d %NGINX_PATH% && nginx.exe -s stop 2>nul

REM Python TTS 서버 프로세스 종료
taskkill /FI "WINDOWTITLE eq TTS Server 9001" /F >nul 2>&1
taskkill /FI "WINDOWTITLE eq TTS Server 9002" /F >nul 2>&1
taskkill /FI "WINDOWTITLE eq TTS Server 9003" /F >nul 2>&1

echo 모든 서버가 종료되었습니다.
pause
