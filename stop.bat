@echo off
set NGINX_PATH=C:\nginx

echo Stopping NGINX...
cd /d %NGINX_PATH% && nginx.exe -s stop 2>nul

echo Stopping TTS servers...
for %%p in (9001 9002 9003) do (
    for /f "tokens=5" %%i in ('netstat -ano ^| findstr :%%p ^| findstr LISTENING') do (
        taskkill /PID %%i /F >nul 2>&1
    )
)

echo All servers stopped.
pause
