@echo off
title Caddy Reverse Proxy (HTTPS)
cd /d "%~dp0"

echo ===================================================
echo   Starting Caddy Reverse Proxy
echo   Config: %~dp0Caddyfile
echo ===================================================

caddy run
pause
