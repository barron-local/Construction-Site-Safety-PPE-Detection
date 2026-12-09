@echo off
setlocal

:: Check for Administrator privileges
net session >nul 2>&1
if %errorLevel% neq 0 (
    echo Requesting Administrator privileges...
    powershell -NoProfile -Command "Start-Process -FilePath '%~f0' -Verb RunAs"
    exit /b
)

set "HOSTS_FILE=%SystemRoot%\System32\drivers\etc\hosts"
set "ENTRY=127.0.0.1 ppe.it.com ppe.local"

findstr /C:"ppe.it.com" "%HOSTS_FILE%" >nul 2>&1
if %errorLevel% equ 0 (
    echo [OK] Entry for ppe.it.com already exists in hosts file.
    pause
    exit /b 0
)

:: Remove read-only attribute if set
attrib -r "%HOSTS_FILE%" >nul 2>&1

:: Append entry and verify
powershell -NoProfile -Command "try { Add-Content -Path '%HOSTS_FILE%' -Value \"`n%ENTRY%\" -ErrorAction Stop; Write-Host '[OK] Added: %ENTRY%' } catch { Write-Host '[ERROR] Failed to write hosts file:' $_.Exception.Message; exit 1 }"

pause
