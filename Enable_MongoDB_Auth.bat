@echo off
:: Run as Administrator to enforce mandatory SCRAM-SHA-256 authentication on local MongoDB
set CFG="C:\Program Files\MongoDB\Server\9.0\bin\mongod.cfg"
powershell -NoProfile -ExecutionPolicy Bypass -Command "$p = 'C:\Program Files\MongoDB\Server\9.0\bin\mongod.cfg'; $c = Get-Content $p -Raw; if ($c -match '#security:') { $c = $c -replace '#security:', \"security:`r`n  authorization: enabled\" } elseif ($c -notmatch 'authorization:\s*enabled') { $c += \"`r`nsecurity:`r`n  authorization: enabled`r`n\" }; Set-Content -Path $p -Value $c -Encoding UTF8; Restart-Service MongoDB"
if errorlevel 1 (
    echo Failed. Please right-click and choose "Run as administrator".
) else (
    echo MongoDB authorization enabled and service restarted!
)
pause
