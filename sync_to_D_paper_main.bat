@echo off
title Sync Research Papers Project to D:\paper-main
echo ============================================================================
echo Syncing latest changes from GitHub (Ah-Alamgir/paper) to D:\paper-main ...
echo ============================================================================

cd /d "D:\paper-main"

if exist ".git" (
    git pull origin main
    echo.
    echo [SUCCESS] D:\paper-main is now 100%% synced via Git!
) else (
    echo Downloading latest update package from GitHub...
    powershell -NoProfile -Command "$ProgressPreference = 'SilentlyContinue'; Invoke-WebRequest -Uri 'https://github.com/Ah-Alamgir/paper/archive/refs/heads/main.zip' -OutFile 'D:\paper_sync_temp.zip'; Expand-Archive -Path 'D:\paper_sync_temp.zip' -DestinationPath 'D:\paper_sync_temp' -Force; Copy-Item -Path 'D:\paper_sync_temp\paper-main\*' -Destination 'D:\paper-main' -Recurse -Force; Remove-Item 'D:\paper_sync_temp.zip' -Force; Remove-Item 'D:\paper_sync_temp' -Recurse -Force"
    echo.
    echo [SUCCESS] All new files and changes have been synced into D:\paper-main!
)

pause
