@echo off
title PIKTRA GitHub Sync
echo ================================================
echo  PIKTRA sync launcher - this window stays open.
echo ================================================
cmd /k powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0sync_run.ps1"
