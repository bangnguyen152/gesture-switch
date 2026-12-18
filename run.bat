@echo off
cd /d "%~dp0"
uv run --no-sync gesture-switch %*
