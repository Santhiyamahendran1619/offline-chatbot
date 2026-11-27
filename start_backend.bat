@echo off
title Qwen RAG Assistant - Backend Server
echo ==========================================
echo  Qwen RAG Assistant - FastAPI Backend
echo ==========================================
echo.

:: Find laptop's local IP for reference
echo Your local IP address (use this in Android app):
ipconfig | findstr /i "IPv4"
echo.

echo Starting FastAPI backend on 0.0.0.0:8000 ...
echo Open http://localhost:8000/docs for API documentation
echo.

cd /d "%~dp0"
python -m uvicorn main:app --host 0.0.0.0 --port 8001 --reload

pause
