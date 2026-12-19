# TRUETONE One-Command Setup Script (Windows PowerShell)
$ErrorActionPreference = "Stop"

Write-Host "=== 1. Installing Root & Playwright Dependencies ===" -ForegroundColor Cyan
npm install

Write-Host "=== 2. Installing Backend Node Dependencies ===" -ForegroundColor Cyan
Push-Location backend
npm install

Write-Host "=== 3. Setting up Python Virtual Environment & AI/ML Dependencies ===" -ForegroundColor Cyan
if (-not (Test-Path ".venv")) {
    py -m venv .venv
}
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
Pop-Location

Write-Host "=== 4. Installing Frontend Dependencies ===" -ForegroundColor Cyan
Push-Location frontend
npm install
Pop-Location

Write-Host "=== Setup Complete! ===" -ForegroundColor Green
Write-Host "To train/evaluate anti-spoofing model: cd backend; .\.venv\Scripts\python.exe train_anti_spoof.py"
Write-Host "To run backend:  `$env:PATH = `"`$PWD\backend\.venv\Scripts;`$env:PATH`"; cd backend; node server.js"
Write-Host "To run frontend: cd frontend; npm run dev"
