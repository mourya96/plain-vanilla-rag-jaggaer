# One-shot setup for the RegsNavyIV RAG system (Windows PowerShell).
# Creates a virtual environment, installs dependencies, and applies the
# RAGAS compatibility shim. Run from the project root:  .\setup.ps1

$ErrorActionPreference = "Stop"

Write-Host "==> Creating virtual environment (venv)..."
if (-not (Test-Path ".\venv")) {
    python -m venv venv
} else {
    Write-Host "    venv already exists, reusing it."
}

$py = ".\venv\Scripts\python.exe"

Write-Host "==> Upgrading pip..."
& $py -m pip install --upgrade pip -q

Write-Host "==> Installing dependencies from requirements.txt..."
& $py -m pip install -r requirements.txt -q

Write-Host "==> Applying RAGAS / langchain-community compatibility shim..."
& $py scripts\fix_ragas_compat.py

Write-Host ""
Write-Host "==> Setup complete." -ForegroundColor Green
Write-Host ""
Write-Host "Next steps:"
Write-Host "  1. Put your Google AI Studio key in .env :  GOOGLE_API_KEY=your_key_here"
Write-Host "  2. Build the index :  $py main.py ingest"
Write-Host "  3. Ask a question  :  $py main.py query ""What are the powers of a Commanding Officer?"""
Write-Host "  4. Run tests       :  $py -m pytest"
