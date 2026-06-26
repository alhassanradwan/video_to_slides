Write-Host "========================================"
Write-Host "Video2Slides - Starting Application"
Write-Host "========================================"
Write-Host ""

# Check if virtual environment exists
if (-not (Test-Path ".venv\Scripts\Activate.ps1")) {
    Write-Host "ERROR: Virtual environment not found!" -ForegroundColor Red
    Write-Host "Please create it first with: python -m venv .venv"
    Write-Host "Then install requirements: .venv\Scripts\pip install -r requirements.txt"
    Read-Host "Press Enter to exit"
    exit 1
}

# Activate virtual environment
Write-Host "Activating virtual environment..."
& ".venv\Scripts\Activate.ps1"

if ($LASTEXITCODE -ne 0) {
    Write-Host "ERROR: Failed to activate virtual environment" -ForegroundColor Red
    Read-Host "Press Enter to exit"
    exit 1
}

Write-Host ""
Write-Host "Starting Gradio application..." -ForegroundColor Green
Write-Host "The app will open in your browser automatically."
Write-Host "Press Ctrl+C to stop the server when done."
Write-Host ""

# Run the app
python app.py

if ($LASTEXITCODE -ne 0) {
    Write-Host ""
    Write-Host "ERROR: Application failed to start!" -ForegroundColor Red
    Read-Host "Press Enter to exit"
}
