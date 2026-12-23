$OutputEncoding = [System.Text.Encoding]::UTF8
Write-Host "================================================================" -ForegroundColor Cyan
Write-Host "🎬 Local Video Subtitle Generator 를 실행합니다..." -ForegroundColor Green
Write-Host "================================================================" -ForegroundColor Cyan

Set-Location $PSScriptRoot
if (Test-Path ".\.venv\Scripts\python.exe") {
    & ".\.venv\Scripts\python.exe" -m webapp
} else {
    Write-Error "[ERROR] .venv 가상환경이 발견되지 않았습니다."
}
