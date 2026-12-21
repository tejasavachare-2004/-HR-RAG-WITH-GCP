param(
    [switch]$SkipModels
)

$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $PSScriptRoot
Set-Location $ProjectRoot

Write-Host "Setting up HR Policy Assistant..."

$python = $null
try {
    $python = (& py -3.11 -c "import sys; print(sys.executable)" 2>$null).Trim()
} catch {}
if (-not $python) {
    $pythonCmd = Get-Command python -ErrorAction SilentlyContinue
    if ($pythonCmd) {
        $python = & python -c "import sys; print(sys.version_info.major); print(sys.version_info.minor); print(sys.executable)"
        $lines = @($python)
        if ($lines[0] -eq "3" -and [int]$lines[1] -ge 11) {
            $python = $lines[2]
        } else {
            $python = $null
        }
    }
}
if (-not $python) {
    throw "Python 3.11 or newer is required."
}

$venv = Join-Path $ProjectRoot ".venv"
if (-not (Test-Path (Join-Path $venv "Scripts\python.exe"))) {
    & $python -m venv $venv
}
$venvPython = Join-Path $venv "Scripts\python.exe"

& $venvPython -m pip install --upgrade pip
& $venvPython -m pip install -r (Join-Path $ProjectRoot "requirements.txt")

foreach ($directory in @("storage", "storage/documents", "storage/processed", "storage/embeddings", "storage/metadata", "storage/vector_db", "logs")) {
    $path = Join-Path $ProjectRoot $directory
    New-Item -ItemType Directory -Force -Path $path | Out-Null
}

if (-not (Test-Path (Join-Path $ProjectRoot ".env"))) {
    Copy-Item (Join-Path $ProjectRoot ".env.example") (Join-Path $ProjectRoot ".env")
    Write-Host "Created .env. Set GEMINI_API_KEY inside .env before chatting."
} else {
    Write-Host "Existing .env preserved."
}

if (-not $SkipModels) {
    & $venvPython -c "from sentence_transformers import SentenceTransformer, CrossEncoder; SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2'); CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2')"
}

& $venvPython -c "import langchain, langgraph, langchain_google_genai, sentence_transformers, qdrant_client, streamlit, fitz, docx"
Write-Host "Setup complete."
Write-Host "Start the app with: .\run.ps1"
