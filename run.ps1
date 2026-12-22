$ErrorActionPreference = "Stop"
$ProjectRoot = $PSScriptRoot
Set-Location $ProjectRoot
$venvPython = Join-Path $ProjectRoot ".venv\Scripts\python.exe"
$venvStreamlit = Join-Path $ProjectRoot ".venv\Scripts\streamlit.exe"

if (-not (Test-Path $venvPython)) {
    throw "Setup is incomplete. Run .\scripts\setup.ps1 first."
}
if (-not (Test-Path (Join-Path $ProjectRoot ".env"))) {
    throw ".env is missing. Run .\scripts\setup.ps1 first."
}

$envCheck = & $venvPython -c "from hr_assistant import config; print('configured' if config.GEMINI_API_KEY else 'missing')"
$provider = & $venvPython -c "from hr_assistant import config; print(config.LLM_PROVIDER)"
if ($provider -eq "ollama") {
    $ollamaBaseUrl = & $venvPython -c "from hr_assistant import config; print(config.OLLAMA_BASE_URL)"
    $model = & $venvPython -c "from hr_assistant import config; print(config.OLLAMA_MODEL)"
    try {
        $ollama = Invoke-RestMethod -Uri "$ollamaBaseUrl/api/tags" -TimeoutSec 5
    } catch {
        throw "Ollama is not responding at $ollamaBaseUrl. Start the Ollama application; no cloud fallback is configured."
    }
    $installed = @($ollama.models | ForEach-Object { $_.name })
    if ($installed -notcontains $model) {
        throw "Ollama model '$model' is not installed. Run 'ollama pull $model' manually; the setup script will not download models."
    }
    $embeddingModel = & $venvPython -c "from hr_assistant import config; print(config.OLLAMA_EMBEDDING_MODEL)"
    if ($installed -notcontains $embeddingModel -and $installed -notcontains "$embeddingModel`:latest") {
        throw "Ollama embedding model '$embeddingModel' is not installed. Run 'ollama pull $embeddingModel' manually."
    }
} elseif ($provider -eq "gemini") {
    if ($envCheck -eq "missing") {
        throw "GEMINI_API_KEY is missing. Set it in .env to use the Gemini provider."
    }
} else {
    throw "Unsupported LLM_PROVIDER '$provider'. Set it to 'ollama' or 'gemini' in .env."
}

New-Item -ItemType Directory -Force -Path (Join-Path $ProjectRoot "storage\vector_db") | Out-Null
try {
    & $venvPython -c "from huggingface_hub import snapshot_download; from hr_assistant import config; snapshot_download(repo_id=config.RERANKER_MODEL_NAME, local_files_only=True)"
    if ($LASTEXITCODE -ne 0) {
        throw "Local model files are missing."
    }
} catch {
    throw "Required local models are not cached. Run .\scripts\setup.ps1 while online. Model startup is intentionally deferred to the Streamlit process."
}

Write-Host "Starting HR Policy Assistant at http://localhost:8501"
& $venvStreamlit run (Join-Path $ProjectRoot "app.py") --server.address 127.0.0.1 --server.port 8501
