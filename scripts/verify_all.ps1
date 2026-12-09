<#
  One-command setup + verification for the Grounded Assistant (Windows PowerShell).

  Run from anywhere:
      .\scripts\verify_all.ps1              # creates .venv, installs packages, runs tests, tuning,
                                            # mock evaluation and a Streamlit check (free)
      .\scripts\verify_all.ps1 -RunReal     # ALSO evaluates against the real Claude API (uses your key, costs money)
      .\scripts\verify_all.ps1 -SkipInstall # reuse an already-prepared .venv

  It always uses the project's own virtual environment (.venv), so it does not matter which
  Python is active in your terminal. If a required package is missing it STOPS and says so.
  Logs go to verification_output\ (UTF-8) and are zipped into verification_bundle.zip.
  The API key is never printed or written; the bundle is scanned for key-like text.
#>
param([switch]$RunReal, [switch]$SkipInstall)

$ErrorActionPreference = "Continue"
$PSDefaultParameterValues["Out-File:Encoding"] = "utf8"      # readable logs (not UTF-16)
Set-Location (Split-Path -Parent $PSScriptRoot)               # project root
$out = "verification_output"
New-Item -ItemType Directory -Force $out | Out-Null
Get-ChildItem $out -File -ErrorAction SilentlyContinue | Remove-Item -Force -ErrorAction SilentlyContinue

function Step($title) { Write-Host "`n=== $title ===" -ForegroundColor Cyan }

# Run the project's Python, show output, save it to a log. ForEach-Object turns PowerShell's
# error records into plain text so tracebacks are readable.
function Run-Logged([string]$Log, [string[]]$PyArgs, [switch]$Append) {
    if ($Append) { & $script:py @PyArgs 2>&1 | ForEach-Object { "$_" } | Tee-Object -FilePath $Log -Append }
    else         { & $script:py @PyArgs 2>&1 | ForEach-Object { "$_" } | Tee-Object -FilePath $Log }
}

Step "0. Python environment (.venv)"
$script:py = Join-Path (Get-Location) ".venv\Scripts\python.exe"
if (-not (Test-Path $script:py)) {
    Write-Host "Creating virtual environment .venv ..."
    python -m venv .venv
}
if (-not (Test-Path $script:py)) {
    Write-Host "ERROR: could not create .venv. Is Python 3.10+ installed and on PATH?  (python --version)" -ForegroundColor Red
    exit 1
}
"Interpreter: $script:py" | Tee-Object -FilePath "$out\00_environment.txt"
"$(& $script:py --version 2>&1)" | Tee-Object -FilePath "$out\00_environment.txt" -Append

if (-not $SkipInstall) {
    Write-Host "Installing requirements (the first time this downloads several hundred MB) ..."
    Run-Logged "$out\00_pip_install.txt" @("-m", "pip", "install", "--upgrade", "pip")
    Run-Logged "$out\00_pip_install.txt" @("-m", "pip", "install", "-r", "requirements.txt") -Append
}

$missing = @()
foreach ($module in "numpy", "dotenv", "pytest", "chromadb", "sentence_transformers", "fitz", "anthropic", "streamlit") {
    & $script:py -c "import $module" 2>$null
    if ($LASTEXITCODE -ne 0) { $missing += $module }
}
& $script:py -m pip freeze 2>$null | Select-String -Pattern "^(chromadb|sentence-transformers|pymupdf|streamlit|anthropic|pytest|numpy|torch|python-dotenv)==" |
    ForEach-Object { $_.Line } | Tee-Object -FilePath "$out\00_environment.txt" -Append
if ($missing.Count -gt 0) {
    $message = "STOPPED: these packages are not importable in .venv: $($missing -join ', '). See $out\00_pip_install.txt for the install error."
    Write-Host $message -ForegroundColor Red
    $message | Tee-Object -FilePath "$out\00_environment.txt" -Append
    exit 1
}
Write-Host "All required packages are importable." -ForegroundColor Green

$settingsInfo = & $script:py -c "from config import Settings; s = Settings.from_env(); print('API key configured:', bool(s.anthropic_api_key)); print('Model:', s.anthropic_model); print('Prices configured:', s.price_input_per_mtok is not None and s.price_output_per_mtok is not None)" 2>&1
$settingsInfo | ForEach-Object { "$_" } | Tee-Object -FilePath "$out\00_environment.txt" -Append

Step "1. pytest (real dependencies)"
Run-Logged "$out\01_pytest.txt" @("-m", "pytest", "-v", "-rs")

Step "2. Tune thresholds on the DEV split only"
Run-Logged "$out\02_tune_thresholds.txt" @("-m", "evaluation.tune_thresholds")

Step "3. Evaluation in MOCK mode (no API calls)"
Run-Logged "$out\03_eval_mock.txt" @("-m", "evaluation.runner", "--mode", "mock")

if ($RunReal) {
    Step "4. Evaluation in REAL mode (uses the Claude API)"
    Run-Logged "$out\04_eval_real.txt" @("-m", "evaluation.runner", "--mode", "real")
} else {
    "Skipped. Run with -RunReal to evaluate against the real Claude API." | Tee-Object -FilePath "$out\04_eval_real.txt"
}

Step "5. Streamlit server starts and answers its health check"
# A health check only proves the SERVER is up. The app script itself is exercised by
# tests/test_streamlit_app.py (Streamlit's AppTest) in step 1.
function Get-FreePort {
    $listener = New-Object System.Net.Sockets.TcpListener([System.Net.IPAddress]::Loopback, 0)
    $listener.Start()
    $freePort = $listener.LocalEndpoint.Port
    $listener.Stop()
    return $freePort
}
$report = "$out\05_streamlit_health.txt"
$stdoutFile = "$out\05_streamlit_stdout.txt"
$stderrFile = "$out\05_streamlit_stderr.txt"
$port = Get-FreePort
"Python used for Streamlit: $script:py" | Tee-Object -FilePath $report
"Streamlit version: $(& $script:py -m streamlit --version 2>&1)" | Tee-Object -FilePath $report -Append
"Server address: 127.0.0.1 port $port" | Tee-Object -FilePath $report -Append

$proc = Start-Process -FilePath $script:py -PassThru -WindowStyle Hidden `
    -ArgumentList @("-m", "streamlit", "run", "streamlit_app.py",
                    "--server.headless", "true", "--server.address", "127.0.0.1",
                    "--server.port", "$port", "--browser.gatherUsageStats", "false") `
    -RedirectStandardOutput $stdoutFile -RedirectStandardError $stderrFile
$null = $proc.Handle   # makes ExitCode readable later (a known PowerShell quirk)

$healthy = $false; $exited = $false; $waited = 0; $maxWait = 120
while ($waited -lt $maxWait) {
    Start-Sleep -Seconds 2
    $waited += 2
    if ($proc.HasExited) { $exited = $true; break }
    try {
        $health = Invoke-WebRequest -Uri "http://127.0.0.1:$port/_stcore/health" -UseBasicParsing -TimeoutSec 5
        if ($health.StatusCode -eq 200) { $healthy = $true; break }
    } catch { }
}
if ($healthy) {
    "Health check OK after about $waited s: HTTP $($health.StatusCode), body='$($health.Content)'" | Tee-Object -FilePath $report -Append
    try {
        $page = Invoke-WebRequest -Uri "http://127.0.0.1:$port/" -UseBasicParsing -TimeoutSec 10
        "Main page: HTTP $($page.StatusCode)" | Tee-Object -FilePath $report -Append
    } catch { "Main page request FAILED: $($_.Exception.Message)" | Tee-Object -FilePath $report -Append }
} else {
    if ($exited) { "Health check FAILED: Streamlit EXITED early (exit code $($proc.ExitCode)) after about $waited s." | Tee-Object -FilePath $report -Append }
    else { "Health check FAILED: Streamlit still running after $maxWait s but never answered on 127.0.0.1:$port." | Tee-Object -FilePath $report -Append }
    "--- last 40 lines of stderr ---" | Tee-Object -FilePath $report -Append
    Get-Content $stderrFile -Tail 40 -ErrorAction SilentlyContinue | Tee-Object -FilePath $report -Append
    "--- last 40 lines of stdout ---" | Tee-Object -FilePath $report -Append
    Get-Content $stdoutFile -Tail 40 -ErrorAction SilentlyContinue | Tee-Object -FilePath $report -Append
}
if (-not $proc.HasExited) { & taskkill /PID $proc.Id /T /F 2>&1 | Out-Null }

Step "6. Safety scan and bundle"
$files = @(Get-ChildItem $out -File) + @(Get-ChildItem "evaluation\results" -File -ErrorAction SilentlyContinue)
$leak = $files | Select-String -Pattern "sk-ant-" -SimpleMatch -ErrorAction SilentlyContinue
if ($leak) {
    Write-Host "WARNING: key-like text found in the output files. Do NOT share them: $($leak.Path -join ', ')" -ForegroundColor Red
} else {
    Write-Host "No key-like text found in the output files." -ForegroundColor Green
    $items = @("$out\*", "evaluation\results\*")
    if (Test-Path "evaluation\tuned_thresholds.json") { $items += "evaluation\tuned_thresholds.json" }
    Compress-Archive -Path $items -DestinationPath "verification_bundle.zip" -Force
    Write-Host "Created verification_bundle.zip. Send it, or paste 01_pytest.txt and the summary_*.md files."
}
