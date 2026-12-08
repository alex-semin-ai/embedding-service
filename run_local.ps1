# Starts the service on this computer without Docker and opens the web page.
# Usage from the repository root:  powershell -File .\run_local.ps1
# Default is the real 100,000 product Open Food Facts subset with the saved vectors.
# For the small synthetic catalog (2,000 products, embedded at start) use:  .\run_local.ps1 -Small
param([switch]$Small)
$env:BITESMART_MODEL_NAME = "intfloat/multilingual-e5-small"
$env:BITESMART_ONNX_FILE = "onnx/model_qint8_avx512_vnni.onnx"   # the model that made the saved vectors
$port = 8000
if ($Small) {
    $catalog = @("--catalog", "data/catalog.jsonl")
} else {
    foreach ($f in "data/real/off_100k.jsonl", "data/real/emb_E2/vectors.npy") {
        if (-not (Test-Path $f)) { Write-Error "Missing $f. Use -Small or build the subset first (see README)."; exit 1 }
    }
    $catalog = @("--catalog", "data/real/off_100k.jsonl", "--vectors", "data/real/emb_E2/vectors.npy")
}
Write-Host "Starting BiteSmart on http://127.0.0.1:$port/ui (about 1 to 2 minutes while the index is built)"
Start-Job -ScriptBlock {
    param($p)
    for ($i = 0; $i -lt 150; $i++) {
        try { Invoke-RestMethod "http://127.0.0.1:$p/healthz" -TimeoutSec 2 | Out-Null; Start-Process "http://127.0.0.1:$p/ui"; break }
        catch { Start-Sleep 3 }
    }
} -ArgumentList $port | Out-Null
uv run bitesmart serve --host 127.0.0.1 --port $port @catalog
