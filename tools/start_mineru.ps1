# Start the local MinerU 4.x API server used by the 'mineru' detector (http://127.0.0.1:8000).
#
#   .\tools\start_mineru.ps1                  # everything on the CPU  [default, stable]
#   .\tools\start_mineru.ps1 -Vulkan          # VLM (standard tier) on the GPU via Vulkan
#   .\tools\start_mineru.ps1 -Vulkan -OnnxGpu # also the small ONNX models on the GPU (DirectML)
#
# Measured on Ryzen 5 5600H + RX 5500M 4 GB, 4 small scanned pages, tier standard:
#   CPU 32 s | VLM on Vulkan 21.6 s (~1.9 GB VRAM) | + ONNX on GPU 16 s (~2.9 GB VRAM)
# BUT on real book scans (2197x3059 px pages, ~113 VLM blocks) both GPU modes crashed after
# ~3 min with "ggml_vulkan: device lost" (every page of the file failed). Use -Vulkan only
# for small pages, or after testing it on your GPU. The 'mineru' detector falls back to the
# PDF text layer + raster detector when MinerU fails, with a warning.
param(
    [switch]$Vulkan,
    [switch]$OnnxGpu,
    [switch]$Cpu,   # kept for old command lines; CPU is the default
    [string]$Venv = '',   # default: .venv_mineru in the repository, else next to it
    [int]$Port = 8000
)
if (-not $Venv) {
    $root = Split-Path $PSScriptRoot -Parent
    $Venv = Join-Path $root '.venv_mineru'
    if (-not (Test-Path $Venv)) { $Venv = Join-Path (Split-Path $root -Parent) '.venv_mineru' }
}
$env:PYTHONIOENCODING = 'utf-8'
if ($Vulkan -and -not $Cpu) {
    $env:MINERU_LLAMA_CPP_BACKEND = 'vulkan'
    if ($OnnxGpu) { $env:MINERU_MODEL_ONNX_DEVICE = 'gpu' }
    else { Remove-Item Env:MINERU_MODEL_ONNX_DEVICE -ErrorAction SilentlyContinue }
} else {
    $env:MINERU_LLAMA_CPP_BACKEND = 'cpu'
    Remove-Item Env:MINERU_MODEL_ONNX_DEVICE -ErrorAction SilentlyContinue
}
# The server keeps uploads/results ("blobs") and its lock file in the working directory:
# run it inside the program's cache folder, not the repository root.
$work = Join-Path (Split-Path $PSScriptRoot -Parent) '.pdftrans_cache\mineru'
New-Item -ItemType Directory -Force $work | Out-Null
Push-Location $work
try { & (Join-Path $Venv 'Scripts\mineru-api.exe') --host 127.0.0.1 --port $Port }
finally { Pop-Location }
