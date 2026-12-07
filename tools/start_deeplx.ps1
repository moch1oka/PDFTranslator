# Start the local DeepLX (DLX) server for the `deeplx_api` translator.
# Binary: tools\deeplx\deeplx_windows_amd64.exe, official release v1.3.2 of
# https://github.com/OwO-Network/DLX (sha256 3f406b499424fc0cc6bc1b0f6aa656625d88f67469c10093e4001b8d7427e9dc).
# Binds to 127.0.0.1 only (the binary defaults to 0.0.0.0, i.e. reachable from the network).
# In the app: translator deeplx_api, API URL http://127.0.0.1:1188/translate
param([int]$Port = 1188, [string]$Proxy = '')
$exe = Join-Path $PSScriptRoot 'deeplx\deeplx_windows_amd64.exe'
if (-not (Test-Path $exe)) { Write-Error "Not found: $exe"; exit 1 }
$cli = @('-ip', '127.0.0.1', '-port', "$Port")
if ($Proxy) { $cli += @('-proxy', $Proxy) }
Write-Host "DeepLX on http://127.0.0.1:$Port/translate (Ctrl+C to stop)"
& $exe @cli
