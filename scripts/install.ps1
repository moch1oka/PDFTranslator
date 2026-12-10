# PDF Translator installer for Windows (after BallonsTranslator's scripts/install.ps1).
#
# Two ways to get Python, both into a separate environment inside the program folder
# (the system Python and its packages are never changed):
#   -Method embed  (default, "method A"): portable Python 3.12 (python.org embeddable zip)
#                  in .\python, plus pip and uv. Nothing needs to be installed beforehand.
#   -Method venv   ("method B"): a virtual environment .\.venv made with a Python 3.10+
#                  already installed on the computer (py launcher or python on PATH).
#
# PyTorch (needed by the torch inpainters, ctd on GPU, manga-ocr, mit48px, ...):
#   -Torch auto    (default) NVIDIA GPU found with nvidia-smi -> CUDA build (cu128 for compute
#                  capability >= 7.5, cu118 for older cards), otherwise the CPU build;
#   -Torch cpu | cu118 | cu128 to force a build, -Torch none to skip it (the program installs
#                  it later when a module needs it, Settings > General).
#
# Run from a clone/zip:   scripts\install.bat            (or: powershell -File scripts\install.ps1)
# Fresh install (web):    powershell -ExecutionPolicy Bypass -File install.ps1 -Fork owner/repo
#                         downloads the program into .\PDFTranslator (git clone when git is
#                         installed, so updates use git; the GitHub zip otherwise).
param(
    [ValidateSet('embed', 'venv')] [string]$Method = 'embed',
    [ValidateSet('auto', 'cpu', 'cu118', 'cu128', 'none')] [string]$Torch = 'auto',
    [string]$Fork = 'moch1oka/PDFTranslator',
    [string]$Branch = 'main',
    [string]$PythonVersion = '3.12.10',
    [string]$PipIndex = '',
    [switch]$NoLaunch
)
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'   # Invoke-WebRequest is much faster without the bar

function Step($msg) { Write-Host "`n=== $msg ===" -ForegroundColor Cyan }

# ---- where is the program ------------------------------------------------------------------
$ProjectRoot = ''
if ($PSScriptRoot) {
    $parent = Split-Path $PSScriptRoot -Parent
    if (Test-Path (Join-Path $parent 'pdftranslator')) { $ProjectRoot = $parent }
}
if (-not $ProjectRoot) {
    $ProjectRoot = Join-Path (Get-Location).Path 'PDFTranslator'
    Step "Downloading PDF Translator ($Fork, $Branch) to $ProjectRoot"
    if (Test-Path $ProjectRoot) {
        $bak = "$ProjectRoot.backup.$(Get-Date -Format yyyyMMddHHmmss)"
        Write-Host "Existing folder moved to $bak"
        Rename-Item $ProjectRoot (Split-Path $bak -Leaf)
    }
    if (Get-Command git -ErrorAction SilentlyContinue) {
        git clone --branch $Branch "https://github.com/$Fork.git" $ProjectRoot
        if ($LASTEXITCODE -ne 0) { throw 'git clone failed' }
    } else {
        $tmp = Join-Path $env:TEMP "pdftrans_src_$(Get-Random)"
        New-Item -ItemType Directory -Force $tmp | Out-Null
        Invoke-WebRequest "https://github.com/$Fork/archive/refs/heads/$Branch.zip" -OutFile "$tmp\src.zip"
        Expand-Archive "$tmp\src.zip" "$tmp\x"
        $top = Get-ChildItem "$tmp\x" -Directory | Select-Object -First 1
        Move-Item $top.FullName $ProjectRoot
        Remove-Item -Recurse -Force $tmp
    }
}
Set-Location $ProjectRoot
Write-Host "Program folder: $ProjectRoot"

# ---- Python environment --------------------------------------------------------------------
$Build = Join-Path $ProjectRoot 'install_temp'
New-Item -ItemType Directory -Force $Build | Out-Null
if ($Method -eq 'embed') {
    $PyDir = Join-Path $ProjectRoot 'python'
    $Py = Join-Path $PyDir 'python.exe'
    if (-not (Test-Path $Py)) {
        Step "Portable Python $PythonVersion -> $PyDir"
        $zip = "python-$PythonVersion-embed-amd64.zip"
        Invoke-WebRequest "https://www.python.org/ftp/python/$PythonVersion/$zip" -OutFile "$Build\$zip"
        Expand-Archive "$Build\$zip" $PyDir
        # enable site-packages and put the program folder on sys.path (BT does the same)
        $mm = ($PythonVersion.Split('.')[0..1]) -join ''
        $pth = Join-Path $PyDir "python$mm._pth"
        $lines = foreach ($l in Get-Content $pth) {
            if ($l.Trim() -eq '#import site') { 'import site' }
            elseif ($l.Trim() -eq '.') { '.'; '..' }
            else { $l }
        }
        $lines | Set-Content $pth
        Step 'pip'
        Invoke-WebRequest 'https://bootstrap.pypa.io/get-pip.py' -OutFile "$Build\get-pip.py"
        & $Py "$Build\get-pip.py" --no-warn-script-location
        if ($LASTEXITCODE -ne 0) { throw 'pip installation failed' }
        Step 'uv'
        try {
            Invoke-WebRequest 'https://github.com/astral-sh/uv/releases/latest/download/uv-x86_64-pc-windows-msvc.zip' -OutFile "$Build\uv.zip"
            Expand-Archive "$Build\uv.zip" "$Build\uv"
            Copy-Item (Get-ChildItem "$Build\uv" -Filter uv.exe -Recurse | Select-Object -First 1).FullName $PyDir
        } catch { Write-Host "uv not installed ($_); pip is used instead." -ForegroundColor Yellow }
    } else {
        Write-Host "Portable Python already in $PyDir"
    }
} else {
    $Py = Join-Path $ProjectRoot '.venv\Scripts\python.exe'
    if (-not (Test-Path $Py)) {
        Step 'Virtual environment .venv'
        $base = $null
        if (Get-Command py -ErrorAction SilentlyContinue) {
            foreach ($v in '-3.12', '-3.11', '-3.10', '-3') {
                & py $v -c 'import sys; assert sys.version_info >= (3, 10)' 2>$null
                if ($LASTEXITCODE -eq 0) { $base = @('py', $v); break }
            }
        }
        if (-not $base -and (Get-Command python -ErrorAction SilentlyContinue)) {
            & python -c 'import sys; assert sys.version_info >= (3, 10)' 2>$null
            if ($LASTEXITCODE -eq 0) { $base = @('python') }
        }
        if (-not $base) { throw 'No Python 3.10+ found. Install one from python.org, or run with -Method embed.' }
        if ($base.Count -gt 1) { & $base[0] $base[1] -m venv .venv } else { & $base[0] -m venv .venv }
        if ($LASTEXITCODE -ne 0) { throw 'venv creation failed' }
    } else {
        Write-Host 'Virtual environment .venv already exists'
    }
}
& $Py -m pip --version | Out-Null
if ($LASTEXITCODE -ne 0) { throw "pip does not run in $Py" }

# ---- packages --------------------------------------------------------------------------------
Step 'Python packages (requirements.txt)'
$idx = @()
if ($PipIndex) { $idx = @('--index-url', $PipIndex) }
$uv = Join-Path (Split-Path $Py -Parent) 'uv.exe'
if (Test-Path $uv) {
    & $uv pip install --python $Py -r requirements.txt @idx
} else {
    & $Py -m pip install --disable-pip-version-check -r requirements.txt @idx
}
if ($LASTEXITCODE -ne 0) { throw 'Installing requirements failed' }

if ($Torch -ne 'none') {
    Step "PyTorch ($Torch)"
    & $Py -m pdftranslator.utils.package_installer torch $Torch
    if ($LASTEXITCODE -ne 0) { Write-Host 'PyTorch was not installed; modules that need it will offer to install it later.' -ForegroundColor Yellow }
}

Remove-Item -Recurse -Force $Build -ErrorAction SilentlyContinue
Step 'Done'
Write-Host 'Start the program with launch_win.bat'
if (-not $NoLaunch) {
    Start-Process -FilePath 'cmd.exe' -ArgumentList '/c', "`"$ProjectRoot\launch_win.bat`"" -WorkingDirectory $ProjectRoot
}
