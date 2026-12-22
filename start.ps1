$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot
$env:PYTHONUTF8 = '1'
$env:PIP_CACHE_DIR = Join-Path $PSScriptRoot '.cache\pip'
$env:YOLO_CONFIG_DIR = Join-Path $PSScriptRoot '.config\ultralytics'
$env:MPLCONFIGDIR = Join-Path $PSScriptRoot '.cache\matplotlib'
$env:TORCH_HOME = Join-Path $PSScriptRoot '.cache\torch'
$env:XDG_CACHE_HOME = Join-Path $PSScriptRoot '.cache'
$env:RTMLIB_HOME = Join-Path $PSScriptRoot '.cache\rtmlib'

$python = Join-Path $PSScriptRoot '.venv-python\Scripts\python.exe'
if (-not (Test-Path $python)) {
    throw '未找到项目虚拟环境 .venv-python，请先按 README.md 安装依赖。'
}

& $python -c 'import fastapi, bleak, uvicorn' 2>$null
if ($LASTEXITCODE -ne 0) {
    throw '虚拟环境缺少核心依赖 (fastapi / bleak / uvicorn)，请检查 requirements.txt。'
}

& $python (Join-Path $PSScriptRoot 'server.py')
exit $LASTEXITCODE
