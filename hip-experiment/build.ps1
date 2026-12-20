# Build build\mathri-tmd.exe and build\qscan.exe with ROCm's hipcc. Override the GPU target with -Arch (e.g. gfx1201).
param(
    [string]$Arch = 'gfx1100',
    [string]$Rocm = $(if ($env:HIP_PATH) { $env:HIP_PATH } else { 'C:\Program Files\AMD\ROCm\7.2' })
)
$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot
New-Item -ItemType Directory -Force build | Out-Null
& (Join-Path $Rocm 'bin\hipcc.exe') -O3 -D_CRT_SECURE_NO_WARNINGS "--offload-arch=$Arch" -o build\mathri-tmd.exe src\mathri-tmd.hip
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
& (Join-Path $Rocm 'bin\hipcc.exe') -O3 -D_CRT_SECURE_NO_WARNINGS "--offload-arch=$Arch" -o build\qscan.exe src\qscan.hip
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
