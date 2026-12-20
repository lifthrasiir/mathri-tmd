# Build build\cnwalk.exe and build\cnsweep.exe with ROCm's hipcc (local AMD GPU). On Colab, build.sh builds the same sources with nvcc.
param(
    [string]$Arch = 'gfx1100',
    [string]$Rocm = $(if ($env:HIP_PATH) { $env:HIP_PATH } else { 'C:\Program Files\AMD\ROCm\7.2' })
)
$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot
New-Item -ItemType Directory -Force build | Out-Null
& (Join-Path $Rocm 'bin\hipcc.exe') -O3 -x hip -D_CRT_SECURE_NO_WARNINGS "--offload-arch=$Arch" -o build\cnwalk.exe src\walk.cu
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
& (Join-Path $Rocm 'bin\hipcc.exe') -O3 -x hip -D_CRT_SECURE_NO_WARNINGS "--offload-arch=$Arch" -o build\cnsweep.exe src\sweep.cu
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
