# Train on Windows with Microsoft MPI + threads.
#   .\scripts\run_training_local.ps1                    # 4 ranks x 2 threads
#   .\scripts\run_training_local.ps1 -Np 2 -Threads 4
param([int]$Np = 4, [int]$Threads = 2, [string]$Backend = "numba")
$ErrorActionPreference = "Stop"
Set-Location (Split-Path $PSScriptRoot -Parent)

if (-not (Test-Path data\raw\ratings.csv)) { python scripts\download_data.py }
if (-not (Test-Path data\processed\ratings_split.npz)) { python preprocessing\data_preprocessor.py }

if (-not (Get-Command mpiexec -ErrorAction SilentlyContinue)) {
    Write-Error "mpiexec not found. Install Microsoft MPI (msmpisetup.exe) from https://learn.microsoft.com/message-passing-interface/microsoft-mpi"
}
$env:OMP_NUM_THREADS = "$Threads"
Write-Host "Training: $Np MPI ranks x $Threads threads ($Backend backend)"
mpiexec -n $Np python hpc_training\train.py --threads $Threads --backend $Backend
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
Write-Host "`nStart the web app:  python app\app.py   ->  http://localhost:5000"
