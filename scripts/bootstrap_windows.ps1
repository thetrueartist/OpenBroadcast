# Set up and run OpenBroadcast's AMD hardware test on Windows, from a clone of the repository:
#
#   powershell -ExecutionPolicy Bypass -File scripts\bootstrap_windows.ps1 -Photo C:\path\to\photo.jpg
#
# It creates a virtual environment in .venv inside the clone (nothing is installed system-wide and no
# administrator rights are needed), installs requirements.txt into it, checks the prerequisites, and
# runs compat\amd_validation.py with the venv's Python. Run it again to resume; extra arguments are
# passed on (for example -Rerun c, or --video-only greenscreen_m0). -Simulate rehearses without a GPU.
param(
    [string]$Dir = "C:\maxine",
    [string]$Photo = "",
    [string]$Rerun = "",
    [switch]$Simulate,
    [switch]$SetupOnly,
    [Parameter(ValueFromRemainingArguments = $true)] [string[]]$Rest
)
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root

# a Python 3.10+ as @{ Exe = ...; Pre = @(arguments before the script) }
function Find-Python {
    $candidates = @(@{ Exe = "py"; Pre = @("-3") }, @{ Exe = "python"; Pre = @() })
    foreach ($c in $candidates) {
        if (-not (Get-Command $c.Exe -ErrorAction SilentlyContinue)) { continue }
        $probe = $c.Pre + @("-c", "import sys; print('%d.%d' % sys.version_info[:2])")
        $v = & $c.Exe @probe 2>$null
        if ($LASTEXITCODE -eq 0 -and $v -and ([version]$v -ge [version]"3.10")) { return $c }
    }
    return $null
}

Write-Host "== OpenBroadcast hardware test bootstrap ($root)"
$problems = @()
$py = Find-Python
if (-not $py) { $problems += "Python 3.10 or newer: winget install -e --id Python.Python.3.12  (then open a new terminal)" }
if (-not $Simulate) {
    $sevenZip = (Get-Command 7z -ErrorAction SilentlyContinue) -or (Test-Path "C:\Program Files\7-Zip\7z.exe")
    if (-not $sevenZip) { $problems += "7-Zip: winget install -e --id 7zip.7zip" }
    if (-not $env:HIP_PATH) {
        $problems += "HIP_PATH is not set: install a HIP SDK that supports your GPU (for RX 9000 / gfx1201 ZLUDA's documentation recommends a recent therock-dist-windows-gfx120X build) and set HIP_PATH to its folder"
    } elseif (-not (Test-Path (Join-Path $env:HIP_PATH "bin"))) {
        $problems += "HIP_PATH ($env:HIP_PATH) has no bin folder; point it at the HIP SDK's root"
    }
}
if ($problems.Count) {
    Write-Host "`nMissing prerequisites:" -ForegroundColor Yellow
    $problems | ForEach-Object { Write-Host "  * $_" }
    if (-not $py) { exit 1 }
    if (-not $SetupOnly) { Write-Host "`nFix the above and run this again." ; exit 1 }
}

$venvPy = Join-Path $root ".venv\Scripts\python.exe"
if (-not (Test-Path $venvPy)) {
    Write-Host "== creating .venv"
    $mk = $py.Pre + @("-m", "venv", (Join-Path $root ".venv"))
    & $py.Exe @mk
    if ($LASTEXITCODE -ne 0) { throw "could not create the virtual environment" }
}
Write-Host "== installing requirements into .venv"
& $venvPy -m pip install --disable-pip-version-check -q -r (Join-Path $root "requirements.txt")
if ($LASTEXITCODE -ne 0) { throw "pip install failed; see the messages above" }
if ($SetupOnly) { Write-Host "ready: $venvPy"; exit 0 }

$a = @("compat\amd_validation.py", "--dir", $Dir)
if ($Photo) { $a += @("--input", $Photo) }
if ($Rerun) { $a += @("--rerun", $Rerun) }
if ($Simulate) { $a += "--simulate" }
if ($Rest) { $a += $Rest }
Write-Host "== $venvPy $($a -join ' ')"
& $venvPy @a
exit $LASTEXITCODE
