# Set up and run OpenBroadcast's AMD hardware test on Windows, from a clone of the repository:
#
#   powershell -ExecutionPolicy Bypass -File scripts\bootstrap_windows.ps1 -Photo C:\path\to\photo.jpg
#
# It creates a virtual environment in .venv inside the clone (nothing is installed system-wide and no
# administrator rights are needed), installs the hash-pinned packages from locks\ into it, checks the prerequisites, and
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

# A Python for which every requirement publishes Windows wheels and locks/ has a lock: 3.11 to 3.14,
# 3.12 preferred.
# "py -3" alone picks the newest installed Python, which can be too new for them.
$Supported = @("3.12", "3.13", "3.11", "3.14")
function Get-PyVersion($c) {
    # a missing version makes py.exe write to stderr, which Windows PowerShell 5.1 turns into a
    # terminating error under "Stop" when stderr is redirected
    $ErrorActionPreference = "Continue"
    $probe = $c.Pre + @("-c", "import sys; print('%d.%d' % sys.version_info[:2])")
    $v = & $c.Exe @probe 2>$null
    if ($LASTEXITCODE -eq 0 -and $v) { return "$v".Trim() }
    return $null
}
function Find-Python {
    if (Get-Command py -ErrorAction SilentlyContinue) {
        foreach ($ver in $Supported) {
            $c = @{ Exe = "py"; Pre = @("-$ver") }
            if ((Get-PyVersion $c) -eq $ver) { return $c }
        }
    }
    if (Get-Command python -ErrorAction SilentlyContinue) {
        $c = @{ Exe = "python"; Pre = @() }
        if ($Supported -contains (Get-PyVersion $c)) { return $c }
    }
    return $null
}

Write-Host "== OpenBroadcast hardware test bootstrap ($root)"
$problems = @()
$py = Find-Python
if (-not $py) { $problems += "Python 3.11 to 3.14 (3.12 recommended): winget install -e --id Python.Python.3.12  (then open a new terminal)" }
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
# exact package versions with their wheel hashes (locks/, from scripts/lock_requirements.py)
$tag = (& $venvPy -c "import sys; print('%d%d' % sys.version_info[:2])").Trim()
$lock = Join-Path $root "locks\windows-py$tag.txt"
if (-not (Test-Path $lock)) { throw "no lock for Python $tag in locks\; use Python 3.11 to 3.14" }
Write-Host "== installing $lock into .venv (hash-checked)"
& $venvPy -m pip install --disable-pip-version-check -q --require-hashes -r $lock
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
