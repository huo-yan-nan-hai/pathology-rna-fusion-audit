$ErrorActionPreference = 'Stop'
$PackageRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
Push-Location $PackageRoot
try {
    python .\src\build_main_tables.py
    if ($LASTEXITCODE -ne 0) { throw "build_main_tables.py failed with exit code $LASTEXITCODE" }
    python .\src\build_figure2.py
    if ($LASTEXITCODE -ne 0) { throw "build_figure2.py failed with exit code $LASTEXITCODE" }
    python .\src\build_supplementary.py
    if ($LASTEXITCODE -ne 0) { throw "build_supplementary.py failed with exit code $LASTEXITCODE" }
    python .\src\audit_package.py
    if ($LASTEXITCODE -ne 0) { throw "audit_package.py failed with exit code $LASTEXITCODE" }
    python .\src\build_sha256.py
    if ($LASTEXITCODE -ne 0) { throw "build_sha256.py failed with exit code $LASTEXITCODE" }
    python .\src\verify_package_sha256.py
    if ($LASTEXITCODE -ne 0) { throw "verify_package_sha256.py failed with exit code $LASTEXITCODE" }
}
finally {
    Pop-Location
}
