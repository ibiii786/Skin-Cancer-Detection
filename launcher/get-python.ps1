# Downloads a private copy of Python 3.11.9 (the official python.org build, packaged on NuGet)
# into the folder given as -Dest. No installer, no admin rights, nothing added to PATH.
param([Parameter(Mandatory = $true)][string]$Dest)

$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12

$url    = 'https://www.nuget.org/api/v2/package/python/3.11.9'
$sha256 = '9283876D58C017E0E846F95B490DA3BCA0FC0A6EE1134B2870677CFB7EEC3C67'
$work   = Join-Path $env:TEMP 'SkinCancerDetection-python'
$zip    = Join-Path $env:TEMP 'SkinCancerDetection-python.zip'

try {
    Write-Host '        Downloading Python 3.11 (about 17 MB) ...'
    Invoke-WebRequest -Uri $url -OutFile $zip -UseBasicParsing
    $got = (Get-FileHash $zip -Algorithm SHA256).Hash
    if ($got -ne $sha256) { throw "Downloaded Python file is damaged (checksum $got)." }

    Write-Host '        Unpacking Python ...'
    if (Test-Path $work) { Remove-Item $work -Recurse -Force }
    Expand-Archive -Path $zip -DestinationPath $work -Force
    if (Test-Path $Dest) { Remove-Item $Dest -Recurse -Force }
    New-Item -ItemType Directory -Force -Path (Split-Path $Dest) | Out-Null
    Copy-Item -Path (Join-Path $work 'tools') -Destination $Dest -Recurse -Force
    if (-not (Test-Path (Join-Path $Dest 'python.exe'))) { throw 'python.exe was not found after unpacking.' }
    Write-Host '        Python is ready.'
    exit 0
}
catch {
    Write-Host ''
    Write-Host "   ERROR: $($_.Exception.Message)"
    exit 1
}
finally {
    Remove-Item $zip -Force -ErrorAction SilentlyContinue
    Remove-Item $work -Recurse -Force -ErrorAction SilentlyContinue
}
