$ErrorActionPreference = "Stop"
Write-Host "Downloading Python 3.11.9..."
Invoke-WebRequest -Uri "https://www.python.org/ftp/python/3.11.9/python-3.11.9-amd64.exe" -OutFile "python311_installer.exe"

Write-Host "Installing Python 3.11.9 locally..."
$targetDir = "$PWD\python311"
Start-Process -FilePath ".\python311_installer.exe" -ArgumentList "/quiet InstallAllUsers=0 TargetDir=`"$targetDir`" Include_launcher=0 Include_test=0 Include_doc=0" -Wait -NoNewWindow

Write-Host "Creating Virtual Environment..."
& "$targetDir\python.exe" -m venv venv311

Write-Host "Installing packages..."
& ".\venv311\Scripts\pip.exe" install django django-jazzmin pillow tensorflow==2.15.0 h5py

Write-Host "Done!"
