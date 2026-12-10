$ws = Split-Path -Parent $PSScriptRoot
$pyw = Join-Path $ws ".venv\Scripts\pythonw.exe"
$py = Join-Path $ws ".venv\Scripts\python.exe"
$ico = Join-Path $ws "app\zao.ico"

if (-not (Test-Path $pyw -PathType Leaf)) {
    throw "Python venv not found at $pyw. Create the project's .venv before creating its Desktop shortcut."
}

if (-not (Test-Path $ico)) {
    if (Test-Path $py) {
        & $py (Join-Path $ws "app\make_icon.py")
    } else {
        Write-Warning "Python venv not found at $py; skipping icon generation."
    }
}

$desktop = [Environment]::GetFolderPath("Desktop")
$lnkPath = Join-Path $desktop "ZAO 分子工作台.lnk"

$shell = New-Object -ComObject WScript.Shell
$sc = $shell.CreateShortcut($lnkPath)
$sc.TargetPath = $pyw
$sc.Arguments = "`"$(Join-Path $ws 'launch_zao_ui.pyw')`""
$sc.WorkingDirectory = $ws
if (Test-Path $ico) {
    $sc.IconLocation = "$ico,0"
}
$sc.Description = "ZAO 4D 分子基础模型图形化工作台"
$sc.Save()

Write-Output "Created Desktop shortcut: $lnkPath"
