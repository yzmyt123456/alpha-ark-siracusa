param(
    [string]$Stage = "stage1",
    [string]$RunDir = "runs/sira_s1",
    [string]$Proxy = "http://127.0.0.1:7897",
    [string]$CommitMessage = ""
)

$ErrorActionPreference = "Continue"
$Repo = "C:\weishu\alpha-ark"
$CfgSrc = Join-Path $Repo "runs\sira_abyss_cfg"
$CfgDst = Join-Path $Repo "sira_abyss\cfg"
$ScriptsDst = Join-Path $Repo "sira_abyss\scripts"
$CkptDst = Join-Path $Repo ("sira_abyss\checkpoints\" + $Stage)
if ($RunDir -match '^/mnt/([a-zA-Z])/(.*)$') {
    $RunDir = $Matches[1].ToUpper() + ":\" + ($Matches[2] -replace "/", "\")
}
$RunFull = if ([System.IO.Path]::IsPathRooted($RunDir)) { $RunDir } else { Join-Path $Repo $RunDir }

New-Item -ItemType Directory -Force -Path $CfgDst, $ScriptsDst, $CkptDst | Out-Null

# 1. Sync config files (exclude compiled binary sh_env_sira & __pycache__)
if (Test-Path $CfgSrc) {
    Get-ChildItem -File $CfgSrc | Where-Object { $_.Name -ne "sh_env_sira" } | ForEach-Object {
        Copy-Item -Force $_.FullName (Join-Path $CfgDst $_.Name)
    }
}

# 2. Sync root PowerShell helper scripts if present
foreach ($s in @("start-web.ps1", "run-alpha-ark.ps1", "train-siracusa.ps1")) {
    $src = Join-Path "C:\weishu" $s
    if (Test-Path $src) {
        Copy-Item -Force $src (Join-Path $ScriptsDst $s)
    }
}

# 3. Copy latest checkpoint, export Rust net, copy log & generate summary
$lastLine = ""
if (Test-Path $RunFull) {
    $logSrc = Join-Path $RunFull "log.txt"
    if (Test-Path $logSrc) {
        Copy-Item -Force $logSrc (Join-Path $CkptDst "log.txt")
        $lines = Get-Content $logSrc | Where-Object { $_.Trim() -ne "" }
        if ($lines.Count -gt 0) { $lastLine = $lines[-1] }
    }

    # Prefer latest net_NNN.pt, fallback to state.pt
    $latestPt = Get-ChildItem -File $RunFull -Filter "net_*.pt" -ErrorAction SilentlyContinue | Sort-Object Name | Select-Object -Last 1
    $srcPt = if ($latestPt) { $latestPt.FullName } elseif (Test-Path (Join-Path $RunFull "state.pt")) { Join-Path $RunFull "state.pt" } else { $null }
    if ($srcPt) {
        $dstPt = Join-Path $CkptDst "net_latest.pt"
        Copy-Item -Force $srcPt $dstPt
        # Export Rust f32 weights + json spec via WSL python
        $wslPt = "/mnt/" + $dstPt.Substring(0,1).ToLower() + ($dstPt.Substring(2) -replace "\\", "/")
        $wslOut = "/mnt/" + $CkptDst.Substring(0,1).ToLower() + ($CkptDst.Substring(2) -replace "\\", "/") + "/net_latest"
        wsl -d Ubuntu-24.04 -- /root/ai-venv/bin/python /mnt/c/weishu/alpha-ark/training/econ/full/attn/export.py "$wslPt" "$wslOut" | Out-Null
    }

    # Save watch_sira summary (ignore WSL stderr proxy warning)
    $wslRun = "/mnt/" + $RunFull.Substring(0,1).ToLower() + ($RunFull.Substring(2) -replace "\\", "/")
    $summary = wsl -d Ubuntu-24.04 -- /root/ai-venv/bin/python /mnt/c/weishu/alpha-ark/runs/sira_abyss_cfg/watch_sira.py "$wslRun" 2>$null
    [System.IO.File]::WriteAllText((Join-Path $CkptDst "summary.txt"), ($summary -join "`n"), (New-Object System.Text.UTF8Encoding($false)))
}

# 4. Stage, commit & push to GitHub (use local proxy if reachable)
Set-Location $Repo
if ($Proxy) {
    $uri = [Uri]$Proxy
    $proxyOk = (Test-NetConnection -ComputerName $uri.Host -Port $uri.Port -WarningAction SilentlyContinue).TcpTestSucceeded
    if ($proxyOk) {
        $env:HTTP_PROXY = $Proxy
        $env:HTTPS_PROXY = $Proxy
    }
}

git add -A
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
$status = git status --porcelain
if (-not $status) {
    Write-Output "[upload_run] Nothing new to commit for $Stage."
    exit 0
}

if (-not $CommitMessage) {
    $shortStat = if ($lastLine.Length -gt 100) { $lastLine.Substring(0, 100) } else { $lastLine }
    $CommitMessage = "train($Stage): auto-upload checkpoint & logs`n`n$shortStat"
}

git commit -m $CommitMessage
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
git push -u origin HEAD
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
Write-Output "[upload_run] Successfully pushed $Stage to origin."
