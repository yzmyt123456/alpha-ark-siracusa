param(
    [string]$Stage = "stage1",
    [string]$RunDir = "runs/sira_s1",
    [string]$Version = "",
    [string]$Notes = "",
    [string]$Proxy = "http://127.0.0.1:7897",
    [string]$CommitMessage = "",
    [switch]$SkipBench
)

$ErrorActionPreference = "Continue"
$Repo = "C:\weishu\alpha-ark"
$CfgSrc = Join-Path $Repo "runs\sira_abyss_cfg"
$CfgDst = Join-Path $Repo "sira_abyss\cfg"
$ScriptsDst = Join-Path $Repo "sira_abyss\scripts"
$CkptDst = Join-Path $Repo ("sira_abyss\checkpoints\" + $Stage)
$MilestonesPath = Join-Path $Repo "sira_abyss\MILESTONES.md"
if (-not $Version) { $Version = $Stage }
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

# 3. Copy latest checkpoint, export Rust net, copy log, summary & standardized benchmark
$lastLine = ""
$iterCount = 0
$benchJsonPath = Join-Path $CkptDst "bench.json"
if (Test-Path $RunFull) {
    $logSrc = Join-Path $RunFull "log.txt"
    if (Test-Path $logSrc) {
        Copy-Item -Force $logSrc (Join-Path $CkptDst "log.txt")
        $lines = Get-Content $logSrc | Where-Object { $_.Trim() -ne "" }
        $iterCount = $lines.Count
        if ($lines.Count -gt 0) { $lastLine = $lines[-1] }
    }

    # Prefer latest net_NNN.pt, fallback to state.pt
    $latestPt = Get-ChildItem -File $RunFull -Filter "net_*.pt" -ErrorAction SilentlyContinue | Sort-Object Name | Select-Object -Last 1
    $srcPt = if ($latestPt) { $latestPt.FullName } elseif (Test-Path (Join-Path $RunFull "state.pt")) { Join-Path $RunFull "state.pt" } else { $null }
    if ($srcPt) {
        $dstPt = Join-Path $CkptDst "net_latest.pt"
        Copy-Item -Force $srcPt $dstPt
        $wslPt = "/mnt/" + $dstPt.Substring(0,1).ToLower() + ($dstPt.Substring(2) -replace "\\", "/")
        $wslOut = "/mnt/" + $CkptDst.Substring(0,1).ToLower() + ($CkptDst.Substring(2) -replace "\\", "/") + "/net_latest"
        $wslCkptDir = "/mnt/" + $CkptDst.Substring(0,1).ToLower() + ($CkptDst.Substring(2) -replace "\\", "/")
        wsl -d Ubuntu-24.04 -- /root/ai-venv/bin/python /mnt/c/weishu/alpha-ark/training/econ/full/attn/export.py "$wslPt" "$wslOut" 2>$null | Out-Null

        if (-not $SkipBench) {
            Write-Output "[upload_run] Running standardized GPU benchmark (solo1x 40g + abyss4p 60g) for $Version..."
            $afEnv = if ($Stage -like "*autoface*" -or $Version -like "*autoface*" -or $Stage -like "*pure_sira*" -or $Version -like "*pure-sira*") { "ECON_AUTO_FACE=1 " } else { "" }
            $benchOut = wsl -d Ubuntu-24.04 -- bash -lc "${afEnv}/root/ai-venv/bin/python /mnt/c/weishu/alpha-ark/runs/sira_abyss_cfg/bench_sira.py '$wslOut' '$wslCkptDir' --label '$Version'" 2>&1
            if ($LASTEXITCODE -ne 0) {
                Write-Output "[upload_run] WARNING: bench_sira.py failed ($LASTEXITCODE):"
                $benchOut | Select-Object -Last 15 | ForEach-Object { Write-Output $_ }
            }
        }
    }

    # Save watch_sira summary
    $wslRun = "/mnt/" + $RunFull.Substring(0,1).ToLower() + ($RunFull.Substring(2) -replace "\\", "/")
    $summary = wsl -d Ubuntu-24.04 -- /root/ai-venv/bin/python /mnt/c/weishu/alpha-ark/runs/sira_abyss_cfg/watch_sira.py "$wslRun" 2>$null
    [System.IO.File]::WriteAllText((Join-Path $CkptDst "summary.txt"), ($summary -join "`n"), (New-Object System.Text.UTF8Encoding($false)))
}

# 4. Update sira_abyss/MILESTONES.md with standardized metrics if bench.json exists
$benchOneLiner = ""
if (Test-Path $benchJsonPath) {
    $bj = Get-Content $benchJsonPath -Raw -Encoding UTF8 | ConvertFrom-Json
    $a4 = $bj.abyss4p
    $s1 = $bj.solo1x
    $a4Sec = if ($null -ne $a4.kill_sec_avg) { "$($a4.kill_sec_avg)s" } else { "-" }
    $s1Sec = if ($null -ne $s1.kill_sec_avg) { "$($s1.kill_sec_avg)s" } else { "-" }
    $ts = Get-Date -Format "MM-dd HH:mm"
    $faDmg = if ($null -ne $a4.fa_dmg_pct) { " FA均伤=$($a4.fa_dmg_pct)%(max $($a4.fa_max_dmg_pct)%)" } else { "" }
    $benchOneLiner = "4pAbyss: FA=$($a4.fa_pct)%$faDmg HC=$($a4.hc_pct)% HC伤=$($a4.hc_dmg_pct)% kill=$a4Sec | 1xSolo: FA=$($s1.fa_pct)% HC=$($s1.hc_pct)% kill=$s1Sec | 3Sira=$($a4.sira3_pct)% 6Sira=$($a4.sira6_pct)% Carry=$($a4.carry_pct)% Sw229=$($a4.swift229_pct)%"
    $noteSafe = if ($Notes) { $Notes -replace "\|", "/" } else { "iters=$iterCount" }
    $a4FaStr = if ($null -ne $a4.fa_dmg_pct) { "**$($a4.fa_pct)%** (FA均伤 $($a4.fa_dmg_pct)%, max $($a4.fa_max_dmg_pct)%)" } else { "**$($a4.fa_pct)%**" }
    $row = "| ``$Version`` | $ts | [``$Stage``](checkpoints/$Stage/) | $iterCount | $a4FaStr / **$($a4.hc_pct)%** / HC伤 $($a4.hc_dmg_pct)% / $a4Sec | $($s1.fa_pct)% / $($s1.hc_pct)% / $s1Sec | 3叙 $($a4.sira3_pct)% · 6叙 $($a4.sira6_pct)% · 维 $($a4.vic3_pct)% · 转C $($a4.carry_pct)% · 迅229 $($a4.swift229_pct)% | $noteSafe |"

    if (-not (Test-Path $MilestonesPath)) {
        $hdr = @(
            "# 叙拉古专项模型 · 版本里程碑与效果对比",
            "",
            "所有版本均在同一标准评测集（``curriculum_s3.json`` 自适应 Ban 位，铃兰+贾维 50/50，``SH_STRICT_BANS=0``，贪心策略）下测得：",
            "- **4p Abyss**：四人联机终极模拟满员血池（``poolHpN[3]``，32M–56M HP，终极模拟敌方增益，60 局）",
            "- **1x Solo**：单人规程 20 基准（40 局）",
            "",
            "| 版本 | 时间 | 权重目录 | Iters | 4p Abyss (FA / HC / 均伤 / 均时) | 1x Solo (FA / HC / 均时) | 体系涌现 (4p Abyss) | 说明 |",
            "|---|---|---|---|---|---|---|---|"
        ) -join "`n"
        [System.IO.File]::WriteAllText($MilestonesPath, $hdr + "`n", (New-Object System.Text.UTF8Encoding($false)))
    }

    $mLines = Get-Content $MilestonesPath -Encoding UTF8 | Where-Object { $_ -notmatch ("^\|\s*``" + [regex]::Escape($Version) + "``\s*\|") }
    $mOut = (($mLines -join "`n").TrimEnd()) + "`n" + $row + "`n"
    [System.IO.File]::WriteAllText($MilestonesPath, $mOut, (New-Object System.Text.UTF8Encoding($false)))
}

# 5. Stage, commit, tag & push to GitHub (use local proxy if reachable)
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
    Write-Output "[upload_run] Nothing new to commit for $Version."
    exit 0
}

if (-not $CommitMessage) {
    $shortStat = if ($benchOneLiner) { $benchOneLiner } elseif ($lastLine.Length -gt 120) { $lastLine.Substring(0, 120) } else { $lastLine }
    $noteLine = if ($Notes) { "`nNotes: $Notes" } else { "" }
    $CommitMessage = "release($Version): $shortStat$noteLine"
}

git commit -m $CommitMessage
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

# Safely integrate any concurrent commits from another machine (e.g. RTX 5080) before pushing
git pull --no-edit origin main 2>$null | Out-Null

if ($Version -match '^v\d') {
    $tagMsg = if ($benchOneLiner) { "$Version - $benchOneLiner" } else { "$Version ($Stage)" }
    git tag -f -a $Version -m $tagMsg
    git push -u origin HEAD
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    git push -f origin "refs/tags/$Version"
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
} else {
    git push -u origin HEAD
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}
Write-Output "[upload_run] Successfully pushed $Version ($Stage) to origin."
if ($benchOneLiner) { Write-Output "[upload_run] Metrics: $benchOneLiner" }
