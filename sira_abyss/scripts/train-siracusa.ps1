param(
    [ValidateSet("smoke", "stage1", "stage15", "stage15b", "stage15c", "stage16", "sira_rocket", "sira_master", "abyss2p_sira", "abyss4p_sira", "abyss4p_pure2", "abyss_bridge", "abyss4p_pure", "abyss4p_final", "stage2", "stage2a", "stage2b", "stage2c", "stage3", "stage3a", "stage3b", "stage3c", "all", "watch")]
    [string]$Stage = "stage15b",
    [int]$Iters = 0,
    [int]$Games = 0,
    [int]$Jobs = 0,
    [string]$WatchDir = "runs/sira_s15",
    [string]$Version = "",
    [string]$Notes = "",
    [switch]$NoUpload
)

if ($Stage -eq "watch") {
    wsl -d Ubuntu-24.04 -- /root/ai-venv/bin/python /mnt/c/weishu/alpha-ark/runs/sira_abyss_cfg/watch_sira.py "/mnt/c/weishu/alpha-ark/$WatchDir"
    exit $LASTEXITCODE
}

$argsList = @($Stage)
if ($Iters -gt 0) { $argsList += "$Iters" }
if ($Games -gt 0) {
    if ($Iters -le 0) { $argsList += "50" }
    $argsList += "$Games"
}
if ($Jobs -gt 0) {
    if ($Iters -le 0) { $argsList += "50" }
    if ($Games -le 0) { $argsList += "400" }
    $argsList += "$Jobs"
}

$argStr = ($argsList -join " ")
wsl -d Ubuntu-24.04 -- bash -c "sed -i 's/\r$//' /mnt/c/weishu/alpha-ark/runs/sira_abyss_cfg/train_stage.sh /mnt/c/weishu/alpha-ark/runs/sira_abyss_cfg/watch_sira.py && bash /mnt/c/weishu/alpha-ark/runs/sira_abyss_cfg/train_stage.sh $argStr"
$rc = $LASTEXITCODE
if ($rc -ne 0) { exit $rc }

$stageMap = @{
    "stage1"   = @{ dir = "runs/sira_s1";   ver = "v0.1-stage1" }
    "stage15"  = @{ dir = "runs/sira_s15";  ver = "v0.2-stage15" }
    "stage15b" = @{ dir = "runs/sira_s15b"; ver = "v0.3-stage15b" }
    "stage15c" = @{ dir = "runs/sira_s15c"; ver = "v0.35-stage15c" }
    "stage16"       = @{ dir = "runs/sira_s16";           ver = "v0.45-stage16" }
    "sira_rocket"   = @{ dir = "runs/sira_rocket";        ver = "v0.5-sira-rocket" }
    "sira_master"   = @{ dir = "runs/sira_master";        ver = "v0.6-sira-master" }
    "abyss2p_sira"  = @{ dir = "runs/sira_abyss2p";       ver = "v0.7-abyss2p-sira" }
    "abyss4p_sira"  = @{ dir = "runs/sira_abyss4p";       ver = "v0.8-abyss4p-dps" }
    "abyss4p_pure2" = @{ dir = "runs/sira_abyss4p_pure2"; ver = "v0.9-abyss4p-pure" }
    "abyss_bridge"  = @{ dir = "runs/sira_abyss_bridge";  ver = "v0.6-abyss-bridge" }
    "abyss4p_pure"  = @{ dir = "runs/sira_abyss4p_pure";  ver = "v0.7-abyss4p-pure" }
    "abyss4p_final" = @{ dir = "runs/sira_abyss4p_final"; ver = "v0.8-abyss4p-final" }
    "stage2"   = @{ dir = "runs/sira_s2a2"; ver = "v0.5-stage2a2" }
    "stage2a"  = @{ dir = "runs/sira_s2a2"; ver = "v0.5-stage2a2" }
    "stage2b"  = @{ dir = "runs/sira_s2b";  ver = "v0.6-stage2b" }
    "stage2c"  = @{ dir = "runs/sira_s2c";  ver = "v0.65-stage2c" }
    "stage3"   = @{ dir = "runs/sira_s3a";  ver = "v0.7-stage3a" }
    "stage3a"  = @{ dir = "runs/sira_s3a";  ver = "v0.7-stage3a" }
    "stage3b"  = @{ dir = "runs/sira_s3b";  ver = "v0.8-stage3b" }
    "stage3c"  = @{ dir = "runs/sira_s3c";  ver = "v0.9-stage3c" }
}

if (-not $NoUpload -and $Stage -ne "smoke" -and $stageMap.ContainsKey($Stage)) {
    $m = $stageMap[$Stage]
    $ver = if ($Version) { $Version } else { $m.ver }
    Write-Output "[train-siracusa] Auto-benchmarking & uploading $ver ($Stage) to GitHub..."
    & "C:\weishu\alpha-ark\sira_abyss\scripts\upload_run.ps1" -Stage $Stage -RunDir $m.dir -Version $ver -Notes $Notes
    exit $LASTEXITCODE
}
