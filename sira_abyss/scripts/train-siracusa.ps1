param(
    [ValidateSet("smoke", "stage1", "stage15", "stage15b", "stage2", "stage2a", "stage2b", "stage3", "stage3a", "stage3b", "stage3c", "all", "watch")]
    [string]$Stage = "stage15",
    [int]$Iters = 0,
    [int]$Games = 0,
    [int]$Jobs = 0,
    [string]$WatchDir = "runs/sira_s15"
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
