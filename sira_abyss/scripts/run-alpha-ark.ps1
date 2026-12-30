param(
    [ValidateSet("gpu-eval", "web-eval", "coop", "shell")]
    [string]$Mode = "gpu-eval",
    [int]$Games = 10,
    [int]$Jobs = 4,
    [int]$Seed = 1
)

$script = switch ($Mode) {
    "gpu-eval" {
@'
set -euo pipefail
cd /mnt/c/weishu/alpha-ark
export PATH="/usr/local/bin:$PATH"
source env.sh
export SH_MAP_FEAT=1 SH_ITEM_ROW=1 SH_NO_AUTOSELL=1 SH_OFFER_LOCK=1 ECON_OFFER_WAIT=1 ECON_NO_ITEM_SELL=1 ECON_OFFER_FEAT=1 ECON_MERGE_FEAT=1 SH_SOLO_MOVE=0
SOCK="/tmp/alpha_ark_infer_$$.sock"
/root/ai-venv/bin/python training/econ/full/attn/infer_server.py "$SOCK" > /tmp/alpha_ark_infer.log 2>&1 &
IPID=$!
trap 'kill $IPID 2>/dev/null || true; rm -f "$SOCK"' EXIT
for i in $(seq 1 40); do [ -S "$SOCK" ] && break; sleep 0.25; done
ECON_INFER_SOCK="$SOCK" SH_JOBS=__JOBS__ "$SH_BIN" runs/gpu_eval policy __GAMES__ __SEED__ "$NET"
cat /tmp/alpha_ark_infer.log
'@
    }
    "web-eval" {
@'
set -euo pipefail
cd /mnt/c/weishu/alpha-ark
export PATH="/usr/local/bin:$PATH"
export SP_REPO="/mnt/c/weishu/alpha-ark/third_party/Stronghold-Protocol-dev"
export SH_TABLES="/mnt/c/weishu/alpha-ark/engine/tables_v3_1_1.json"
/root/ai-venv/bin/python training/train/gen/serve_gen.py models/placement-v0.2.0.pt 8881 --mode b --rate-b 0 --dev cuda --bf16 1 --threads 1 > /tmp/alpha_ark_gen_8881.log 2>&1 &
GPID=$!
trap 'kill $GPID 2>/dev/null || true' EXIT
for i in $(seq 1 60); do lsof -nP -iTCP:8881 -sTCP:LISTEN >/dev/null 2>&1 && break; sleep 0.5; done
SH_MAP_FEAT=1 GEN_PORTS=8881 GEN_PY=/root/ai-venv/bin/python bash training/demo/upeval.sh models/econ-v0.3.2 v0.3.2_gpu __GAMES__ __SEED__ __JOBS__
'@
    }
    "coop" {
@'
set -euo pipefail
cd /mnt/c/weishu/alpha-ark
export PATH="/usr/local/bin:$PATH"
export ECON_MODE=mode_multi_abyss
source env.sh
export SH_MAP_FEAT=1 SH_ITEM_ROW=1 SH_NO_AUTOSELL=1 SH_OFFER_LOCK=1 ECON_OFFER_WAIT=1 ECON_NO_ITEM_SELL=1 ECON_OFFER_FEAT=1 ECON_MERGE_FEAT=1
SOCK="/tmp/alpha_ark_coop_$$.sock"
/root/ai-venv/bin/python training/econ/full/attn/infer_server.py "$SOCK" > /tmp/alpha_ark_coop_infer.log 2>&1 &
IPID=$!
trap 'kill $IPID 2>/dev/null || true; rm -f "$SOCK"' EXIT
for i in $(seq 1 40); do [ -S "$SOCK" ] && break; sleep 0.25; done
ECON_INFER_SOCK="$SOCK" SH_JOBS=__JOBS__ "$SH_BIN" runs/coop_gpu policy __GAMES__ __SEED__ "$NET"
cat /tmp/alpha_ark_coop_infer.log
'@
    }
    "shell" {
@'
cd /mnt/c/weishu/alpha-ark
export PATH="/usr/local/bin:$HOME/.cargo/bin:/root/ai-venv/bin:$PATH"
exec bash
'@
    }
}

$script = $script.Replace("__GAMES__", "$Games").Replace("__JOBS__", "$Jobs").Replace("__SEED__", "$Seed")
$tmp = [System.IO.Path]::GetTempFileName()
[System.IO.File]::WriteAllText($tmp, ($script -replace "`r`n", "`n"), (New-Object System.Text.UTF8Encoding($false)))
$wslTmp = "/mnt/" + $tmp.Substring(0, 1).ToLower() + ($tmp.Substring(2) -replace "\\", "/")
try {
    wsl -d Ubuntu-24.04 -- bash "$wslTmp"
} finally {
    Remove-Item -Force $tmp -ErrorAction SilentlyContinue
}
