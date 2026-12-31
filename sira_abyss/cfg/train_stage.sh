#!/bin/bash
# Siracusa multi-multiplier fast-kill training runner (mixed 铃兰 + 贾维, 4-player Abyss full-pool target)
# Usage: bash runs/sira_abyss_cfg/train_stage.sh <smoke|stage1|stage15|stage15b|stage2a|stage2b|stage3a|stage3b|stage3c> [iters] [games] [jobs]
set -euo pipefail

STAGE="${1:-stage15b}"
ROOT="/mnt/c/weishu/alpha-ark"
CFG="$ROOT/runs/sira_abyss_cfg"
PY="/root/ai-venv/bin/python"
cd "$ROOT"

export PATH="/usr/local/bin:$HOME/.cargo/bin:$PATH"
source "$ROOT/env.sh"

# Core V3_1_1 + Siracusa emergence switches + custom skill loadout (贝洛内1/空弦1/锏1/斥罪1/异拉2/魔王2)
export SH_BIN="$CFG/sh_env_sira"
export ECON_SH_ENV="$SH_BIN"
export SH_TABLES="$CFG/tables_sira_v3_1_1.json"
export SH_LOADOUT="$CFG/loadout_sira_v3_1_1.json"
export SH_SIMDATA="$CFG/simdata_sira_v3_1_1_diy_p1.json"
export SH_MAP_FEAT=1
export ECON_CMD_CAND=1
export ECON_LAYER_FULL=1
export ECON_PREP_SIM=1
export ECON_FACE_GEAR=1
export SH_STRICT_BANS=0
export SH_EQUIP_BAN=""
export ECON_NO_ITEM_SELL=1 ECON_OFFER_WAIT=1 SH_ITEM_ROW=1 ECON_ITEM_DESTROY=0
export ECON_OFFER_FEAT=1 ECON_MERGE_FEAT=1 SH_NO_AUTOSELL=1 SH_OFFER_LOCK=1

# Inverse speed reward: faster Hidden Core kill => steeply higher reward (max 5 + 25 + 70 = 100)
export ECON_REAL_SURV=5 ECON_REAL_FA=10 ECON_REAL_HC=20
export ECON_REAL_TB_MODE=inverse ECON_REAL_TB_T0=10 ECON_REAL_TB_FA_MAX=25 ECON_REAL_TB_HC_MAX=70

# RTX 5070 (12 GB VRAM) fast GPU training settings
export ECON_GPU_ROLL=1 ECON_BF16=1 ECON_FUSED_ADAM=1
export ECON_INFER=1 ECON_INFER_EVAL=1
export ECON_ROLL_TMP=1 ECON_ROLL_RM=1 ECON_SAVE_EVERY=5
export ECON_MB=256 ECON_EPOCHS=3
export ECON_KLC=0.0
export SH_HC_BRANCH="random:2"

# Ensure no conflicting single-ban env vars remain
unset SH_ONLY_CORE SH_BOND_BANS ECON_BAND

run_stage() {
  local name="$1" ver="$2" notes="$3" init_pt="$4" out_dir="$5" boss_json="$6" cur_json="$7" alpha="$8" ent="$9" lr="${10}" iters="${11}" games="${12}" jobs="${13}" eval_g="${14}" eval_ev="${15}"
  echo "============================================================"
  echo "[${name} / ${ver}] init=${init_pt} -> out=${out_dir}"
  echo "  bossrules=$(basename "$boss_json") curriculum=$(basename "$cur_json")"
  echo "  alpha=${alpha} ent=${ent} lr=${lr} iters=${iters} games=${games} jobs=${jobs}"
  echo "============================================================"
  export SH_BOSSRULES="$boss_json"
  export SH_CURRICULUM="$cur_json"
  export ECON_SIRA_ALPHA="$alpha"
  export ECON_ENT="$ent"
  export ECON_LR="$lr"
  export ECON_EVAL_GAMES="$eval_g"
  export ECON_EVAL_EVERY="$eval_ev"
  "$PY" training/econ/full/attn/ppo_attn.py "$init_pt" "$out_dir" "$iters" "$games" "$jobs"
  "$PY" "$CFG/watch_sira.py" "$out_dir" || true
  # Note: GitHub auto-benchmark & upload is handled by Windows train-siracusa.ps1 after WSL exits.
}

case "$STAGE" in
  smoke)
    rm -rf "$ROOT/runs/sira_smoke" /dev/shm/ppo_sira_smoke
    export SH_ENEMY_BUFFS="$ROOT/training/econ/full/enemy_buffs_single20.json"
    ECON_EPOCHS=1 run_stage "smoke" "smoke" "smoke test" "$ROOT/models/econ-v0.3.2.pt" "$ROOT/runs/sira_smoke" \
      "$CFG/bossrules_s1_1p_abyss.json" "$CFG/curriculum_s1.json" \
      1.0 0.006 5e-5 "${2:-1}" "${3:-12}" "${4:-6}" 6 1
    ;;
  stage1)
    export SH_ENEMY_BUFFS="$ROOT/training/econ/full/enemy_buffs_single20.json"
    run_stage "stage1" "v0.1-stage1" "1p Abyss baseline, alpha=1.0" \
      "$ROOT/models/econ-v0.3.2.pt" "$ROOT/runs/sira_s1" \
      "$CFG/bossrules_s1_1p_abyss.json" "$CFG/curriculum_s1.json" \
      1.0 0.006 5e-5 "${2:-100}" "${3:-400}" "${4:-12}" 40 5
    ;;
  stage15)
    INIT="$ROOT/runs/sira_s1/state.pt"
    [ -f "$INIT" ] || { echo "Missing $INIT"; exit 1; }
    export SH_ENEMY_BUFFS="$ROOT/training/econ/full/enemy_buffs_single20.json"
    run_stage "stage15" "v0.2-stage15" "1x Solo weaning, SH_STRICT_BANS=0, alpha=1.0" \
      "$INIT" "$ROOT/runs/sira_s15" \
      "$CFG/bossrules_s15_1x_solo.json" "$CFG/curriculum_s15.json" \
      1.0 0.008 6e-5 "${2:-60}" "${3:-400}" "${4:-12}" 40 5
    ;;
  stage15b)
    INIT="$ROOT/runs/sira_s15/state.pt"
    [ -f "$INIT" ] || { echo "Missing $INIT"; exit 1; }
    export SH_ENEMY_BUFFS="$ROOT/training/econ/full/enemy_buffs_single20.json"
    run_stage "stage15b" "v0.3-stage15b" "1x Solo real-shop generalization (unban 灵巧/助力/炎), 6-Sira/Victoria/Harmony, alpha=1.0" \
      "$INIT" "$ROOT/runs/sira_s15b" \
      "$CFG/bossrules_s15_1x_solo.json" "$CFG/curriculum_s15b.json" \
      1.0 0.005 5e-5 "${2:-120}" "${3:-400}" "${4:-12}" 40 5
    ;;
  stage15c)
    INIT="$ROOT/runs/sira_s15/state.pt"
    [ -f "$INIT" ] || { echo "Missing $INIT"; exit 1; }
    export SH_ENEMY_BUFFS="$ROOT/training/econ/full/enemy_buffs_single20.json"
    run_stage "stage15c" "v0.35-stage15c" "1x Solo Siracusa lock-in on real full shop (alpha=3.0 from sira_s15, anti-relapse)" \
      "$INIT" "$ROOT/runs/sira_s15c" \
      "$CFG/bossrules_s15_1x_solo.json" "$CFG/curriculum_s15c.json" \
      3.0 0.006 5e-5 "${2:-100}" "${3:-400}" "${4:-12}" 40 5
    ;;
  stage16)
    INIT="$ROOT/runs/sira_s2a/state.pt"
    [ -f "$INIT" ] || INIT="$ROOT/runs/sira_s15c/state.pt"
    [ -f "$INIT" ] || { echo "Missing $INIT"; exit 1; }
    export SH_ENEMY_BUFFS="$ROOT/training/econ/full/enemy_buffs_single20.json"
    run_stage "stage16" "v0.45-stage16" "1x Solo real-shop combat breakthrough (win-scaled alpha=0.80, from sira_s2a)" \
      "$INIT" "$ROOT/runs/sira_s16" \
      "$CFG/bossrules_s15_1x_solo.json" "$CFG/curriculum_s2.json" \
      0.80 0.005 5e-5 "${2:-140}" "${3:-400}" "${4:-12}" 40 5
    ;;
  stage2|stage2a)
    INIT="$ROOT/runs/sira_s16/state.pt"
    [ -f "$INIT" ] || INIT="$ROOT/runs/sira_s15c/state.pt"
    [ -f "$INIT" ] || INIT="$ROOT/runs/sira_s15/state.pt"
    [ -f "$INIT" ] || { echo "Missing $INIT"; exit 1; }
    export SH_ENEMY_BUFFS="$ROOT/training/econ/full/enemy_buffs_multi_abyss.json"
    run_stage "stage2a" "v0.5-stage2a2" "1p Abyss (1.5x) + Abyss waves from combat-proven stage16, win-scaled alpha=0.55" \
      "$INIT" "$ROOT/runs/sira_s2a2" \
      "$CFG/bossrules_s1_1p_abyss.json" "$CFG/curriculum_s2.json" \
      0.55 0.003 3.5e-5 "${2:-160}" "${3:-400}" "${4:-12}" 40 5
    ;;
  stage2b)
    INIT="$ROOT/runs/sira_s2a2/state.pt"
    [ -f "$INIT" ] || INIT="$ROOT/runs/sira_s2a/state.pt"
    [ -f "$INIT" ] || { echo "Missing $INIT"; exit 1; }
    export SH_ENEMY_BUFFS="$ROOT/training/econ/full/enemy_buffs_multi_abyss.json"
    run_stage "stage2b" "v0.6-stage2b" "2p Abyss (3x, 13M-28M) + Abyss waves, win-scaled alpha=0.25" \
      "$INIT" "$ROOT/runs/sira_s2b" \
      "$CFG/bossrules_s2_2p_abyss.json" "$CFG/curriculum_s3.json" \
      0.25 0.002 2.5e-5 "${2:-180}" "${3:-400}" "${4:-12}" 40 5
    ;;
  stage2c)
    INIT="$ROOT/runs/sira_s2b/state.pt"
    [ -f "$INIT" ] || { echo "Missing $INIT"; exit 1; }
    export SH_ENEMY_BUFFS="$ROOT/training/econ/full/enemy_buffs_multi_abyss.json"
    run_stage "stage2c" "v0.6-stage2c" "3p Abyss (4.5x, 19M-42M) + Abyss waves, alpha=0.25" \
      "$INIT" "$ROOT/runs/sira_s2c" \
      "$CFG/bossrules_s25_3p_abyss.json" "$CFG/curriculum_s3.json" \
      0.25 0.0018 2.2e-5 "${2:-170}" "${3:-400}" "${4:-12}" 40 5
    ;;
  stage3|stage3a)
    INIT="$ROOT/runs/sira_s2c/state.pt"
    [ -f "$INIT" ] || INIT="$ROOT/runs/sira_s2b/state.pt"
    [ -f "$INIT" ] || INIT="$ROOT/runs/sira_s2a/state.pt"
    [ -f "$INIT" ] || { echo "Missing $INIT"; exit 1; }
    export SH_ENEMY_BUFFS="$ROOT/training/econ/full/enemy_buffs_multi_abyss.json"
    run_stage "stage3a" "v0.7-stage3a" "4p Abyss full pool (6x, 32M-56M), pure RL alpha=0.0, lr=1.5e-5" \
      "$INIT" "$ROOT/runs/sira_s3a" \
      "$CFG/bossrules_s3_4p_abyss.json" "$CFG/curriculum_s3.json" \
      0.0 0.001 1.5e-5 "${2:-250}" "${3:-400}" "${4:-12}" 40 5
    ;;
  stage3b)
    INIT="$ROOT/runs/sira_s3a/state.pt"
    [ -f "$INIT" ] || { echo "Missing $INIT"; exit 1; }
    export SH_ENEMY_BUFFS="$ROOT/training/econ/full/enemy_buffs_multi_abyss.json"
    run_stage "stage3b" "v0.8-stage3b" "4p Abyss full pool (6x, 32M-56M), pure RL low-LR polish, lr=7e-6" \
      "$INIT" "$ROOT/runs/sira_s3b" \
      "$CFG/bossrules_s3_4p_abyss.json" "$CFG/curriculum_s3.json" \
      0.0 0.0005 7e-6 "${2:-260}" "${3:-400}" "${4:-12}" 40 5
    ;;
  stage3c)
    INIT="$ROOT/runs/sira_s3b/state.pt"
    [ -f "$INIT" ] || { echo "Missing $INIT"; exit 1; }
    export SH_ENEMY_BUFFS="$ROOT/training/econ/full/enemy_buffs_multi_abyss.json"
    run_stage "stage3c" "v0.8-stage3c" "4p Abyss full pool (6x), low-LR polish, lr=6e-6" \
      "$INIT" "$ROOT/runs/sira_s3c" \
      "$CFG/bossrules_s3_4p_abyss.json" "$CFG/curriculum_s3.json" \
      0.0 0.0005 6e-6 "${2:-220}" "${3:-400}" "${4:-12}" 40 5
    ;;
  sira_rocket)
    INIT="$ROOT/runs/sira_s15/state.pt"
    [ -f "$INIT" ] || { echo "Missing $INIT"; exit 1; }
    export SH_ENEMY_BUFFS="$ROOT/training/econ/full/enemy_buffs_single20.json"
    run_stage "sira_rocket" "v0.5-sira-rocket" "1x Solo Siracusa rocket (from v0.2, 37.5/37.5/25 curriculum mix, win-scaled alpha=1.0)" \
      "$INIT" "$ROOT/runs/sira_rocket" \
      "$CFG/bossrules_s15_1x_solo.json" "$CFG/curriculum_sira_rocket.json" \
      1.0 0.005 4.5e-5 "${2:-180}" "${3:-400}" "${4:-12}" 40 5
    ;;
  abyss_bridge)
    INIT="$ROOT/runs/sira_rocket/state.pt"
    [ -f "$INIT" ] || { echo "Missing $INIT"; exit 1; }
    export SH_ENEMY_BUFFS="$ROOT/training/econ/full/enemy_buffs_multi_abyss.json"
    run_stage "abyss_bridge" "v0.6-abyss-bridge" "2p Abyss (3x, 13M-28M) + Abyss waves, 75% real shop / 25% anchor, win-scaled alpha=0.45" \
      "$INIT" "$ROOT/runs/sira_abyss_bridge" \
      "$CFG/bossrules_s2_2p_abyss.json" "$CFG/curriculum_sira_bridge.json" \
      0.45 0.0025 3e-5 "${2:-180}" "${3:-400}" "${4:-12}" 40 5
    ;;
  abyss4p_pure)
    INIT="$ROOT/runs/sira_abyss_bridge/state.pt"
    [ -f "$INIT" ] || INIT="$ROOT/runs/sira_rocket/state.pt"
    [ -f "$INIT" ] || { echo "Missing $INIT"; exit 1; }
    export SH_ENEMY_BUFFS="$ROOT/training/econ/full/enemy_buffs_multi_abyss.json"
    run_stage "abyss4p_pure" "v0.7-abyss4p-pure" "4p Abyss full pool (6x, 32M-56M) + Abyss waves, 100% real shop, pure RL alpha=0.0, lr=1.8e-5" \
      "$INIT" "$ROOT/runs/sira_abyss4p_pure" \
      "$CFG/bossrules_s3_4p_abyss.json" "$CFG/curriculum_s3.json" \
      0.0 0.0012 1.8e-5 "${2:-220}" "${3:-400}" "${4:-12}" 40 5
    ;;
  abyss4p_final)
    INIT="$ROOT/runs/sira_abyss4p_pure/state.pt"
    [ -f "$INIT" ] || { echo "Missing $INIT"; exit 1; }
    export SH_ENEMY_BUFFS="$ROOT/training/econ/full/enemy_buffs_multi_abyss.json"
    run_stage "abyss4p_final" "v0.8-abyss4p-final" "4p Abyss full pool (6x, 32M-56M), pure RL alpha=0.0 low-LR polish, lr=7e-6" \
      "$INIT" "$ROOT/runs/sira_abyss4p_final" \
      "$CFG/bossrules_s3_4p_abyss.json" "$CFG/curriculum_s3.json" \
      0.0 0.0005 7e-6 "${2:-200}" "${3:-400}" "${4:-12}" 40 5
    ;;
  sira_master)
    INIT="$ROOT/runs/sira_s15c/state.pt"
    [ -f "$INIT" ] || INIT="$ROOT/runs/sira_s15/state.pt"
    [ -f "$INIT" ] || { echo "Missing $INIT"; exit 1; }
    export SH_ENEMY_BUFFS="$ROOT/training/econ/full/enemy_buffs_single20.json"
    export ECON_SIRA_GATE=0.85
    run_stage "sira_master" "v0.6-sira-master" "1x Solo 100% real full shop, multiplicative Siracusa gate=0.85 + alpha=0.60 (from sira_s15c)" \
      "$INIT" "$ROOT/runs/sira_master" \
      "$CFG/bossrules_s15_1x_solo.json" "$CFG/curriculum_s2.json" \
      0.60 0.005 5e-5 "${2:-180}" "${3:-400}" "${4:-12}" 40 5
    ;;
  abyss2p_sira)
    INIT="$ROOT/runs/sira_master/state.pt"
    [ -f "$INIT" ] || { echo "Missing $INIT"; exit 1; }
    export SH_ENEMY_BUFFS="$ROOT/training/econ/full/enemy_buffs_multi_abyss.json"
    export ECON_SIRA_GATE=0.45
    run_stage "abyss2p_sira" "v0.7-abyss2p-sira" "2p Abyss (3x, 13M-28M) + Abyss waves + 100% real shop, decaying gate=0.45 alpha=0.30" \
      "$INIT" "$ROOT/runs/sira_abyss2p" \
      "$CFG/bossrules_s2_2p_abyss.json" "$CFG/curriculum_s3.json" \
      0.30 0.0025 3e-5 "${2:-180}" "${3:-400}" "${4:-12}" 40 5
    ;;
  abyss4p_sira)
    INIT="$ROOT/runs/sira_abyss2p/state.pt"
    [ -f "$INIT" ] || INIT="$ROOT/runs/sira_master/state.pt"
    [ -f "$INIT" ] || { echo "Missing $INIT"; exit 1; }
    export SH_ENEMY_BUFFS="$ROOT/training/econ/full/enemy_buffs_multi_abyss.json"
    # 6x amplified Boss DPS gradient for 4p Abyss full HP pool (32M-56M) so every 1M Boss dmg gives strong PPO signal
    export ECON_REAL_SURV=5 ECON_REAL_FA=60 ECON_REAL_HC=80
    export ECON_REAL_TB_FA_MAX=100 ECON_REAL_TB_HC_MAX=200
    export ECON_SIRA_GATE=0.20
    run_stage "abyss4p_sira" "v0.8-abyss4p-dps" "4p Abyss full pool (6x, 32M-56M) + 6x Boss DPS gradient (FA=60/HC=80), gate=0.20 alpha=0.0" \
      "$INIT" "$ROOT/runs/sira_abyss4p" \
      "$CFG/bossrules_s3_4p_abyss.json" "$CFG/curriculum_s3.json" \
      0.0 0.002 2.5e-5 "${2:-140}" "${3:-400}" "${4:-12}" 40 5
    ;;
  abyss4p_pure2)
    INIT="$ROOT/runs/sira_abyss4p/state.pt"
    [ -f "$INIT" ] || { echo "Missing $INIT"; exit 1; }
    export SH_ENEMY_BUFFS="$ROOT/training/econ/full/enemy_buffs_multi_abyss.json"
    export ECON_REAL_SURV=5 ECON_REAL_FA=60 ECON_REAL_HC=80
    export ECON_REAL_TB_FA_MAX=100 ECON_REAL_TB_HC_MAX=200
    export ECON_SIRA_GATE=0.0
    run_stage "abyss4p_pure2" "v0.9-abyss4p-pure" "4p Abyss full pool (6x, 32M-56M) PURE RL polish (FA=60/HC=80, gate=0.0 alpha=0.0, lr=1e-5)" \
      "$INIT" "$ROOT/runs/sira_abyss4p_pure2" \
      "$CFG/bossrules_s3_4p_abyss.json" "$CFG/curriculum_s3.json" \
      0.0 0.0008 1e-5 "${2:-135}" "${3:-400}" "${4:-12}" 40 5
    ;;
  abyss4p_v09)
    INIT="$ROOT/sira_abyss/checkpoints/rtx5080_v2_s3/net_latest.pt"
    [ -f "$INIT" ] || { echo "Missing $INIT"; exit 1; }
    export SH_ENEMY_BUFFS="$ROOT/training/econ/full/enemy_buffs_multi_abyss.json"
    export ECON_REAL_SURV=5 ECON_REAL_FA=60 ECON_REAL_HC=80
    export ECON_REAL_TB_FA_MAX=100 ECON_REAL_TB_HC_MAX=200
    export ECON_SIRA_GATE=0.0
    export ECON_KLC=0.001
    run_stage "abyss4p_v09" "v0.90-rtx5070-abyss4p-s3" "4p Abyss full pool (6x, 32M-56M) from RTX5080 v0.85: 6x Boss DPS gradient (FA=60/HC=80) + breakpoint-capped alpha=0.60 + KL=0.001" \
      "$INIT" "$ROOT/runs/sira_abyss4p_v09" \
      "$CFG/bossrules_s3_4p_abyss.json" "$CFG/curriculum_s3.json" \
      0.60 0.001 1.5e-5 "${2:-135}" "${3:-400}" "${4:-12}" 40 5
    ;;
  autoface_v091)
    INIT="$ROOT/sira_abyss/checkpoints/rtx5080_v2_s3/net_latest.pt"
    [ -f "$INIT" ] || { echo "Missing $INIT"; exit 1; }
    export SH_ENEMY_BUFFS="$ROOT/training/econ/full/enemy_buffs_multi_abyss.json"
    export ECON_AUTO_FACE=1
    export ECON_REAL_SURV=5 ECON_REAL_FA=30 ECON_REAL_HC=50
    export ECON_REAL_TB_FA_MAX=60 ECON_REAL_TB_HC_MAX=140
    export ECON_SIRA_GATE=0.25
    export ECON_KLC=0.001
    run_stage "autoface_v091" "v0.91-autoface-sira" "ECON_AUTO_FACE=1 test from v0.85 on 2p Abyss (FA=30/HC=50, alpha=0.80, gate=0.25, KL=0.001)" \
      "$INIT" "$ROOT/runs/sira_autoface_v091" \
      "$CFG/bossrules_s2_2p_abyss.json" "$CFG/curriculum_s3.json" \
      0.80 0.0015 2e-5 "${2:-65}" "${3:-400}" "${4:-12}" 40 5
    ;;
  pure_sira_1x)
    INIT="$ROOT/runs/sira_bc_pure/net_bc_v23.pt"
    [ -f "$INIT" ] || INIT="$ROOT/sira_abyss/checkpoints/sira_v23_bc_v093/net_latest.pt"
    [ -f "$INIT" ] || { echo "Missing $INIT"; exit 1; }
    export SH_ENEMY_BUFFS="$ROOT/training/econ/full/enemy_buffs_single20.json"
    export ECON_GEN_RS="$ROOT/models/placement-v0.3.0.genrs"
    export ECON_GEN_MODE=b
    export ECON_AUTO_FACE=1
    export ECON_SIRA_PURITY=1
    export ECON_SIRA_GATE=0.95
    export ECON_KLC=0.0
    run_stage "pure_sira_1x" "v0.94-pure-sira-1x" "Pure Siracusa anti-Precision PPO on 1x Solo (from pure-Sira BC + v0.4.0 + placement-v0.3.0 + AUTO_FACE=1, purity=1, gate=0.95, alpha=0.85, KL=0)" \
      "$INIT" "$ROOT/runs/sira_pure_1x" \
      "$CFG/bossrules_s15_1x_solo.json" "$CFG/curriculum_s3.json" \
      0.85 0.008 4.5e-5 "${2:-100}" "${3:-400}" "${4:-12}" 40 5
    ;;
  v23_s1_1p)
    INIT="$ROOT/models/siracusa_v23_base.pt"
    [ -f "$INIT" ] || { echo "Missing $INIT"; exit 1; }
    export SH_ENEMY_BUFFS="$ROOT/training/econ/full/enemy_buffs_multi_abyss.json"
    export ECON_GEN_RS_NORMAL="$ROOT/models/siracusa-gen3.genrs"
    export ECON_GEN_RS="$ROOT/models/siracusa-told1.genrs"
    export ECON_GEN_MODE=b
    export ECON_AUTO_FACE=1
    export ECON_SIRA_PURITY=1
    export ECON_SIRA_GATE=0.80
    export ECON_VWARM=4
    export ECON_KLC=0.0005
    export ECON_REAL_SURV=8 ECON_REAL_FA=20 ECON_REAL_HC=40
    export ECON_REAL_TB_FA_MAX=45 ECON_REAL_TB_HC_MAX=120
    run_stage "v23_s1_1p" "v0.96-v23-s1-1p" "JayziLi siracusa-v23 warmstart + gen3/told1 dual placement -> 1p Abyss waves + Suzuran/Chiave dual-band + Kjerag/Victoria 2nd multiplier + 3/3 Investor (VWARM=4, alpha=0.75)" \
      "$INIT" "$ROOT/runs/sira_v23_s1_1p" \
      "$CFG/bossrules_s1_1p_abyss.json" "$CFG/curriculum_s3.json" \
      0.75 0.004 2.0e-5 "${2:-60}" "${3:-400}" "${4:-12}" 40 5
    ;;
  v23_s2_2p)
    INIT="$ROOT/runs/sira_v23_s1_1p/net_059.pt"
    [ -f "$INIT" ] || INIT="$ROOT/sira_abyss/checkpoints/sira_v23_s1_1p_v096/net_latest.pt"
    [ -f "$INIT" ] || { echo "Missing $INIT"; exit 1; }
    export SH_ENEMY_BUFFS="$ROOT/training/econ/full/enemy_buffs_multi_abyss.json"
    export ECON_GEN_RS_NORMAL="$ROOT/models/siracusa-gen3.genrs"
    export ECON_GEN_RS="$ROOT/models/siracusa-told1.genrs"
    export ECON_GEN_MODE=b
    export ECON_AUTO_FACE=1
    export ECON_SIRA_PURITY=1
    export ECON_SIRA_GATE=0.70
    export ECON_VWARM=3
    export ECON_KLC=0.0
    export ECON_REAL_SURV=8 ECON_REAL_FA=35 ECON_REAL_HC=65
    export ECON_REAL_TB_FA_MAX=70 ECON_REAL_TB_HC_MAX=180
    run_stage "v23_s2_2p" "v0.97-v23-s2-2p" "v23-evolved 2p Abyss (3x, 13M-28M) + gen3/told1 + Kjerag/Victoria 2nd multiplier + Investor + multi-Bellone (KLC=0, VWARM=3, alpha=0.55, ent=0.0045)" \
      "$INIT" "$ROOT/runs/sira_v23_s2_2p" \
      "$CFG/bossrules_s2_2p_abyss.json" "$CFG/curriculum_s3.json" \
      0.55 0.0045 2.0e-5 "${2:-80}" "${3:-400}" "${4:-12}" 40 5
    ;;
  v23_s3_4p)
    INIT="$ROOT/runs/sira_v23_s2_2p/state.pt"
    [ -f "$INIT" ] || INIT="$ROOT/runs/sira_v23_s1_1p/state.pt"
    [ -f "$INIT" ] || { echo "Missing $INIT"; exit 1; }
    export SH_ENEMY_BUFFS="$ROOT/training/econ/full/enemy_buffs_multi_abyss.json"
    export ECON_GEN_RS_NORMAL="$ROOT/models/siracusa-gen3.genrs"
    export ECON_GEN_RS="$ROOT/models/siracusa-told1.genrs"
    export ECON_GEN_MODE=b
    export ECON_AUTO_FACE=1
    export ECON_SIRA_PURITY=1
    export ECON_SIRA_GATE=0.30
    export ECON_VWARM=2
    export ECON_KLC=0.0002
    export ECON_REAL_SURV=6 ECON_REAL_FA=60 ECON_REAL_HC=80
    export ECON_REAL_TB_FA_MAX=100 ECON_REAL_TB_HC_MAX=200
    run_stage "v23_s3_4p" "v0.98-v23-s3-4p" "v23-evolved 4p Abyss full pool (6x, 32M-56M) speedkill + gen3/told1 (alpha=0.15)" \
      "$INIT" "$ROOT/runs/sira_v23_s3_4p" \
      "$CFG/bossrules_s3_4p_abyss.json" "$CFG/curriculum_s3.json" \
      0.15 0.0015 1.2e-5 "${2:-120}" "${3:-400}" "${4:-12}" 40 5
    ;;
  pure_sira_lv6_v2)
    INIT="$ROOT/runs/sira_pure_1x_lv6/net_014.pt"
    [ -f "$INIT" ] || INIT="$ROOT/sira_abyss/checkpoints/sira_pure_1x_v094/net_latest.pt"
    [ -f "$INIT" ] || { echo "Missing $INIT"; exit 1; }
    export SH_ENEMY_BUFFS="$ROOT/training/econ/full/enemy_buffs_single20.json"
    export ECON_GEN_RS="$ROOT/models/placement-v0.3.0.genrs"
    export ECON_GEN_MODE=b
    export ECON_AUTO_FACE=1
    export ECON_SIRA_PURITY=1
    export ECON_SIRA_GATE=0.90
    export ECON_VWARM=2
    export ECON_KLC=0.0
    run_stage "pure_sira_lv6_v2" "v0.95-pure-sira-lv6-v2" "Pure 6-Siracusa Lv5/Lv6 + Investor + Kjerag/Vic strong-gradient ascension (from lv6_it14: 67.5% 6-Sira, 72.5% FA, 0% Precision; VWARM=2, alpha=1.0, ent=0.0065)" \
      "$INIT" "$ROOT/runs/sira_pure_lv6_v2" \
      "$CFG/bossrules_s15_1x_solo.json" "$CFG/curriculum_s3.json" \
      1.0 0.0065 4.0e-5 "${2:-100}" "${3:-400}" "${4:-12}" 40 5
    ;;
  pure_sira_strict)
    INIT="$ROOT/runs/sira_pure_v093/net_024.pt"
    [ -f "$INIT" ] || INIT="$ROOT/sira_abyss/checkpoints/sira_v23_bc_v093/net_latest.pt"
    [ -f "$INIT" ] || { echo "Missing $INIT"; exit 1; }
    export SH_ENEMY_BUFFS="$ROOT/training/econ/full/enemy_buffs_single20.json"
    export ECON_GEN_RS="$ROOT/models/placement-v0.3.0.genrs"
    export ECON_GEN_MODE=b
    export ECON_AUTO_FACE=1
    export ECON_SIRA_PURITY=1
    export ECON_SIRA_GATE=0.90
    export ECON_VWARM=3
    export ECON_KLC=0.0
    run_stage "pure_sira_strict" "v0.95-pure-sira-strict" "Strict zero-loophole purity_gate (pg=0.0 on Precision3/Arcane3/Skillful4) from v093_it24 (82.5% Lv5/6 + ent=0.60 + 45% HC, VWARM=3, KLC=0, alpha=1.2)" \
      "$INIT" "$ROOT/runs/sira_pure_strict" \
      "$CFG/bossrules_s15_1x_solo.json" "$CFG/curriculum_s3.json" \
      1.2 0.007 3.0e-5 "${2:-100}" "${3:-400}" "${4:-12}" 40 5
    ;;
  pure_sira_v093)
    INIT="$ROOT/sira_abyss/checkpoints/sira_v23_bc_v093/net_latest.pt"
    [ -f "$INIT" ] || { echo "Missing $INIT"; exit 1; }
    export SH_ENEMY_BUFFS="$ROOT/training/econ/full/enemy_buffs_single20.json"
    export ECON_GEN_RS="$ROOT/models/placement-v0.3.0.genrs"
    export ECON_GEN_MODE=b
    export ECON_AUTO_FACE=1
    export ECON_SIRA_PURITY=1
    export ECON_SIRA_GATE=0.90
    export ECON_VWARM=4
    export ECON_KLC=0.0005
    run_stage "pure_sira_v093" "v0.95-pure-sira-v093" "Pure Siracusa from v0.93-v23-bc with ECON_VWARM=4 critic warmup (prevents KL=0.56 BC shock, keeps Lv5/6 + HC kill, purges Precision via purity=1, gate=0.90, alpha=1.0, ent=0.005, lr=2.5e-5)" \
      "$INIT" "$ROOT/runs/sira_pure_v093" \
      "$CFG/bossrules_s15_1x_solo.json" "$CFG/curriculum_s3.json" \
      1.0 0.005 2.5e-5 "${2:-100}" "${3:-400}" "${4:-12}" 40 5
    ;;
  pure_sira_1x_lv6)
    INIT="$ROOT/sira_abyss/checkpoints/sira_pure_1x_v094/net_latest.pt"
    [ -f "$INIT" ] || INIT="$ROOT/runs/sira_pure_1x/net_099.pt"
    [ -f "$INIT" ] || { echo "Missing $INIT"; exit 1; }
    export SH_ENEMY_BUFFS="$ROOT/training/econ/full/enemy_buffs_single20.json"
    export ECON_GEN_RS="$ROOT/models/placement-v0.3.0.genrs"
    export ECON_GEN_MODE=b
    export ECON_AUTO_FACE=1
    export ECON_SIRA_PURITY=1
    export ECON_SIRA_GATE=0.90
    export ECON_KLC=0.0
    run_stage "pure_sira_1x_lv6" "v0.95-pure-sira-lv6" "Pure Siracusa Lv5/Lv6 + Investor + Kjerag/Vic + 1x HC speedkill ascension (from v0.94 fresh optim, purity=1, gate=0.90, alpha=0.80, ent=0.010)" \
      "$INIT" "$ROOT/runs/sira_pure_1x_lv6" \
      "$CFG/bossrules_s15_1x_solo.json" "$CFG/curriculum_s3.json" \
      0.80 0.010 4.5e-5 "${2:-100}" "${3:-400}" "${4:-12}" 40 5
    ;;
  pure_sira_1p)
    INIT="$ROOT/runs/sira_pure_1x_lv6/state.pt"
    [ -f "$INIT" ] || INIT="$ROOT/sira_abyss/checkpoints/sira_pure_1x_v094/net_latest.pt"
    [ -f "$INIT" ] || { echo "Missing $INIT"; exit 1; }
    export SH_ENEMY_BUFFS="$ROOT/training/econ/full/enemy_buffs_multi_abyss.json"
    export ECON_GEN_RS="$ROOT/models/placement-v0.3.0.genrs"
    export ECON_GEN_MODE=b
    export ECON_AUTO_FACE=1
    export ECON_SIRA_PURITY=1
    export ECON_SIRA_GATE=0.85
    export ECON_REAL_SURV=8 ECON_REAL_FA=25 ECON_REAL_HC=50
    export ECON_REAL_TB_FA_MAX=50 ECON_REAL_TB_HC_MAX=140
    export ECON_KLC=0.0
    run_stage "pure_sira_1p" "v0.955-pure-sira-1p" "Pure Siracusa 1p Abyss (1.5x) + multi_abyss waves bridge (from lv6, purity=1, gate=0.85, alpha=0.70)" \
      "$INIT" "$ROOT/runs/sira_pure_1p" \
      "$CFG/bossrules_s1_1p_abyss.json" "$CFG/curriculum_s3.json" \
      0.70 0.005 3.5e-5 "${2:-80}" "${3:-400}" "${4:-12}" 40 5
    ;;
  pure_sira_2p)
    INIT="$ROOT/runs/sira_pure_1p/state.pt"
    [ -f "$INIT" ] || INIT="$ROOT/runs/sira_pure_1x_lv6/state.pt"
    [ -f "$INIT" ] || INIT="$ROOT/sira_abyss/checkpoints/sira_pure_1x_v094/net_latest.pt"
    [ -f "$INIT" ] || { echo "Missing $INIT"; exit 1; }
    export SH_ENEMY_BUFFS="$ROOT/training/econ/full/enemy_buffs_multi_abyss.json"
    export ECON_GEN_RS="$ROOT/models/placement-v0.3.0.genrs"
    export ECON_GEN_MODE=b
    export ECON_AUTO_FACE=1
    export ECON_SIRA_PURITY=1
    export ECON_SIRA_GATE=0.75
    export ECON_REAL_SURV=8 ECON_REAL_FA=35 ECON_REAL_HC=65
    export ECON_REAL_TB_FA_MAX=70 ECON_REAL_TB_HC_MAX=180
    export ECON_KLC=0.0
    run_stage "pure_sira_2p" "v0.96-pure-sira-2p" "Pure Siracusa 2p Abyss (3x, 13M-28M) multi-multiplier + Investor ramp (purity=1, gate=0.75, alpha=0.55)" \
      "$INIT" "$ROOT/runs/sira_pure_2p" \
      "$CFG/bossrules_s2_2p_abyss.json" "$CFG/curriculum_s3.json" \
      0.55 0.0035 3e-5 "${2:-100}" "${3:-400}" "${4:-12}" 40 5
    ;;
  pure_sira_4p)
    INIT="$ROOT/runs/sira_pure_2p/state.pt"
    [ -f "$INIT" ] || { echo "Missing $INIT"; exit 1; }
    export SH_ENEMY_BUFFS="$ROOT/training/econ/full/enemy_buffs_multi_abyss.json"
    export ECON_GEN_RS="$ROOT/models/placement-v0.3.0.genrs"
    export ECON_GEN_MODE=b
    export ECON_AUTO_FACE=1
    export ECON_SIRA_PURITY=1
    export ECON_SIRA_GATE=0.55
    export ECON_REAL_SURV=5 ECON_REAL_FA=60 ECON_REAL_HC=80
    export ECON_REAL_TB_FA_MAX=100 ECON_REAL_TB_HC_MAX=200
    export ECON_KLC=0.0
    run_stage "pure_sira_4p" "v0.96-pure-sira-4p" "Pure Siracusa 4p Abyss full pool (6x, 32M-56M) speedkill (v0.4.0 + placement-v0.3.0 + AUTO_FACE=1, purity=1, gate=0.55, alpha=0.25)" \
      "$INIT" "$ROOT/runs/sira_pure_4p" \
      "$CFG/bossrules_s3_4p_abyss.json" "$CFG/curriculum_s3.json" \
      0.25 0.002 2e-5 "${2:-120}" "${3:-400}" "${4:-12}" 40 5
    ;;
  *)
    echo "Unknown stage: $STAGE"
    exit 2
    ;;
esac
