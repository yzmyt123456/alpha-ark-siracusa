#!/bin/bash
# Siracusa multi-multiplier fast-kill training runner (mixed 铃兰 + 贾维, 4-player Abyss full-pool target)
# Usage: bash runs/sira_abyss_cfg/train_stage.sh <smoke|stage1|stage2|stage3|all> [iters] [games] [jobs]
set -euo pipefail

STAGE="${1:-stage1}"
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
  local name="$1" init_pt="$2" out_dir="$3" boss_json="$4" cur_json="$5" alpha="$6" ent="$7" lr="$8" iters="$9" games="${10}" jobs="${11}" eval_g="${12}" eval_ev="${13}"
  echo "============================================================"
  echo "[${name}] init=${init_pt} -> out=${out_dir}"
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
  if [ "${SIRA_AUTO_UPLOAD:-1}" = "1" ] && [ "$name" != "smoke" ]; then
    echo "[$name] Auto-uploading checkpoint & logs to GitHub..."
    /mnt/c/Windows/System32/WindowsPowerShell/v1.0/powershell.exe -NoProfile -ExecutionPolicy Bypass \
      -File 'C:\weishu\alpha-ark\sira_abyss\scripts\upload_run.ps1' -Stage "$name" -RunDir "$out_dir" || \
      echo "[$name] WARNING: GitHub auto-upload failed (run upload_run.ps1 manually to retry)"
  fi
}

case "$STAGE" in
  smoke)
    rm -rf "$ROOT/runs/sira_smoke" /dev/shm/ppo_sira_smoke
    export SH_ENEMY_BUFFS="$ROOT/training/econ/full/enemy_buffs_single20.json"
    ECON_EPOCHS=1 run_stage "smoke" "$ROOT/models/econ-v0.3.2.pt" "$ROOT/runs/sira_smoke" \
      "$CFG/bossrules_s1_1p_abyss.json" "$CFG/curriculum_s1.json" \
      1.0 0.006 5e-5 "${2:-1}" "${3:-12}" "${4:-6}" 6 1
    ;;
  stage1)
    # Stage 1 uses single20 wave buffs so emerging Siracusa builds survive R1-R13 and reach Boss/shaping cleanly
    export SH_ENEMY_BUFFS="$ROOT/training/econ/full/enemy_buffs_single20.json"
    run_stage "stage1" "$ROOT/models/econ-v0.3.2.pt" "$ROOT/runs/sira_s1" \
      "$CFG/bossrules_s1_1p_abyss.json" "$CFG/curriculum_s1.json" \
      1.0 0.006 5e-5 "${2:-100}" "${3:-400}" "${4:-12}" 40 5
    ;;
  stage15)
    INIT15="$ROOT/runs/sira_s1/state.pt"
    [ -f "$INIT15" ] || { echo "Missing $INIT15 — finish stage1 first"; exit 1; }
    export SH_ENEMY_BUFFS="$ROOT/training/econ/full/enemy_buffs_single20.json"
    run_stage "stage15" "$INIT15" "$ROOT/runs/sira_s15" \
      "$CFG/bossrules_s15_1x_solo.json" "$CFG/curriculum_s15.json" \
      1.0 0.008 6e-5 "${2:-60}" "${3:-400}" "${4:-12}" 40 5
    ;;
  stage2)
    INIT2="$ROOT/runs/sira_s15/state.pt"
    [ -f "$INIT2" ] || INIT2="$ROOT/runs/sira_s1/state.pt"
    [ -f "$INIT2" ] || { echo "Missing $INIT2 — finish stage1/stage15 first"; exit 1; }
    export SH_ENEMY_BUFFS="$ROOT/training/econ/full/enemy_buffs_multi_abyss.json"
    run_stage "stage2" "$INIT2" "$ROOT/runs/sira_s2" \
      "$CFG/bossrules_s2_2p_abyss.json" "$CFG/curriculum_s2.json" \
      0.35 0.002 3e-5 "${2:-60}" "${3:-400}" "${4:-12}" 40 5
    ;;
  stage3)
    INIT3="$ROOT/runs/sira_s2/state.pt"
    [ -f "$INIT3" ] || { echo "Missing $INIT3 — finish stage2 first"; exit 1; }
    export SH_ENEMY_BUFFS="$ROOT/training/econ/full/enemy_buffs_multi_abyss.json"
    run_stage "stage3" "$INIT3" "$ROOT/runs/sira_s3" \
      "$CFG/bossrules_s3_4p_abyss.json" "$CFG/curriculum_s3.json" \
      0.0 0.001 1.5e-5 "${2:-80}" "${3:-400}" "${4:-12}" 40 5
    ;;
  all)
    bash "$0" stage1 "${2:-50}" "${3:-400}" "${4:-12}"
    bash "$0" stage2 "${2:-60}" "${3:-400}" "${4:-12}"
    bash "$0" stage3 "${2:-80}" "${3:-400}" "${4:-12}"
    ;;
  *)
    echo "Unknown stage: $STAGE (use smoke|stage1|stage2|stage3|all)"
    exit 2
    ;;
esac
