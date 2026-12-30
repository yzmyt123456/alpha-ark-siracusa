# AlphaArk · 叙拉古多乘区极速击杀专项分支

基于 [Archettto/alpha-ark](https://github.com/Archettto/alpha-ark)（GPL-3.0-or-later）与 [sganggs/Stronghold-Protocol](https://github.com/sganggs/Stronghold-Protocol) 二次开发，目标是在 **RTX 5070 (12 GB)** 上训练面向 **四人联机终极模拟满员血池** 的 **叙拉古多乘区极速击杀模型**（铃兰 `band_gain` + 贾维 `band_bond` 混训、自适应 Ban 位）。

## 主要改动

1. **Rust 引擎技能移植**
   - 贝洛内 S1「家主的余裕」（`skchr_demetr_1`，`engine/src/sim/content/kits/batch_a/guards.rs`）
   - 斥罪 S1「一锤定音」（`skchr_judge_1`，`engine/src/sim/content/kits/batch_a/guards.rs`）
   - 锏 S1「纯粹的武力」（`skchr_blkkgt_1`，`engine/src/sim/content/kits/blkkgt.rs`）
   - 配套专属配装 `sira_abyss/cfg/loadout_sira_v3_1_1.json`（空弦 1 / 贝洛内 1 / 锏 1 / 斥罪 1 / 荒芜拉普兰德 2 / 魔王 2）
2. **还原实机 Ban 位规则（`SH_STRICT_BANS=0`）**
   - 在 `engine/src/curriculum.rs` 中增加 `SH_STRICT_BANS` 开关；设 `SH_STRICT_BANS=0` 时，被 Ban 的核心盟约仅移出对应单核干员，仍可按实机规则通过 **魔王（调和 +1）+ 锏 / 变形同构体 + 谢拉格不融冰 / 维式重锤** 强行点亮并叠层。
3. **可衰减涌现引导（`training/econ/full/sira_shaping.py`）**
   - 通过 `ECON_SIRA_ALPHA` 控制（阶段 1/1.5 = `1.0`，阶段 2 = `0.35`，阶段 3 = `0.0` 纯极速击杀精调）。
   - 引导内容：6 叙拉古、谢拉格/维多利亚多乘区自适应与转职大 C、迅捷 229 层 / 不屈 205 层 100% 质变、场下三件套（投资人/奇迹/远见）、忍冬/锏/哈洛德不点亮叠层与转职叠层发动机。
4. **WSL2 GPU 推理修复 & 自动上传**
   - 修复 `training/econ/full/attn/ppo_attn.py` 在 WSL `/mnt/c/` 路径下 `AF_UNIX` Socket 失败问题（自动落盘 `/tmp`）。
   - 每次训练阶段完成后自动调用 `sira_abyss/scripts/upload_run.ps1` 导出最新权重与训练日志并推送至 GitHub。

## 版本里程碑与效果追踪

每次阶段训练结束后，会自动导出最新 Rust/PyTorch 权重、在统一标准集（**4p Abyss 终极满员血池 60 局 + 1x Solo 40 局**）上跑完基准测试并打版本 Tag 上传，完整版本对比与 Top-3 阵容详见：[MILESTONES.md](MILESTONES.md)（各版本详细评测见 `checkpoints/<stage>/bench.md`）。

## 目录结构

- `sira_abyss/cfg/`：分阶段终极血池规则、自适应课程、专属配装表与 `simdata`、训练与监控脚本
- `sira_abyss/checkpoints/`：各阶段产出的最新 `.pt` 权重、Rust 推理导出权重、训练日志与指标摘要
- `sira_abyss/scripts/`：Windows PowerShell 一键启动、评估、训练与自动上传脚本
