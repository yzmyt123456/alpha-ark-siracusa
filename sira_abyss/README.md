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
   - 引导内容：6 叙拉古、谢拉格/维多利亚多乘区自适应与转职大 C、迅捷 229 层 / 不屈 205 层 100% 质变、场下三件套（投资人 100L / 奇迹 100L / 远见 80L·150L 严格截断，过质变不再白送分）、金铃兰 / 谢转忍冬精2 / 叙拉古转锏精2、忍冬/锏/哈洛德不点亮叠层与转职叠层发动机。
4. **高玩策略老师冷启动（`ECON_SIRA_TEACHER`，默认关闭）**
   - 在 `engine/src/env.rs` 中新增可选的 `ECON_SIRA_TEACHER` 策略老师（v2.2）：面向「二本叙」卡 2 本稳血发育节奏、缪尔赛思（变形同构体批发）、奥斯塔（免费刷新电表倒转）、耶拉（不融冰批发）、精打细算玩偶 / 复奏 / 安洁莉娜 / 金异拉、投资人 100L（锡人/可露希尔/塞雷娅，达标自动停手并让塞雷娅转站魔王/安洁莉娜）、金铃兰 / 谢转忍冬精2 / 叙转锏精2 与 6 叙拉古；用于采集专家轨迹做行为克隆（BC）冷启动破除 0% 先验，再接 PPO 爬坡。
5. **轻量化后置站位对齐（`ECON_AUTO_FACE=1`，默认关闭）**
   - 在 `engine/src/prepsim.rs` 与 `engine/src/env.rs` 中新增可选的 `ECON_AUTO_FACE=1` 站位后处理（无需 `ECON_LAYOUT_CHOICE` 或 `lay` 输入即可在 `econ-v0.3.2` 底座权重上生效）：常规回合（R1–R13）在布阵完成后自动对齐 **铃兰 / 金铃兰（前 1/2 格）** 与 **塞雷娅（前 1 格）** 面向场上高价值目标（忍冬/锏/缪尔赛思/耶拉/奥斯塔/锡人、可露希尔/魔王/安洁莉娜），遵循投资人 100L / 迅捷 229L / 不屈 205L 质变截断并保护原攻击朝向与 Boss 局站位。
6. **跨平台构建 & WSL2 GPU 推理修复 & 自动上传**
   - 修复 `training/econ/full/attn/ppo_attn.py` 在 WSL `/mnt/c/` 路径下 `AF_UNIX` Socket 失败问题（自动落盘 `/tmp`）。
   - `engine/Cargo.toml` 与 `engine/src/bin/sh_env.rs` 对 `mimalloc` 加上 `cfg(not(windows))`，同时兼容 Linux/WSL2（保留 `lto = "fat"` 与 `mimalloc`）和 Windows 原生训练。
   - 每次训练阶段完成后自动调用 `sira_abyss/scripts/upload_run.ps1` 导出最新权重与训练日志并推送至 GitHub。

## 版本里程碑与效果追踪

每次阶段训练结束后，会自动导出最新 Rust/PyTorch 权重、在统一标准集（**4p Abyss 终极满员血池 60 局 + 1x Solo 40 局**，RTX 5080 分支为 128 局 6 套件评测）上跑完基准测试并打版本 Tag 上传，完整版本对比与 Top-3 阵容详见：[MILESTONES.md](MILESTONES.md)（各版本详细评测见 `checkpoints/<stage>/bench.md`）。

## 目录结构

- `sira_abyss/cfg/`：分阶段终极血池规则、自适应课程、专属配装表与 `simdata`、训练与监控脚本
- `sira_abyss/checkpoints/`：各阶段产出的最新 `.pt` 权重、Rust 推理导出权重、训练日志与指标摘要
- `sira_abyss/rtx5080_hybrid/`：RTX 5080 防遗忘混池、BC 高玩老师冷启动与 2p→3p→4p Abyss 爬坡脚本与课程配置
- `sira_abyss/scripts/`：Windows PowerShell 一键启动、评估、训练与自动上传脚本
