# RTX 5080 混池防遗忘 + 高玩老师 BC 冷启动 + Abyss 爬坡管线

本目录保存 RTX 5080 分支的可复现训练课程与驱动脚本，与 `sira_abyss/cfg/` 互补，可在 Windows 原生 CUDA 或 Linux/WSL2 上直接参考复现。

## 核心思路与文件说明

1. **`hybrid_tuned60_curriculum.json` / `run_hybrid_tuned60.py`**
   - **防灾难性遗忘混池**：在 `curriculum_s3` 基础上混入常规 1× 局，同时做 铃兰 (`band_gain`) + 贾维 (`band_bond`) + 复奏 (`band_bonus`) 三策略混训，稳住基础通关底盘（`solo1x_bonus FA=96.9%`）。
2. **`abyss_cur.json` / `run_abyss_ramp.py`**
   - **2p → 3p → 4p Abyss 阶梯爬坡**：从 `bc_ppo40` 出发，先在 2p/3p 终极模拟血池建立生存与高伤输出（产出 `rtx5080_abyss2p3p`），再切入 4p 终极满员血池纯真实速杀（`alpha=0.0`，产出 `rtx5080_abyss4p`，铃兰全开放 4p 最快隐通 20.97s，复奏 4p 隐通 25.8%）。
3. **`run_bc_v2_abyss_pipeline.py`**
   - **高玩老师 v2.1 (`ECON_SIRA_TEACHER`) + 行为克隆 (BC) 冷启动 + 2p/4p 精修**（产出 `rtx5080_v2_s3`）：
     - 启用引擎侧可选开关 `ECON_SIRA_TEACHER=1.0`（默认 `0.0` 关闭，不影响正常训练/评测），引导采集专家轨迹：
       - **投资人 100L 经济发动机**：前期买卖锡人 + 铃兰/铃兰技能 + 可露希尔/塞雷娅，达 100 层质变后立刻停手；
       - **核心成型组合**：金铃兰 + 谢拉格转职忍冬精2 + 叙拉古转职锏精2 + 6 叙拉古隐匿真伤；
       - **质变截断**：投资人 100L / 迅捷 229L / 不屈 205L 达标后停止追加引导，避免过质变收益归零。
     - 先做行为克隆（BC）打破 0% 先验（零样本即打出 6 叙拉古与投资人 100L+），再转 2p 引导 → 4p 衰减引导 → 4p 纯真实奖励精修，将 `solo1x_s3` 拉至历史最高（`FA 80.5% / HCL 50.0%`，贾维单策略 `HCL 62.5%`）。

## 配套引擎与塑形改动

- `engine/src/env.rs`：新增可选的 `ECON_SIRA_TEACHER` 策略老师（默认关闭）。
- `training/econ/full/sira_shaping.py`：在保留 `v0.6/v0.7` 的 `surv_scale` 与 `sira_commit` 基础上，新增投资人 100L / 奇迹 100L / 远见 80L·150L 质变硬截断（不再奖励终盘挂可露希尔/塞雷娅）以及金铃兰 / 谢转忍冬精2 / 叙拉古转锏精2 组合加分。
- `engine/Cargo.toml` & `engine/src/bin/sh_env.rs`：`mimalloc` 限定 `cfg(not(windows))`，保持 Linux/WSL2 `lto = "fat"` + `mimalloc` 不变，同时支持 Windows 原生编译。

> 注意：脚本里的默认路径指向本地 Windows 工作区，迁移到其他机器或 WSL2 时按需修改顶部路径常量即可。
