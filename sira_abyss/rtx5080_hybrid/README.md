# RTX 5080 混池防遗忘 + 高玩老师 BC 冷启动 + Abyss 爬坡管线

本目录保存 RTX 5080 分支的可复现训练课程与驱动脚本，与 `sira_abyss/cfg/` 互补，可在 Windows 原生 CUDA 或 Linux/WSL2 上直接参考复现。

## 核心思路与文件说明

1. **`hybrid_tuned60_curriculum.json` / `run_hybrid_tuned60.py`**
   - **防灾难性遗忘混池**：在 `curriculum_s3` 基础上混入常规 1× 局，同时做 铃兰 (`band_gain`) + 贾维 (`band_bond`) + 复奏 (`band_bonus`) 三策略混训，稳住基础通关底盘（`solo1x_bonus FA=96.9%`）。
2. **`abyss_cur.json` / `run_abyss_ramp.py`**
   - **2p → 3p → 4p Abyss 阶梯爬坡**：从 `bc_ppo40` 出发，先在 2p/3p 终极模拟血池建立生存与高伤输出（产出 `rtx5080_abyss2p3p`），再切入 4p 终极满员血池纯真实速杀（`alpha=0.0`，产出 `rtx5080_abyss4p`，铃兰全开放 4p 最快隐通 20.97s，复奏 4p 隐通 25.8%）。
3. **`run_bc_v2_abyss_pipeline.py`**
   - **高玩老师 v2.1 (`ECON_SIRA_TEACHER`) + 行为克隆 (BC) 冷启动 + 2p/4p 精修**（产出 `rtx5080_v2_s3`）：将 `solo1x_s3` 拉至历史最高（`FA 80.5% / HCL 50.0%`，贾维单策略 `HCL 62.5%`）。
4. **`run_bc_v3_abyss_pipeline.py`**
   - **高玩老师 v2.2 + `ECON_AUTO_FACE=1` 全程对齐 + BC v3 + 3 阶段 Abyss 150 轮**（产出 `rtx5080_v3_2p_sira` 与 `rtx5080_v3_4p_autof`）：
     - 在老师 v2.1 基础上补齐 **缪尔赛思**（变形同构体批发机）、**奥斯塔**（免费刷新电表倒转）、**耶拉**（不融冰批发机）、**精打细算玩偶 / 复奏 / 安洁莉娜 / 金异拉** 以及 **「二本叙」卡 2 本稳血发育节奏**（示范池叙拉古最高 **442 层**、BC v3 零样本首次在模型侧打出 **301 层叙拉古** 与 **投资人 119 层**）；
     - Stage A (`rtx5080_v3_2p_sira`) 保留最高 **269 层叙拉古 / 29.7% 3叙 / 2p HCL 3.1%**；Stage C (`rtx5080_v3_4p_autof`) 攻破 `abyss4p_s3 FA 1.6%`、`abyss2p_s3 FA 23.4%`，`变形同构体` 携带率跃升至 20–70 局。

## 配套引擎与塑形改动

- `engine/src/env.rs`：新增可选的 `ECON_SIRA_TEACHER` 策略老师（默认关闭）。
- `training/econ/full/sira_shaping.py`：在保留 `v0.6/v0.7` 的 `surv_scale` 与 `sira_commit` 基础上，新增投资人 100L / 奇迹 100L / 远见 80L·150L 质变硬截断（不再奖励终盘挂可露希尔/塞雷娅）以及金铃兰 / 谢转忍冬精2 / 叙拉古转锏精2 组合加分。
- `engine/Cargo.toml` & `engine/src/bin/sh_env.rs`：`mimalloc` 限定 `cfg(not(windows))`，保持 Linux/WSL2 `lto = "fat"` + `mimalloc` 不变，同时支持 Windows 原生编译。

> 注意：脚本里的默认路径指向本地 Windows 工作区，迁移到其他机器或 WSL2 时按需修改顶部路径常量即可。
