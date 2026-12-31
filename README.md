# AlphaArk · 叙拉古多乘区极速击杀专项版 (`alpha-ark-siracusa`)

面向《明日方舟》「卫戍协议：盟约」**四人联机终极模拟满员血池（`poolHpN[3]`，32M–56M HP）** 的强化学习专项训练仓库。支持 **铃兰 (`band_gain`) + 贾维 (`band_bond`)** 混训、自适应 Ban 位（禁莱塔尼亚 / 精准 / 奥术，还原实机跨 Ban 强开规则），并在 **RTX 5070 / RTX 5080** 双机协同下持续迭代分版本权重与统一评测基线。

> [!IMPORTANT]
> - 本项目基于开源项目 [Archettto/alpha-ark](https://github.com/Archettto/alpha-ark)（GPL-3.0-or-later）与 [sganggs/Stronghold-Protocol](https://github.com/sganggs/Stronghold-Protocol) 二次开发，属**非官方同人作品**，与上海鹰角网络科技有限公司（Hypergryph）、Yostar 及其关联方无任何关系，仅供个人学习与非商业研究使用。完整声明见 [NOTICE.md](NOTICE.md)。

---

## 核心特性与专项改动

1. **自定义干员技能移植（Rust 引擎实装）**
   - 移植并接入：**贝洛内 S1**「家主的余裕」（`skchr_demetr_1`）、**斥罪 S1**「一锤定音」（`skchr_judge_1`）、**锏 S1**「纯粹的武力」（`skchr_blkkgt_1`）
   - 专项配装表：[loadout_sira_v3_1_1.json](sira_abyss/cfg/loadout_sira_v3_1_1.json)（空弦 1 / 贝洛内 1 / 锏 1 / 斥罪 1 / 荒芜拉普兰德 2 / 魔王 2）
2. **还原实机 Ban 位与高玩自动对位**
   - **`SH_STRICT_BANS=0`**（`engine/src/curriculum.rs`）：还原实机规则，被 Ban 核心盟约仍可通过 **魔王（调和）+ 锏 / 变形同构体 + 不融冰 / 维式重锤** 强行点亮并叠层。
   - **`ECON_AUTO_FACE=1`**（`engine/src/prepsim.rs` & `engine/src/env.rs`）：轻量化后置站位对齐，常规回合（R1–R13）自动把 **铃兰 / 金铃兰 / 塞雷娅** 面向场上高价值叠层目标（忍冬 / 锏 / 锡人 / 可露希尔 / 魔王 / 耶拉等），遵循质变截断并保护原攻击朝向与 Boss 站位。
3. **高玩策略老师冷启动 + 可衰减涌现引导**
   - **`ECON_SIRA_TEACHER`**（`engine/src/env.rs`）：可选高玩策略老师（v2.1），用于采集投资人 100L / 金铃兰 / 谢转忍冬精2 / 叙转锏精2 / 6 叙拉古专家轨迹做 BC 冷启动破除 0% 先验。
   - **`sira_shaping.py` & `ECON_SIRA_GATE`**：覆盖 3/6 叙拉古、谢拉格/维多利亚多乘区自适应、迅捷 229L / 不屈 205L 100% 质变、场下三件套（投资人 100L / 奇迹 100L / 远见 80L·150L 严格截断）、不点亮叠层与转职大 C；支持乘性 Boss 门控与阶段衰减至 `0.0` 纯极速击杀 RL（倒数击杀时间奖励 `ECON_REAL_TB_MODE=inverse`）。
4. **双机协同 + 自动评测归档**
   - 统一标准评测脚本：[bench_sira.py](sira_abyss/cfg/bench_sira.py)（固定 `curriculum_s3.json` 自适应 Ban 位 + 铃兰/贾维 50/50 + `SH_STRICT_BANS=0`，同时测 **4p Abyss 60 局 + 1x Solo 40 局** 并导出 Top-3 最高输出阵容）。
   - 自动发布脚本：[upload_run.ps1](sira_abyss/scripts/upload_run.ps1) 自动导出 `.pt` + Rust 权重、生成评测报告、更新总表并打版本 Tag 推送。

---

## 最新权重版本与实测效果摘要

> 完整 13+ 版本明细、各版本 Top-3 阵容与原始日志见：**[sira_abyss/MILESTONES.md](sira_abyss/MILESTONES.md)**

| 推荐版本 Tag | 训练机器 / 路线 | 4p Abyss 满员血池 (32M–56M) | 1x Solo 基准 | 体系亮点 | 权重目录 |
|---|---|---|---|---|---|
| **`v0.85-rtx5080-sira-s3`** *(当前综合最强)* | RTX 5080 · 高玩老师 v2.1 BC + PPO | `dead 25.0%` · **`FA 1.7%` (均伤 `31.9%`, max `100%`)** · **`HC 1.7%` (`114.1s` 单人隐通!)** *(全开放铃兰 `14.1%/3.1%`, 复奏 `37.5%/18.8%`)* | **`FA 80.5–82.5%` / `HC 37.5–50.0%`** *(贾维 HCL `62.5%`；开 `AUTO_FACE=1` 零阵亡、`HC 40.0%`)* | 3叙 `15–19.5%` · 金铃兰 · 投资人激活 · 魔王 `6.7%` | [`rtx5080_v2_s3`](sira_abyss/checkpoints/rtx5080_v2_s3/) |
| **`v0.82-rtx5080-abyss4p`** | RTX 5080 · 4p Abyss 纯速杀 (`alpha=0`) | 铃兰全开放 **`FA 18.0% / HC 6.2%` (最快 `20.97s`)** · 复奏 **`47.7% / 25.8%` (最快 `33.87s`)** | **`FA 75.8% / HC 47.7%`** (`85.6s`) | 极速击杀标杆、低阵亡 (`27.3%`) | [`rtx5080_abyss4p`](sira_abyss/checkpoints/rtx5080_abyss4p/) |
| **`v0.6-sira-master`** | RTX 5070 · 乘性 Boss 门控 (`gate=0.85`) | `dead 46.7%` · `FA均伤 8.0%` (最高 **`55.9%`**) | `FA 22.5%` | **高浓度叙拉古**：3叙 **`30.0%`** · 6叙 **`1.7%`** · 贝洛内 `17.5%` · 忍冬 `35.0%` | [`sira_master`](sira_abyss/checkpoints/sira_master/) |
| **`v0.7-abyss2p-sira`** | RTX 5070 · 2p Abyss 衰减门控桥接 | `dead 48.3%` · `FA均伤 6.1%` (max `30.2%`) | `FA 17.5%` | **高浓度转职大 C**：3叙 **`31.7%`** · 转职 C **`33.3%`** · 斥罪 `21.7%` · 忍冬 `31.7%` | [`abyss2p_sira`](sira_abyss/checkpoints/abyss2p_sira/) |
| `econ-v0.3.2` *(上游对照)* | 原仓库官方基线 | `dead 50.0%` · `FA 0.0%` · `HC 0.0%` | `FA 57.5% / HC 30.0%` (`81.8s`) | 3叙 `0.0%` · 谢拉格 `1L` · 迅捷 `8L` | `models/econ-v0.3.2` |

---

## 目录结构

| 目录 / 文件 | 说明 |
|---|---|
| [`sira_abyss/MILESTONES.md`](sira_abyss/MILESTONES.md) | 全版本统一标准评测总表（4p Abyss + 1x Solo + 涌现率） |
| [`sira_abyss/README.md`](sira_abyss/README.md) | 专项改动细节与开发日志 |
| [`sira_abyss/checkpoints/`](sira_abyss/checkpoints/) | 各里程碑归档权重（`net_latest.pt`、Rust 导出权重 `net_latest` + `.json`、`bench.md`、`log.txt`） |
| [`sira_abyss/cfg/`](sira_abyss/cfg/) | 专属配装表、`simdata`、分阶段血池规则（1x/1p/2p/3p/4p）、自适应课程、训练与评测脚本 |
| [`sira_abyss/rtx5080_hybrid/`](sira_abyss/rtx5080_hybrid/) | RTX 5080 防遗忘混池、高玩老师 v2.1 BC 冷启动与 Abyss 爬坡管线 |
| [`sira_abyss/scripts/`](sira_abyss/scripts/) | Windows PowerShell 一键启动、训练、评测与 GitHub 自动上传脚本 |
| `engine/` | Rust 规则与战斗模拟引擎（含 S1 技能移植、`SH_STRICT_BANS=0`、`ECON_SIRA_TEACHER`、`ECON_AUTO_FACE=1`） |
| `training/` | 注意力经济策略 PPO 训练代码（含 `sira_shaping.py`、WSL2 GPU 推理修复） |

---

## 快速使用（WSL2 / Linux + NVIDIA GPU）

### 1. 编译专项 Rust 引擎
```bash
cd engine
cargo build --release --bin sh_env
cp target/release/sh_env ../runs/sira_abyss_cfg/sh_env_sira
```

### 2. 一键标准评测（含 `ECON_AUTO_FACE=1` 可选开关）
```bash
ECON_AUTO_FACE=1 python sira_abyss/cfg/bench_sira.py \
  sira_abyss/checkpoints/rtx5080_v2_s3/net_latest \
  /tmp/bench_out --label v0.85+AUTO_FACE=1
```

### 3. 启动阶段训练并自动上传 GitHub（Windows PowerShell）
```powershell
powershell -ExecutionPolicy Bypass -File sira_abyss\scripts\train-siracusa.ps1 -Stage autoface_v091 -Iters 65 -Games 400 -Jobs 12
```

---

## 许可证与致谢

- **代码**：GPL-3.0-or-later（见 [LICENSE](LICENSE)）。
- **模型权重与评测报告**：CC BY-NC 4.0。
- **游戏数据**（`data/`、`engine/*.json`、`sira_abyss/cfg/*.json` 等官方数值衍生表）：版权归原权利人所有，详见 [NOTICE.md](NOTICE.md)。
- **致谢**：
  - [Archettto/alpha-ark](https://github.com/Archettto/alpha-ark)：上游注意力策略网络、Rust 模拟引擎与训练框架。
  - [Stronghold-Protocol](https://github.com/sganggs/Stronghold-Protocol)：同人复刻版规则、数据格式与战斗逻辑参考。
  - [GarrisonFarm](https://github.com/UnknownGlyph/GarrisonFarm)：早期经济环境与观测编码。
