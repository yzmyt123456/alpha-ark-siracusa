# RTX 5080 标准化多套件评估报告 v0.85-rtx5080-sira-s3
- 阶段说明：RTX 5080 高玩老师 v2.1 (投资人/金铃兰/谢转忍冬/叙转锏/6叙) + BC v2 → 2p/4p 精修 (`v2_stageC_4p_pure`)
- 训练轮数：`40` iters | `alpha=0.00`
- 评测口径：每套件 128 局贪心（`SH_STRICT_BANS=0`）

| 评测套件 | N | 阵亡率 | FA 胜率 | HC 通关 | HC 均伤 (最大) | HC 均时 (最快) | 3叙拉古 | 6叙拉古 | 转职C | 不点亮叠层 | 迅捷229 | 投资人 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `abyss4p_s3` | 128 | 25.8% | **0.0%** | **0.0%** | 0.0% (0.0%) | - | 7.8% | 0.0% | 14.8% | 3.9% | 0.0% | 0.8% |
| `abyss4p_gain` | 128 | 29.7% | **14.1%** | **3.1%** | 7.7% (100.0%) | 108.8s (77.87s) | 5.5% | 0.0% | 17.2% | 3.9% | 0.0% | 0.0% |
| `abyss4p_bonus` | 64 | 12.5% | **37.5%** | **18.8%** | 33.5% (100.0%) | 96.7s (69.70s) | 6.2% | 0.0% | 32.8% | 6.2% | 0.0% | 0.0% |
| `abyss2p_s3` | 64 | 26.6% | **18.8%** | **1.6%** | 9.1% (100.0%) | 102.0s (102.00s) | 10.9% | 0.0% | 15.6% | 7.8% | 0.0% | 0.0% |
| `solo1x_s3` | 128 | 7.8% | **80.5%** | **50.0%** | 66.2% (100.0%) | 90.7s (24.60s) | 19.5% | 0.0% | 22.7% | 10.9% | 0.0% | 1.6% |
| `solo1x_bonus` | 128 | 1.6% | **96.9%** | **84.4%** | 91.1% (100.0%) | 49.6s (9.93s) | 8.6% | 0.0% | 35.2% | 10.2% | 0.0% | 0.8% |

## 分策略明细与高玩指标
- **`abyss4p_s3`**: band_bond(n=64): FA=0.0% / HCL=0.0% ; band_gain(n=64): FA=0.0% / HCL=0.0% | pro: inv_act_pct=0.8, inv_max=12, gold_suzuran_n=4, closure_n=10, tin_n=1
- **`abyss4p_gain`**: band_gain(n=128): FA=14.1% / HCL=3.1%, kill=108.8s | pro: inv_max=24, gold_suzuran_n=5, closure_n=6
- **`abyss4p_bonus`**: band_bonus(n=64): FA=37.5% / HCL=18.8%, kill=96.7s | pro: inv_max=8, gold_suzuran_n=4, closure_n=3
- **`abyss2p_s3`**: band_bond(n=32): FA=15.6% / HCL=3.1%, kill=102.0s ; band_gain(n=32): FA=21.9% / HCL=0.0% | pro: inv_max=4, gold_suzuran_n=5, closure_n=3
- **`solo1x_s3`**: band_bond(n=64): FA=82.8% / HCL=62.5%, kill=95.6s ; band_gain(n=64): FA=78.1% / HCL=37.5%, kill=82.5s | pro: inv_act_pct=1.6, inv_max=24, gold_suzuran_n=12, closure_n=10
- **`solo1x_bonus`**: band_bonus(n=128): FA=96.9% / HCL=84.4%, kill=49.6s | pro: inv_act_pct=0.8, inv_max=20, gold_suzuran_n=13, closure_n=5
