# G2 / Linker O6 扣式电池装配

这是一个离线回合入口，用同一组实机参考场景资产和保存的机器人控制复现完整装配。任务名为 `g2_o6_cell_cycle`，与原有的真空工具 `assemble_crimp_cell` 分开。入口不调用 Qwen，不注册新的在线机器人能力。当前只支持清单锁定的一个 152.704 秒回合。见[复跑、分段判定和官方读回摘要](../examples/cell-cycle-audit.json)。新采集需要重新核对模型、分段和验收依据。

| 阶段 | 动作 |
| --- | --- |
| 1–3 | 右手取镊、旋腕对槽、底壳落座，左手初始持枪 |
| 4–6 | 隔膜入壳、镊尖微调、叠金属垫片 |
| 7–8 | 双手吸液、移液滴加，模拟计量 100 µL |
| 9–10 | 取盖合壳、轻压调平 |
| 11–12 | 整件入模、镊子归盒 |
| 13–15 | 手动压封、转阀卸压、取件落桌 |

## 环境和输入

使用 Python 3.11 独立环境，避免加载主线 `python-deps/` 中的 MuJoCo 3.3.7。官方读回仍按[主仓库安装说明](../README.md#安装)准备 `reader-env`。Linux 离屏渲染需要 EGL。

```bash
python3.11 -m venv cell-env
cell-env/bin/python -m pip install -r requirements-cell-cycle.txt
bash run.sh cell-cycle --help
```

从团队授权渠道取得 G2/O6 实验室版输入，把 [source.sha256](../cell_cycle/source.sha256) 中的 167 个文件放进 `assets/cell-cycle/`。也可用 `--source` 指向已解压、包含 `scene.xml` 的目录。只读取场景、纹理、网格、数值轨迹和测量记录，不需要演示视频、外部 Python 脚本或密钥。

- `assets/`、`scene.xml`、`foam.png` 包含原 G2 双臂、双 O6、MSK-110、R3、吸头、镊子、电池材料、四槽夹盒、装配台和支架。153 项场景文件逐项校验。
- `timeline.json`、`timeline.npz` 提供初态、控制、阶段边界和对照状态。`meter.npz`、`measurements.json` 和 `records/` 提供原始采样和验收依据。原始文件不入库。
- 若已有授权的上游模板和相邻模型，可单独重建工位。以下命令会新建目录并核对场景哈希。另需上述记录才能复跑。

```bash
cell-env/bin/python -m cell_cycle.station /path/to/scene_coin_cell_clear_wet_grasp_fork.xml assets/rebuilt-cell
```

## 运行

每次指定新输出目录。读回环境不在默认位置时传 `--reader /path/to/reader-env/bin/python`。可用 `CELL_CYCLE_PYTHON` 指定仿真解释器。

```bash
# 核对文件、分段和实测载荷。退出码 0 表示输入完整且动作完成，严格判定看 passed。
bash run.sh cell-cycle check

# 从记录导入，只生成供复核的 validation 分区，可在不同求解器平台使用。
bash run.sh cell-cycle import-recording --output artifacts/cell-import

# 本机精确积分并核对所有状态。物理验收未过时允许保留复核样本。
bash run.sh cell-cycle run --review --output artifacts/cell-replay

# 严格模式。当前参考回合预期被判退，退出码为 1，留下 raw 和判退依据。
bash run.sh cell-cycle run --output artifacts/cell-strict

# 另行生成实机同侧、全景和随阶段切换的特写，2560×1440，50 fps。
bash run.sh cell-cycle showcase --output artifacts/cell-showcase
```

Windows 可在仓库根目录直接运行 `python -m cell_cycle` 并传入相同参数。精确复跑使用 Windows、MuJoCo 3.12.0 和 NumPy 2.4.6 验证。WSL Ubuntu 22.04 同版本实测在首个 4 ms 窗口出现约 6.39 × 10⁻⁶ 的最大 qpos 分量差。遇到任何差异，`run` 和 `run --review` 都停止并保留首个差异，绝不回填状态。`import-recording` 只用经校验的记录，`replay_matches` 为 null，不能进入训练集。

## 物理复跑和判定

仅在启动时载入一次完整积分状态。后续按控制序列推进 610,816 个 0.25 ms 物理步，比较 38,177 组 qpos、五处完整积分状态、压机响应和压封铰链。13.3 秒开始按原记录改变镊尖接触参数，71.2 秒合壳后启用 32 面内唇接触，102.8 秒起由手柄和阀门运动驱动简化液压回路。吸排液采用活塞行程计量，封口弯折和液压均为仿真近似。

`raw/independent-acceptance.json` 分别记录动作完成、严格物理验收和复跑一致性。逐阶段核对原生载荷、叠片、移液、压封与成品承托，保留原三组前段验收的否决结果。参考回合 15 个动作均完成，第 3–12、15 步有严格失败项，包括短时失载、镊片限位、隔膜高度变化约 0.0167 mm（阈值 0.01 mm）和盖壳倾角约 2.106°（阈值 0.5°）。压杆处软接触嵌入峰值约 4.158 mm，报告单列此值。

## 数据契约

| 文件或字段 | 含义 |
| --- | --- |
| `raw/timeline.npz` | 原生 250 Hz、38,176 条 34 维指令，保留最后 4 ms 和 152.704 秒终态 |
| `raw/trajectory.npz`、`raw/physics.jsonl` | 50 Hz 的 7,636 个边界，含 152.700 秒处的末观测。第 i+1 行 applied_ctrl 是第 i 段首条控制 |
| `observation.state` | 39 维，底盘 3、双臂 14、两只手各 6 个主动和 5 个从动关节 |
| `action`、`action_chunk` | 29 维首条指令和按时间展平的完整 5 × 29 维原始目标。底盘 x、y 用米，其余用弧度，排除枪和压机的五个通道 |
| `stage_chunk` | 每段五个控制对应的阶段编号，跨阶段窗口保留真实切换点 |
| `workcell`、`left_wrist`、`right_wrist` | 头部和双腕固定安装，640×480，H.264，50 fps。第 i 帧来自第 5i 个控制前的观测。外参和视场见 cameras.json |

数据相机和展示视角均用 MuJoCo 原生渲染，独立显示模型配置实验室材质、压机纹理、投影与反光。相机位姿和光照按场景估计。相机帧来自记录姿态，物理复跑另外执行。

平台的 `V3Shards` 写入 7,635 行，逐帧检查视频时间戳和编码内容，再用独立的 `verify_lerobot_reader.py` 比对全部数值并抽查图像。校验失败的临时文件留在 `.pending/`。复核结果放在 `review/cell-cycle-v3-0/`，`job.json` 的 `episodes` 为空。只有通过严格验收、精确复跑和官方读回的正式任务才写入 `dataset-v3-0/`。

## 测试

```bash
cell-env/bin/python -m unittest discover -s tests -p 'test_cell_*.py'
CELL_CYCLE_SOURCE="$PWD/assets/cell-cycle" cell-env/bin/python -m unittest discover -s tests -p 'test_cell_*.py'
```
