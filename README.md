# Nexus MuJoCo Pipeline

**用一句话或一个 YAML 描述机器人任务，在 MuJoCo 里真实物理仿真出轨迹，只把通过物理验收的回合导出成 LeRobot v3 训练数据。**

- 物体只靠接触力和摩擦被搬动：不用焊接约束，不直接改写物体位姿。
- 每个回合都要通过验收（双侧夹持受力、抬升、放置、松手、末段稳定等）才会写入数据集。
- 资产、场景、任务三者分开管理，新增物体或任务一般只需写 YAML，不改 Python。

## 1. 它能做什么

```mermaid
flowchart LR
    subgraph A["路线 A：从零生成"]
        A1["自然语言指令<br/>或 task.yaml"] --> A2["匹配资产<br/>选择/组合场景"] --> A3["规划技能序列"] --> A4["MuJoCo 物理仿真"] --> A5["物理验收"]
    end
    subgraph B["路线 B：已有数据扩增"]
        B1["用户 LeRobot v3 数据"] --> B2["仿真回放验收"] --> B3["换物体位姿<br/>重新生成轨迹"]
    end
    A5 -->|通过| D["LeRobot v3 数据集<br/>RGB / 深度 / 分割 / 血缘记录"]
    B3 -->|通过验收| D
```

| 路线 | 输入 | 输出 | 命令 |
| --- | --- | --- | --- |
| A：生成 | 一句指令，或 `library/tasks/` 里的任务 | 单条或批量回合 | `nexus run`、`nexus batch` |
| B：扩增 | 一份 LeRobot v3 数据集 | 回放报告 + 扩增后的数据集 | `nexus ingest`、`nexus augment` |

## 2. 安装

需要 Python 3.12 和 Git LFS（机器人网格、预览图用 LFS 存储）。

```bash
git clone https://github.com/biyangwang856-cmyk/nexus_mujoco_pipeline.git
cd nexus_mujoco_pipeline
git lfs install --local && git lfs pull
python3.12 -m venv .venv && source .venv/bin/activate
pip install -e . pytest
```

**跑通第一个任务**（不需要任何外部资产，约 1 分钟）：

```bash
nexus run --task stack_red_on_blue --width 160 --height 120 --output results/first
```

终端最后输出 `"accepted": true` 即成功，打开 `results/first/render/workcell.mp4` 可看到 Panda 把红块叠到蓝块上。

> 没有显示器或 GPU 的服务器上，先 `export MUJOCO_GL=disable`，渲染会改用 CPU 光线求交，较慢但结果一致。

## 3. 准备外部资产包

`assets/` 目录不进 Git。除了 Franka 叠方块，其余任务都要先把对应资产包放到 `assets/` 下。

| 目录 | 内容 | 获取方式 |
| --- | --- | --- |
| `assets/battery-lab/` | 超声清洗仪、电池零件、压封机等仪器模型 | 团队内部资产包，向维护者索取后解压到此 |
| `assets/battery-lab-full/` | 镊子等实验室扩展仪器 | 公开仓库，见下方命令 |
| `assets/linkerhand_o6/` | 灵心巧手 O6 官方左右手模型 | 公开仓库，见下方命令 |
| `assets/chemlab/` | [MBZUAI/ChemLab-Assets](https://huggingface.co/datasets/MBZUAI/ChemLab-Assets) 203 种化学实验仪器（URDF + OBJ + Contract，CC BY-NC 4.0） | Hugging Face 公开数据集，用 `nexus asset import-chemlab` 按需拉取并注册 |
| `assets/cell-cycle/` | G2+O6 扣式电池 15 阶段真机采集（167 个文件） | 团队内部资产包，仅路线 B 示例需要 |
| `assets/scene-v2/` | G2 CRS-B 90D 机器人模型 | 团队内部资产包，目前缺失（见文末待办） |

两个公开资产包按固定版本拉取：

```bash
tmp=$(mktemp -d) && mkdir -p assets
git clone -q https://github.com/SeolforFiver/battery-lab-mujoco.git "$tmp/blab"
git -C "$tmp/blab" checkout -q 5e78313990d96a51dfb51b79bd70224e90088526
cp -R "$tmp/blab/src/battery_lab/assets" assets/battery-lab-full
git clone -q https://github.com/linker-bot/linker-sim-assets.git "$tmp/linker"
git -C "$tmp/linker" checkout -q d0224b8da58802fe7cb2e35dcc9771693c4543b6
cp -R "$tmp/linker/src/linker_robot_assets/assets/components/hands/linkerhand_o6" assets/linkerhand_o6
```

从 Hugging Face 按需拉取并注册 MBZUAI/ChemLab-Assets 仪器（支持任意 203 种仪器的 slug 或 CHEM ID；仓库 `library/assets/instruments/chemlab/` 已预置全部 203 种资产清单）：

```bash
nexus asset import-chemlab --fetch --ids mt_xpr204e ika_plate_rctdigital elma_elmasonics60h metrohm_914 mt_mp70 ohaus_px224e --overwrite
```

缺少资产时命令会直接报错并指出缺的文件路径，不会静默跳过。

## 4. 内置内容一览

### 可直接运行的任务

| 任务 ID | 机器人 | 做什么 | 需要的资产包 |
| --- | --- | --- | --- |
| `stack_red_on_blue` | Franka Panda | 把红块叠到蓝块上 | 无 |
| `stack_blue_on_red` | Franka Panda | 把蓝块叠到红块上（与上一个共用同一场景） | 无 |
| `franka_ultrasonic_clean` | Franka Panda | 把练习件放进清洗仪网篮，按下一分钟定时 | `battery-lab` |
| `o6_ultrasonic_clean` | O6 灵巧手 | 徒手捏取练习件放入网篮，再拧动定时旋钮 | `battery-lab`、`linkerhand_o6` |
| `o6_coin_cell_separator` | O6 灵巧手 | 拿镊子夹起隔膜放进电池壳，再把镊子放回支架 | `battery-lab`、`battery-lab-full`、`linkerhand_o6` |

用 `nexus task show <任务ID>` 查看任务的目标和技能步骤。

### 机器人与技能

| 机器人 | 说明 |
| --- | --- |
| `franka_panda` | 官方 MuJoCo Menagerie 7 自由度机械臂 + 平行夹爪 |
| `linkerhand_o6_arm` | 六轴腕部载台 + 官方 O6 右手（6 个主动关节） |
| `g2_o6`、`g2crsb90d`、`g2crsb_o6_v2` | G2 双臂系列，依赖团队内部资产包 |

| 技能类别 | 技能 |
| --- | --- |
| 夹爪通用 | `pick`、`grasp`、`lift`、`move_held`、`place_on`、`place_in`、`release`、`retreat` |
| O6 灵巧手 | `o6_precision_pinch_place`、`o6_finger_twist_and_press`、`o6_tweezer_grasp_park`、`o6_tweezer_micro_manipulate`、`o6_power_grasp_lever`、`o6_bimanual_pipette_dose` |
| 仪器操作 | `press_cleaner_start`、`wait_cleaner_cycle` |

全部场景及其全景图见 [场景目录](docs/SCENE_CATALOG.md)。

## 5. 常用命令

| 想做的事 | 命令 |
| --- | --- |
| 查看资产 / 场景 / 任务 / 技能 | `nexus asset list`、`nexus scene list`、`nexus task list`、`nexus skill list --robot franka_panda` |
| 离线跑一个已有任务 | `nexus run --task stack_red_on_blue --output results/run1` |
| 用一句话生成任务（需联网） | `nexus run --instruction "用 Franka 把蓝色方块放在红色方块上" --output results/nl1` |
| 只看规划出的技能步骤，不仿真 | 在 `run` 后加 `--plan-only` |
| 批量生成 50 条 | `nexus batch --task stack_red_on_blue --episodes 50 --workers 4 --output results/batch` |
| 导入并回放一份 LeRobot v3 数据 | `nexus ingest <数据集目录> --robot franka_panda --scene franka_tabletop_cubes --task stack_red_on_blue --output results/replay` |
| 从回放结果扩增 50 条 | `nexus augment results/replay --samples 50 --workers 4 --output results/aug` |
| 注册新资产 / 保存新场景 | `nexus asset register <目录>`、`nexus scene save <scene.yaml>` |

几点说明：

- `run` 和 `batch` 默认渲染 640×480，可用 `--width`、`--height` 调小以加快速度。
- 每次运行请换一个新的 `--output` 目录，已有数据集不会被覆盖。
- `--instruction` 调用阿里云 DashScope（默认 `qwen-plus`），需先 `export DASHSCOPE_API_KEY=...`。没有 Key 时直接报错，不会退回到别的规划方式。
- 指令里提到资产库没有的物体时，会列出缺失资产并以退出码 2 结束。
- 物理验收没通过时，`--retries N` 会换随机种子再试最多 N 次，不改技能计划。
- 任务 YAML 里的 `randomization` 段可开启光照、颜色、相机、摩擦与质量随机化，默认全部关闭。

## 6. 核心概念

整个仓库只围绕四样东西：

| 概念 | 存放位置 | 回答的问题 | 举例 |
| --- | --- | --- | --- |
| 资产 Asset | `library/assets/**/asset.yaml` | 这个东西长什么样、多重、能从哪里抓？ | 红色方块、超声清洗仪、Panda |
| 场景 Scene | `library/scenes/<id>/scene.yaml` | 桌上有什么、怎么摆？ | Panda + 红块 + 蓝块，随机摆在某区域 |
| 任务 Task | `library/tasks/<id>/task.yaml` | 要达成什么目标、按什么步骤？ | 目标 `on:red_cube:blue_cube` |
| 技能 Skill | `nexus/skills/*.py` | 一个动作怎么执行、怎么判断成功？ | `pick`：夹起物体并验证双侧受力 |

场景只描述环境，不包含目标和步骤，所以同一个场景可以被多个任务复用。一个最小的任务文件：

```yaml
id: stack_red_on_blue
instruction: Stack the red cube on the blue cube.
robot: franka_panda
scene: franka_tabletop_cubes
objects: [red_cube, blue_cube]
goal: ['on:red_cube:blue_cube']
steps:
  - {skill: pick, object: red_cube}
  - {skill: place_on, object: red_cube, target: blue_cube}
  - {skill: retreat}
```

**扩展新能力**（需要写 Python 时）：在对应目录下新建模块并用装饰器注册，启动时会自动发现，不用改规划器或运行器。

| 想扩展 | 放在 | 装饰器 |
| --- | --- | --- |
| 新机器人 | `nexus/robots/` | `@register_robot("id")` |
| 新技能 | `nexus/skills/` | `@register_skill` |
| 新的任务级验收 | `nexus/checks/` | `@register_check("name")` |
| 仪器设备逻辑（计时、读数等） | `nexus/devices/` | `@register_device("name")` |

也可以把扩展放在仓库外，用 `nexus --extensions <目录> ...` 加载。具体写法见 [使用指南](docs/USER_GUIDE.md) 第 2、3、6 节。

## 7. 输出目录说明

一次 `nexus run` 的输出：

| 文件 | 内容 |
| --- | --- |
| `acceptance.json` | 每项验收的结果，`accepted` 为总结论 |
| `plan.json` | 实际执行的技能步骤 |
| `scene.xml`、`scene_meta.json` | 编译后的 MuJoCo 场景、物体初始位姿和门禁检查结果 |
| `physics.jsonl`、`controls.npy` | 50 Hz 逐帧测量（位姿、接触力）和每个物理步的控制指令，可独立复现轨迹 |
| `render/*.mp4` | 各相机 RGB 视频 |
| `render/*.depth.npy`、`render/*.segmentation.npy`、`render/semantics.json` | 深度（米）、分割（MuJoCo geom ID）和 ID 到资产的对照表 |
| `dataset/` | LeRobot v3.0 数据集，`meta/nexus_lineage.jsonl` 记录种子、指令、资产哈希、代码版本 |

`nexus batch` 和 `nexus augment` 只保留 RGB 和数值数据，另外输出 `batch_report.json` / `augment_report.json`，列出每个回合的状态和失败原因。

## 8. 动手：不写代码，新增一个物体并批量生成

下面在一份临时库副本里新增黄色方块，生成 2 条“黄块叠蓝块”的数据。全程只写 YAML。

**① 注册物体**（单位：米、千克；`size` 填半边长）

```bash
work=$(mktemp -d); lib="$work/library"; cp -R library "$lib"
mkdir "$work/yellow_cube"
cat > "$work/yellow_cube/asset.yaml" <<'YAML'
id: yellow_cube
kind: object
description: 黄色方块，边长 4 厘米
geometry:
  type: primitive
  shape: box
  size: [0.02, 0.02, 0.02]
  mass: 0.045
  rgba: [1, 0.85, 0.05, 1]
  friction: [1.5, 0.005, 0.0001]
tags: [cube, graspable, stackable, yellow]
attributes: {color: yellow, shape: cube, mass_kg: 0.045}
footprint: {half_size: [0.02, 0.02]}
placement: {support: table}
sites:
  grip_point: {offset: [0, 0, 0]}
YAML
nexus --library "$lib" asset register "$work/yellow_cube"
```

注册时会编译模型，并检查它能自由下落并稳定停在桌面上。

**② 保存场景**（两块随机摆放，间距至少 8 cm）

```bash
cat > "$work/scene.yaml" <<'YAML'
id: yellow_blue_table
robot: franka_panda
objects: [yellow_cube, blue_cube]
layout:
  mode: random_region
  region_xy: [[0.38, 0.54], [-0.17, 0.17]]
  min_clearance_m: 0.08
YAML
nexus --library "$lib" scene save "$work/scene.yaml"
```

**③ 新建任务并批量生成**

```bash
mkdir "$lib/tasks/stack_yellow_on_blue"
cat > "$lib/tasks/stack_yellow_on_blue/task.yaml" <<'YAML'
id: stack_yellow_on_blue
instruction: 把黄色方块叠在蓝色方块上。
robot: franka_panda
scene: yellow_blue_table
objects: [yellow_cube, blue_cube]
goal: ['on:yellow_cube:blue_cube']
steps:
  - {skill: pick, object: yellow_cube}
  - {skill: place_on, object: yellow_cube, target: blue_cube}
  - {skill: retreat}
YAML
nexus --library "$lib" batch --task stack_yellow_on_blue --episodes 2 \
  --width 160 --height 120 --output "$work/batch"
```

**④ 检查结果**

```bash
cat "$work/batch/batch_report.json"   # accepted 应为 2
python -c "from nexus.data.reader import verify_dataset; print(verify_dataset('$work/batch/dataset')['total_episodes'])"
```

想把新物体、场景、任务留在正式库里，去掉 `--library "$lib"` 重新执行 ①②③ 即可。

## 9. 目录结构

```text
nexus_mujoco_pipeline/
├── library/          # 纯数据：assets/ scenes/ tasks/，新增内容基本都在这里
├── nexus/
│   ├── core/         # 数据契约、注册表、异常
│   ├── assets/       # 资产注册、资产匹配
│   ├── scenes/       # 场景注册、自动组合、编译成 MJCF、物理门禁
│   ├── tasks/        # 任务注册
│   ├── planning/     # 指令解析、LLM 规划与校验
│   ├── robots/       # 机器人适配器（自动注册）
│   ├── skills/       # 技能（自动注册）
│   ├── checks/       # 任务级验收（自动注册）
│   ├── devices/      # 仪器设备模型（自动注册）
│   ├── runtime/      # 执行与验收
│   ├── batch/        # 批量生成、域随机化
│   ├── data/         # LeRobot v3 读写、导入回放、扩增、血缘
│   ├── rendering/    # RGB/深度/分割渲染、语义表、写实渲染接口
│   └── cli.py
├── cell_cycle/       # G2+O6 真机采集转 LeRobot v3 并回放（路线 B 示例）
├── docs/             # 使用指南、场景目录与预览图
├── tests/
└── assets/           # 外部资产包，不进 Git（见第 3 节）
```

## 10. 测试

```bash
pytest -q                                              # 缺少的外部资产包对应测试会自动跳过（实际运行命令仍会报错）
NEXUS_REQUIRE_ASSETS=1 pytest -q                       # 强制要求所有外部资产齐全，缺少即失败
CELL_CYCLE_SOURCE=assets/cell-cycle pytest -q          # 额外启用真机采集回放测试
```

`tests/test_core_has_no_domain_names.py` 会检查核心模块里没有写死任何具体资产、技能或任务名，新增代码请保持这一点。

## 11. 更多文档

- [使用指南](docs/USER_GUIDE.md)：提交 MJCF 资产、注册技能、设备与验收扩展、路线 B 导入细节、写实渲染接口
- [资产目录](docs/ASSET_CATALOG.md)：全部 256 个已注册资产（含 203 种 ChemLab 仪器）的预览图、尺寸与可操作控件，执行 `nexus asset catalog --render` 刷新
- [场景目录](docs/SCENE_CATALOG.md)：每个场景的全景图和包含的资产，执行 `nexus scene catalog` 刷新

## 待办

- [ ] **电池实验室五站迁移**：等 `assets/scene-v2/` 到位后，把 G2 五站（清洗、称量、移液、离心、压封）迁到当前框架。旧实现已从 `main` 删除，完整代码保留在标签 `pre-v3`。
- [ ] **更多数据格式导入**：rosbag、HDF5、RLDS、LeRobot v2.x 转 LeRobot v3。
- [ ] **写实渲染后端**：对接视频生成或神经渲染模型，实现 `PhotorealRenderer`，并用分割一致性检查把关。
- [ ] **已下线功能**：旧桌面任务（手机装盒、盖笔帽、称重倒样，缺 `finemanip-*` 资产）和 HTTP 平台服务，后续基于 `nexus batch` 重建。
