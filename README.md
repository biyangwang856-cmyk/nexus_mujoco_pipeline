# Nexus MuJoCo 轨迹生成管线 · V3

用 YAML 组合机器人、物体、仪器和技能，在 MuJoCo 中执行任务。只有通过物理验收的回合才会写入训练数据集。下方实操用仓库自带的 Panda 和蓝色方块，新增一个黄色方块，离线生成并校验 **2 个 LeRobot v3 回合**。全程无需改 Python 源码或申请 API 密钥。

## 1. 安装与测试

在 Git 仓库根目录执行，使用 Python 3.12 和 Bash 或 Zsh。先安装 Git LFS，确保网格和纹理已下载。V3 的依赖由 `pyproject.toml` 声明。

```bash
git lfs install --local
git lfs pull
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e . pytest
nexus task list
pytest -q tests/test_franka_cube_stack.py
```

没有图形上下文时，可在运行前执行 `export MUJOCO_GL=disable`，用 CPU 射线求交渲染。方块实操只依赖仓库内容。完整测试还需要团队授权的本地资产包，解压到根目录的 `assets/` 下，保留原始目录结构和清单。

```bash
ls -d assets/{battery-lab,battery-lab-full,linkerhand_o6,cell-cycle}
CELL_CYCLE_SOURCE=assets/cell-cycle .venv/bin/pytest -q
```

`CELL_CYCLE_SOURCE` 启用真实采集复跑测试。以下命令沿用已激活的环境和同一个终端。每次运行请使用新输出目录，已有数据集不会被覆盖。

## 2. 先分清资产、场景和任务

| 位置 | 声明的内容 |
| --- | --- |
| `library/assets/**/asset.yaml` | 资产 ID、类型、几何或 MJCF、标签和交互点。机器人还声明适配器、能力与控制通道。 |
| `library/scenes/<id>/scene.yaml` | 纯场景，只有机器人、物体、仪器、布局、桌面和相机。同一资产可用 `{asset: blue_cube, name: base}` 指定实例名。 |
| `library/tasks/<id>/task.yaml` | 指令、场景引用、目标、技能步骤、可选验收项和随机化参数。步骤引用场景中的实例名。 |

导入 `nexus` 时自动发现四类实现。通用核心通过注册表和场景元数据工作，核心、规划、运行、批处理、渲染和数据模块不硬编码具体资产、技能或任务名。

| 注册表 | 自动扫描目录 | 注册方式 |
| --- | --- | --- |
| `ROBOTS` | `nexus/robots/` | `@register_robot("my_robot")`，提供机器人适配器 |
| `SKILLS` | `nexus/skills/` | `@register_skill`，声明参数、能力、效果以及执行和验收方法 |
| `CHECKS` | `nexus/checks/` | `@register_check("my_check")`，补充回合验收 |
| `DEVICES` | `nexus/devices/` | `@register_device("my_device")`，更新并观测设备状态 |

需要新行为时，可从 `nexus.core.registry` 导入装饰器，在库外实现。把 `--extensions <dir>` 放在子命令前，可重复指定。目录中的 Python 模块会执行，只加载可信代码。用 `--library <dir>` 切换整套 YAML 库。

```bash
nexus asset list --kind object
nexus scene list
nexus skill list --robot franka_panda
nexus task show stack_red_on_blue
mkdir -p tmp_build/providers
nexus --extensions tmp_build/providers skill list
```

## 3. 零代码实操，生成黄块叠蓝块数据集

### 注册物体

复制一份库到临时目录，方便反复练习。方块边长 4 cm，MuJoCo 的 `box.size` 填半边长，单位为米，质量单位为千克。注册时会编译模型并检查自由落体和落地静置。

```bash
work=$(mktemp -d)
lib="$work/library"
cp -R library "$lib"
echo "$work"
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

成功后，新资产位于 `$lib/assets/objects/yellow_cube/`。重复注册同一 ID 会报错。

### 保存纯场景

场景只规定工作台上有什么、如何摆放。下例在指定的 x、y 范围随机采样，并要求物体间至少留出 8 cm 间隙。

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
nexus --library "$lib" scene validate "$work/scene.yaml"
nexus --library "$lib" scene save "$work/scene.yaml"
```

### 新建任务并采集

任务指定抓取、放置和撤离步骤。`on:yellow_cube:blue_cube` 要求黄块最终稳定地叠在蓝块上。验收会检查技能执行证据，并用回合末尾的 15 帧复验目标。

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
nexus --library "$lib" batch --task stack_yellow_on_blue --episodes 2 --workers 1 \
  --width 160 --height 120 --output "$work/batch"
```

### 分别核对物理验收与数据完整性

`--episodes` 指尝试的回合数。默认从种子 0 开始，每个回合可用 `--retries R` 追加 R 次尝试。查看 `batch_report.json` 中每次最终状态和失败原因。只写入验收成功的回合，全部失败时仅生成报告。下面用读取器重新检查 Parquet、时间戳、视频帧和文件摘要。

```bash
python - "$work/batch" <<'PY'
import json, sys
from pathlib import Path
from nexus.data import reader

root = Path(sys.argv[1])
report = json.loads((root / "batch_report.json").read_bytes())
assert report["accepted"] == 2 and report["failed"] == 0, report
info = reader.verify_dataset(root / "dataset")
assert info["codebase_version"] == "v3.0" and info["total_episodes"] == 2
print(info["codebase_version"], info["total_episodes"], info["total_frames"])
PY
```

预期输出以 `v3.0 2` 开头。数据集的 `data/` 保存数值，`videos/` 保存各路 RGB，`meta/nexus_lineage.jsonl` 记录每回合的种子、指令、代码版本、资产哈希和随机化参数。要在默认库复用示例，复制新增的资产、场景和任务三个子目录到仓库的对应位置，后续可省略 `--library`。

## 4. Route A · 自然语言生成任务

`nexus run --task` 使用已有任务，可离线执行。`--instruction` 调用 DashScope 解析指令、匹配资产、选择或组合场景，再规划技能。指令和相关资产、场景及技能信息会发给模型。请在允许联网的环境中设置密钥，避免把密钥写进仓库或命令历史。

```bash
export DASHSCOPE_API_KEY="$(python -c 'from getpass import getpass; print(getpass("DashScope API Key: "))')"
nexus run --instruction "用 Franka 把蓝色方块放在红色方块上" \
  --save-scene --seed 42 --width 160 --height 120 --output results/route-a
```

优先复用已有场景。只有新组合的场景才会由 `--save-scene` 保存到 `library/scenes/<id>/scene.yaml`。加 `--plan-only` 可先检查 `plan.json`。无法解析所需资产时，`MissingAssetError` 会列出缺失项，CLI 以退出码 **2** 结束。按第 3 节注册到本次命令使用的库后重试。

## 5. Route B · 导入 LeRobot v3 并增强

下例用第 3 节的两回合作为用户数据。换用自己的数据时，将输入指向包含 `meta/info.json` 的目录，指定对应的机器人、场景和任务。场景与任务也可以传 YAML 路径。

```bash
nexus --library "$lib" ingest "$work/batch/dataset" --robot franka_panda \
  --scene yellow_blue_table --task stack_yellow_on_blue --output "$work/replay"
nexus --library "$lib" augment "$work/replay" --samples 4 --seed 10 --workers 1 \
  --width 160 --height 120 --output "$work/augmented"
```

- 导入前先检查**数据分片和通道**。读取器要求每个回合独占一个数值分片和每路相机的一个视频分片。`robot_type` 必须匹配。`observation.state` 和 `action` 的通道名及顺序必须与机器人 `asset.yaml` 的 `state_names`、`action_names` 完全一致。缺失、多出、错序会报错。若有 `control-spec.json`，也会核对其中的通道、机器人和帧率。
- 提供**初始位姿**时，固定场景可用 `layout.positions`。随机布局缺少同一场景的 Nexus 种子时，加 `--poses episodes_poses.json`，按回合提供所有物体的世界坐标，单位为米。单回合示例为 `[{"yellow_cube":[0.43,-0.13,0.02],"blue_cube":[0.44,0.13,0.02,1,0,0,0]}]`，可选四元数按 w、x、y、z 排列。
- 在增强前先查看 `replay/replay_report.json`。指定 `--task` 才会额外验收技能和任务目标。MimicGen 风格的增强从通过验收的示范提取抓放片段，按新位姿做 SE(3) 变换，求逆解并重新仿真。`augmented/augment_report.json` 记录每个样本的状态和原因，合格样本写入 `augmented/dataset/`，可通过 `parent_episode_id` 追溯来源。

### 真实采集示例 · cell_cycle

准备原始 G2/O6 采集目录，保留控制、视频、场景和校验文件。以下命令把原始记录转为 LeRobot v3 并复跑。

```bash
python -m cell_cycle.route_b assets/cell-cycle --width 96 --height 72 --output results/cell-import
python -c "from nexus.data.reader import verify_dataset; print(verify_dataset('results/cell-import/dataset')['splits'])"
```

在 `results/cell-import/ingested/replay_report.json` 中区分本机复跑一致性 `replay_fidelity` 和原始装配验收 `source_physical_acceptance`。这份 15 阶段记录未通过原始严格装配验收，仅进入 `validation` 分区。复跑需要保留原始目录，专用录制场景不参与通用布局增强。

## 6. 查看渲染结果与语义

`batch` 和 `augment` 只保留训练所需的 RGB 和数值数据。要查看完整模态，沿用第 3 节的库，单独运行一回合。

```bash
nexus --library "$lib" run --task stack_yellow_on_blue \
  --width 160 --height 120 --output "$work/run"
ls "$work/run/render"
cat "$work/run/acceptance.json"
```

`render/render.json` 记录后端、帧率、相机和语义文件名。打开 `workcell.mp4` 或 `wrist.mp4` 可看 RGB。同名的 `.depth.npy` 是 float32 米制深度，`.segmentation.npy` 是 int32 geom ID，形状均为 `(帧数, 高, 宽)`。背景为 -1。所有相机共用 `semantics.json`，按 geom ID 的十进制字符串查找几何体名、所属 body、资产 ID、类型和标签。环境的资产为 `null`，未命名几何体的名称为空字符串。

编译器把每个 geom 的资产归属写入 `scene_meta.json` 的 `geom_assets`。旧场景元数据缺少该字段时，请先用相同的场景配置、任务参数和种子重新生成回合。单独回放没有场景元数据的 MJCF 时，所有 geom 都按环境处理。

```bash
python - "$work/run/render" <<'PY'
import json, sys
from pathlib import Path
import numpy as np
from nexus.rendering.photoreal import check_segmentation_consistency

root = Path(sys.argv[1])
meta = json.loads((root / "render.json").read_bytes())
labels = json.loads((root / meta["semantics"]).read_bytes())
depth = np.load(root / "workcell.depth.npy", mmap_mode="r")
before = np.load(root / "workcell.segmentation.npy", mmap_mode="r")
for i in np.unique(before[0]):
    if i >= 0:
        print(i, labels[str(i)], "最近深度（米）", depth[0][before[0] == i].min())
after = before.copy()
print(check_segmentation_consistency(before, after, min_iou=0.85, ignore_ids=(-1,)))
PY
```

上例用相同掩码自检，IoU 应为 1。接入真实感后端时，把 `after` 换为处理后重新分割并对齐到相同 geom ID 的数组。工具跨所有帧统计两侧出现过的非忽略标签，返回 `per_label`、`mean_iou`、`min_iou`、`threshold` 和 `passed`。最差标签达到阈值才通过。忽略所有标签时分数为 1，`per_label` 为空。形状不同或阈值超出 [0, 1] 会抛出 `ValidationError`。

### 实现 PhotorealRenderer

下例在临时目录运行内置任务，用原视频验证接口。接入模型时替换 `render` 方法，读取 `request.rendered[相机名]` 的 `rgb`、`depth`、`segmentation` 路径，将结果写入 `request.output`，返回每路 RGB 视频路径，保持帧数、顺序和帧率。

```bash
python - <<'PY'
from pathlib import Path
from tempfile import TemporaryDirectory
from nexus.planning.task_plan import task_plan
from nexus.rendering.mujoco_renderer import render_episode
from nexus.rendering.photoreal import PhotorealRenderer, PhotorealRequest
from nexus.runtime.runner import EpisodeRunner
from nexus.scenes.scene_registry import SceneRegistry
from nexus.tasks.task_registry import TaskRegistry

class Preview(PhotorealRenderer):
    def render(self, request):
        return {cam: paths["rgb"] for cam, paths in request.rendered.items()}

with TemporaryDirectory() as tmp:
    root = Path(tmp)
    task = TaskRegistry().get("stack_red_on_blue")
    scene = SceneRegistry().get(task.scene)
    episode = EpisodeRunner().run(scene, task_plan(task), root, task=task)
    assert episode.acceptance.accepted
    files = render_episode(episode, root / "render", width=80, height=60)
    request = PhotorealRequest(episode, files, root / "preview")
    print(Preview().render(request))
PY
```

更多示例见[使用指南](docs/USER_GUIDE.md)和[场景目录](docs/SCENE_CATALOG.md)。更新默认场景库后可执行 `nexus scene catalog` 刷新目录。

## 待办清单 (TODO)

- [ ] **M4 电池实验室五站去插件迁移**正在等待本地 `assets/scene-v2/` 资产。历史 `battery_lab` 插件、旧脚本与 `vendor/` 已从 `main` 清理，完整代码归档在 Git 标签 `pre-v3`，后续基于该标签完成迁移验收。
- [ ] 实现**多格式数据转换器**，支持 `rosbag`、`HDF5`、`RLDS`、`LeRobot v2.x` → LeRobot v3。
- [ ] 为**真实感渲染后端**对接视频生成或神经渲染模型，实现 `PhotorealRenderer` 并检查分割一致性。
- [ ] 完成**已下线项归档**，记录 `legacy_tabletop` 依赖缺失的 `finemanip-*` 资产。`nexus platform` 后续基于 `nexus batch` 重建。
