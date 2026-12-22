# Nexus V2 使用指南

V2 将资产、技能和场景分别管理。用资产 ID 描述工作台，再通过自然语言或预存步骤指定任务。以下命令在仓库根目录执行，默认使用本地文件和离线规划器。

## 1. 先跑通内置示例

使用已准备好的 Python 3.12 虚拟环境。命令入口是 `.venv/bin/python -m nexus.cli`，在仓库根目录可直接运行。可编辑安装后也可使用 `.venv/bin/nexus`。若本地已有构建依赖和运行依赖，可用 `uv pip install --python .venv/bin/python --offline --no-build-isolation --no-deps -e .` 安装。

```bash
.venv/bin/python -m nexus.cli asset list
.venv/bin/python -m nexus.cli skill list --robot franka_panda
.venv/bin/python -m nexus.cli scene list
.venv/bin/python -m nexus.cli run --scene franka_red_blue_stack \
  --instruction "使用franka机械臂，将桌面上的红色方块放在蓝色方块上" \
  --seed 42 --output results/panda-42
```

成功时终端返回 `"accepted": true`、帧数、相机名和数据集位置。每个回合请用独立的输出目录，避免覆盖已有数据集。仅检查指令和计划时加入 `--plan-only`。已有配方的场景可省略指令，直接执行保存的步骤。

Panda 采用七个转动关节、两个平移指关节和简化的连杆碰撞几何。机械臂与环境发生碰撞，简化的连杆之间关闭自碰撞。仿真以 500 Hz 运行，按 50 Hz 采样。夹爪通过两侧指垫的摩擦夹起红块。验收会检查双侧受力、抬升、松手、两块接触、蓝块由桌面支撑，以及末段连续 15 帧的稳定性。测试还会从原始 XML 重新仿真，只输入控制命令，逐帧对比完整关节和物体位姿。

### 只描述工作台，按指令组合技能

[扣式电池台](../library/scenes/o6_coin_cell_stage/scene.yaml)和[清洗台](../library/scenes/o6_cleaner_stage/scene.yaml)只声明机器人、物体、仪器和布局。可用 `cameras` 选取机器人相机。省略 `plugin` 和 `steps` 时无需填写 `goal`，运行时请给出指令。可直接在指令里写场景 ID，离线规划器会按资产、机器人能力和动词顺序选择技能。保留 `steps` 的场景仍可执行原配方，带 `plugin` 的场景沿用原执行器。

```bash
.venv/bin/python -m nexus.cli run \
  --instruction "请调用 o6_coin_cell_stage 场景，用灵巧手 O6 拿镊子把第一片隔膜夹起来放进电池外壳里面，然后把镊子放回支架" \
  --seed 7 --width 480 --height 360 --output results/o6-decoupled-cell

.venv/bin/python -m nexus.cli run \
  --instruction "请调用 o6_cleaner_stage 场景，用灵巧手 O6 把清洗练习件放进超声清洗仪网篮并拧动定时旋钮" \
  --width 480 --height 360 --output results/o6-decoupled-cleaner
```

扣式电池台先调用 `o6_tweezer_grasp_park` 取镊子，再调用 `o6_tweezer_micro_manipulate` 把隔膜放入底壳，最后调用 `o6_tweezer_grasp_park` 归还镊子。配有 `blab_tweezers` 的 O6 工作台将隔膜、石墨片、锌片或弹簧垫片放入底壳时，默认使用镊子并归还。

清洗台用 `o6_precision_pinch_place` 徒手夹取练习件，再用 `o6_finger_twist_and_press` 从面板正面看逆时针转一圈。也可单独要求按下旋钮。离线语法支持一次放置和同一控件的连续操作，遇到否定指令、缺少的资产或不支持的操作会报错。

内置载台有六个位置伺服轴，右手使用官方 O6 网格、六个主动关节和五个联动关节。镊子支架（`placement.supports.blab_tweezers.type: tweezer_stand`）让镊尖朝下。编译器保留原始镊子网格和自由关节，为直径 16 mm 的薄片扩大初始开口，在两侧镊尖加装柔性接触垫，并将 `tw_close` 配置为由手指施力闭合的被动弹簧铰链。0.3 mm 隔膜放在窄支座上，便于两侧镊尖夹住边缘。源底壳为闭合圆柱，编译时保留外径、高度和质量，将底面与环壁分开建模。验收检查拇指和对指对镊子的法向力各自超过 0.05 N、隔膜悬空搬运时两侧镊尖同时受力、归还镊子后隔膜仍稳定落在壳内。清洗台另行检查双指夹取、网篮支撑及手指接触时的旋钮关节位移。

在输出目录查看 `render/workcell.mp4` 和 `render/wrist.mp4`。通过验收后导出并校验 `dataset/` 下的 LeRobot v3.0 数据。通用运行器将 50 Hz 观测写入 `physics.jsonl`，将每个物理步的执行器命令写入 `controls.npy`。用新建的 `MjData` 逐行设置 `ctrl` 并调用 `mj_step` 即可复现轨迹，见[回放测试](../tests/test_decoupled_o6_skills.py)。

## 2. 提交新资产

### 用几何参数提交一个方块

先在库外建一个目录。将以下内容保存成 `tmp_build/green_cube/asset.yaml`。ID 必须以字母开头，后续字符可以是字母、数字、下划线或短横线。不同类型的资产也要使用不同 ID。

```yaml
id: green_cube
kind: object
description: 绿色方块，边长 4 厘米
geometry:
  type: primitive
  shape: box
  size: [0.02, 0.02, 0.02]
  mass: 0.045
  rgba: [0.08, 0.75, 0.16, 1]
  friction: [1.5, 0.005, 0.0001]
```

长度单位为米，质量单位为千克。`size` 采用 MuJoCo 约定。长方体和椭球填三个半轴，球填一个半径，圆柱和胶囊填半径及圆柱段半长。颜色按 RGBA 顺序填写，范围为 0 至 1。摩擦参数依次为滑动、扭转和滚动摩擦。

```bash
.venv/bin/python -m nexus.cli asset validate tmp_build/green_cube
.venv/bin/python -m nexus.cli asset register tmp_build/green_cube
.venv/bin/python -m nexus.cli asset search 绿色 --kind object
.venv/bin/python -m nexus.cli asset show green_cube
.venv/bin/python -m nexus.cli asset validate green_cube
```

注册会先编译模型。可操作物体必须通过自由落体和落地静置检查。成功后整个目录复制到 `library/assets/objects/green_cube/`。同名提交默认报错，确认需要替换时才加 `--overwrite`。将注册后的目录和相关测试一起提交给团队。

### 提交自己的 MJCF

目录中同时放入 `asset.yaml`、XML 和所需的网格、纹理等本地文件。清单可以写成下面这样。

```yaml
id: sample_block
kind: object
description: 具有独立碰撞体的样品
mjcf: block.xml
```

`block.xml` 的一个最小示例如下。

```xml
<mujoco model="sample_block">
  <worldbody>
    <body name="sample_block">
      <freejoint name="sample_block_free"/>
      <geom type="box" size=".02 .02 .02" mass=".045" condim="4"/>
    </body>
  </worldbody>
</mujoco>
```

物体的根 body 名称应与资产 ID 一致，保留一个自由关节，提供正质量和可碰撞几何。把原点设在希望夹取的位置，桌面、机械臂和灯光留给场景。提交的 XML 使用包内相对路径，场景构建器会将网格和纹理复制到输出目录。

`kind` 还支持 `instrument` 和 `robot`。机器人清单要写明 `capabilities` 和 `cameras`，可参考 [Panda 清单](../library/assets/robots/franka_panda/asset.yaml)。注册模型负责发现和编译。要驱动新机器人，还需要实现 [RobotAdapter](../nexus/robots/base.py)，用 [`@register_robot_adapter(("robot_id",))`](../nexus/robots/registry.py) 注册控制器，运行时导入该模块。具有专属控制逻辑的工位可参考 [电池实验室插件](../nexus/plugins/battery_lab/)。

## 3. 注册新技能

在仓库根目录新建 `my_skills.py`。以下技能让 Panda 保持当前位置，并检查记录时长。

```python
from nexus.skills.base import BaseSkill, SkillSpec, register_skill

@register_skill
class HoldPose(BaseSkill):
    spec = SkillSpec(
        name="hold_pose",
        description="保持当前姿态指定秒数",
        parameters={"seconds": {"type": "number", "minimum": 0.1, "maximum": 5}},
        preconditions=("empty",),
        effects=(),
        capabilities=("manipulation",),
    )

    def execute(self, ctx, **params):
        ctx.robot.wait(params["seconds"])

    def verify(self, evidence, **params):
        return len(evidence.frames) >= int(params["seconds"] * 50)
```

```bash
.venv/bin/python -m nexus.cli --plugin my_skills skill show hold_pose
```

装饰器在模块导入时注册类。每次启动命令时，在子命令前传入 `--plugin my_skills`，可以重复指定多个可信模块。在 Python 中先执行 `import my_skills` 即可。无需改动规划器或运行器。

- `parameters` 默认必填，可用 `required: false` 声明可选参数。物体参数使用 `{"type": "string", "role": "object"}`，校验器会检查它是否出现在场景中。
- 通用场景初始事实为 `empty`。抓取时要求 `empty`，执行后用 `-empty` 删除该事实，用 `held:{object}` 增加持有事实。参数名会被替换成实际 ID。规划器先检查能力、类型、范围和前置条件。
- `execute` 通过适配器发控制指令。`verify` 依靠该步骤的帧记录检查结果。常用字段有 `time`、`positions`、`contacts`、`tcp`、`qpos` 和 `ctrl`。接触记录是两个物体名和法向力，单位为牛顿。不要在执行中改写物体位姿。
- 通过 `SkillRegistry().to_llm_catalog(robot_capabilities)` 检查规划器能看到的技能。内置七个通用技能见 [atomic.py](../nexus/skills/atomic.py)。

## 4. 保存、构建、运行自己的场景

完成上面的资产和技能示例后，将以下内容保存为 `tmp_build/my_stack.yaml`。它会把绿块放在蓝块上，然后停留半秒。

```yaml
id: my_stack
description: 绿块叠放在蓝块上，撤手后保持半秒
robot: franka_panda
objects: [green_cube, blue_cube]
goal: stack
placement:
  mode: fixed
  positions:
    green_cube: [0.44, -0.10]
    blue_cube: [0.48, 0.10]
steps:
  - {skill: grasp, object: green_cube}
  - {skill: lift, object: green_cube}
  - {skill: place_on, object: green_cube, target: blue_cube}
  - {skill: retreat}
  - {skill: hold_pose, seconds: 0.5}
```

```bash
.venv/bin/python -m nexus.cli --plugin my_skills scene validate tmp_build/my_stack.yaml --seed 7
.venv/bin/python -m nexus.cli --plugin my_skills scene save tmp_build/my_stack.yaml
.venv/bin/python -m nexus.cli --plugin my_skills scene show my_stack
.venv/bin/python -m nexus.cli --plugin my_skills scene build my_stack --seed 7 --output tmp_build/preview
.venv/bin/python -m nexus.cli --plugin my_skills run --scene my_stack --seed 7 --output results/my-stack-7
```

1. `scene validate` 在临时目录执行计划校验和构建，可传 YAML 路径或场景 ID。`scene save` 将配置保存到 `library/scenes/my_stack/scene.yaml`。更新时加 `--overwrite`。
2. `scene build` 输出 `scene.xml` 和 `scene_meta.json`。桌面高度为 0，固定坐标可以只填 x、y，由模型碰撞体计算落桌高度。普通桌面场景会核对重力、焊接约束和初始穿透，再进行 0.4 秒静置检查。
3. `run` 从已保存的场景重新构建并执行。相同配置与种子可重现布局。上例省略指令，直接使用保存好的步骤。默认离线解析器支持内置红蓝堆叠指令和下表中的工位参数。需要在线规划时才显式加 `--qwen` 并按 [README](../README.md) 配置 `GENIE_QWEN_CONFIG`，这会把指令与目录信息发送到配置的服务。

要随机布局，只需替换上例的 `placement` 段，重新保存并运行。区间依次是物体中心的 x 范围与 y 范围。采样器用水平包围圆检查物体之间的最小边缘间距。区域过小或间距过大会报错，可扩大范围或减小间距，同时注意机械臂的可达范围。

```yaml
placement:
  mode: random_tabletop
  region_xy: [[0.38, 0.54], [-0.17, 0.17]]
  min_clearance_m: 0.08
```

## 5. 查看证据和数据集

| 输出 | 如何检查 |
|---|---|
| `plan.json`、`scene_meta.json` | 查看技能步骤、参数、随机种子、物体位姿和场景检查结果 |
| `physics.jsonl`、`acceptance.json` | 查看 Panda 的逐帧测量、接触力和各项验收结果。G2 同时保留原有 raw 目录及工位报告 |
| `render/<相机名>.mp4` | 查看工作台和腕部相机 RGB 视频。可用 `--width` 和 `--height` 指定正偶数分辨率 |
| `render/*.depth.npy`、`render/*.segmentation.npy` | 数组维度为帧数、高、宽。深度为 float32 米，分割为 int32 的 MuJoCo geom ID，背景为 -1 |
| `dataset/` | LeRobot v3.0 的 Parquet、MP4、meta、控制通道说明和文件校验清单 |

动作时序见 `dataset/control-spec.json` 的 `action_timing` 字段。Panda 的 `at_observation` 表示观测时刻采到的伺服目标。G2 的 `next_interval` 沿用旧版约定，状态对应下一段 20 毫秒的控制命令，最后一个状态留在原始记录中。

渲染只回放记录的状态。优先使用 MuJoCo 离屏渲染器。无法建立图形上下文时，使用 MuJoCo `mj_multiRay` 在 CPU 上求交，支持透视相机、材质颜色和简化光照。实际后端见 `render/render.json`。所有相机和数据行共用同一采样时钟。只有通过物理验收的回合才能发布。可用下面的命令重新检查帧数、字段、时间戳和文件摘要。

```bash
.venv/bin/python -c "from nexus.data.lerobot_exporter import verify_dataset; print(verify_dataset('results/panda-42/dataset')['total_frames'])"
```

## 6. 使用 G2 电池实验室插件

| 场景 ID | 参数 |
|---|---|
| `battery_ultrasonic_clean` | `timer_minutes` 为 1 至 5 的整数 |
| `battery_xs205_weigh` | 天平稳定后读取实测载荷 |
| `battery_pipette_transfer` | `volume_ul` 为 10 至 100 微升 |
| `battery_centrifuge_tube` | `tube_slot` 为 1 或 2，`cycle_program` 为 `DEMO-01` |
| `battery_assemble_crimp_cell` | `parts_order` 以 `case_shell` 开头，`graphite_layer`、`separator`、`zinc_sheet`、`spring_washer` 各一次 |
| `battery_shared_bench` | 五站共用连续仿真时钟，按上表顺序执行。种子是各工位校准种子的偏移量 |
| `g2_o6_cell_cycle` | G2 双臂 + 双 Linker O6 灵巧手 15 步扣式电池装配（`dose_ul: 100`，`mode: replay \| import_recording`，`review: true \| false`），同时注册了 `cell_cycle_recording` 数据导入器 |

已导入的 `assets/battery-lab/` 包含五站仪器和零件。检查这些文件、解析工单和验证技能次序不需要完整的 G2 模型。

```bash
.venv/bin/python -m nexus.cli asset validate hermle_z32hk
.venv/bin/python -m nexus.cli run --scene battery_pipette_transfer --instruction "转移75微升模拟水" \
  --plan-only --output tmp_build/pipette
.venv/bin/python -m nexus.cli run --scene battery_centrifuge_tube \
  --params '{"tube_slot":2,"cycle_program":"DEMO-01"}' --plan-only --output tmp_build/rotor
```

实际构建和执行 G2 工位还需要本地授权的 `assets/scene-v2/`，包括校准文件和网格。共用实验台另需用 `GENIE_BATTERY_LAB_SOURCE` 指向包含原桌等资产的本地源码目录。缺少这些文件时命令会指出缺失路径，管线不会联网下载或伪造替代模型。文件齐全后去掉 `--plan-only` 即可运行。原有 `smoke.sh` 与 `run.sh` 保留原环境约定，详见 [旧版运行说明](../README.md)。

## 7. 团队扩展接口

| 方向 | 实现与注册 |
|---|---|
| 真机或外部轨迹导入 | [TrajectoryIngester](../nexus/data/ingest_interface.py) 与 `@register_ingester("my_log")` |
| 物体位姿驱动的轨迹增强 | [TrajectoryAugmenter](../nexus/data/augment_interface.py) 与 `@register_augmenter("my_augmenter")`，可重写 `diversity` |
| 写实渲染 | [PhotorealRenderer](../nexus/rendering/photoreal_interface.py) 与 `@register_renderer("my_renderer")` |

注册名采用与资产 ID 相同的字符规则。导入实现模块后，分别用 `get_ingester`、`get_augmenter`、`get_renderer` 取回实现类并实例化。完整示例见 [接口测试](../tests/test_data_interfaces.py)。提交前在仓库根目录执行 `.venv/bin/pytest -q`。

---

## 附录 A：端到端上手演练（注册资产 → 注册技能 → 保存场景 → 生成轨迹）

本附录提供一套可直接复制执行的完整演练，帮助新接入的开发者或用户在 10 分钟内走通三库全流程。所有命令均在仓库根目录执行。

| 步骤 | 目标 | 关键产物 |
| :--- | :--- | :--- |
| **A.1 注册资产** | 提交 4 cm 黄色方块 `yellow_cube` 并过自由落体静置体检 | `library/assets/objects/yellow_cube/` |
| **A.2 注册技能** | 用 `@register_skill` 编写停顿技能 `hold_pose`（零修改主框架） | `my_skills.py`（通过 `--plugin` 加载） |
| **A.3 保存场景** | 组装随机布局场景 `my_yellow_on_blue` 并过物理门禁 | `library/scenes/my_yellow_on_blue/scene.yaml` |
| **A.4 生成轨迹** | 运行仿真、独立物理验收、渲染视频并导出 LeRobot v3.0 | `results/my-first-run/{acceptance.json,render/,dataset/}` |

### A.1 注册新资产（`yellow_cube`）

创建 `tmp_build/yellow_cube/asset.yaml`：

```bash
mkdir -p tmp_build/yellow_cube
cat > tmp_build/yellow_cube/asset.yaml <<'EOF'
id: yellow_cube
kind: object
description: 4 cm yellow cube 黄色方块
geometry:
  type: primitive
  shape: box
  size: [0.02, 0.02, 0.02]          # MuJoCo 约定为半边长（0.02 m = 边长 4 cm）
  mass: 0.045                       # 质量 45 g
  rgba: [0.95, 0.80, 0.10, 1.0]     # 黄色
  friction: [1.5, 0.005, 0.0001]    # 滑动 / 扭转 / 滚动摩擦
EOF
```

执行校验、入库与检索：

```bash
.venv/bin/python -m nexus.cli asset validate tmp_build/yellow_cube
.venv/bin/python -m nexus.cli asset register tmp_build/yellow_cube
.venv/bin/python -m nexus.cli asset search 黄色 --kind object
```

### A.2 注册新技能（`hold_pose`）

新建插件文件 `my_skills.py`：

```bash
cat > my_skills.py <<'EOF'
from nexus.skills.base import BaseSkill, SkillSpec, register_skill


@register_skill
class HoldPose(BaseSkill):
    spec = SkillSpec(
        name="hold_pose",
        description="松手撤回后保持当前姿态停顿指定秒数",
        parameters={"seconds": {"type": "number", "minimum": 0.1, "maximum": 5.0}},
        preconditions=("empty",),
        effects=(),
        capabilities=("manipulation",),
    )

    def execute(self, ctx, **params):
        ctx.robot.wait(params["seconds"])

    def verify(self, evidence, **params):
        return len(evidence.frames) >= int(params["seconds"] * 50)
EOF
```

验证动态挂载成功：

```bash
.venv/bin/python -m nexus.cli --plugin my_skills skill show hold_pose
```

### A.3 组装、校验并保存场景（`my_yellow_on_blue`）

创建场景配方 `tmp_build/my_yellow_on_blue.yaml`：

```bash
cat > tmp_build/my_yellow_on_blue.yaml <<'EOF'
id: my_yellow_on_blue
description: 使用 Franka 将黄色方块叠在蓝色方块上，撤回后停顿半秒
robot: franka_panda
objects: [yellow_cube, blue_cube]
placement:
  mode: random_tabletop
  region_xy: [[0.38, 0.54], [-0.17, 0.17]]
  min_clearance_m: 0.08
goal: stack
steps:
  - {skill: grasp, object: yellow_cube}
  - {skill: lift, object: yellow_cube}
  - {skill: place_on, object: yellow_cube, target: blue_cube}
  - {skill: retreat}
  - {skill: hold_pose, seconds: 0.5}
EOF
```

过场景门禁并保存至场景库：

```bash
.venv/bin/python -m nexus.cli --plugin my_skills scene validate tmp_build/my_yellow_on_blue.yaml --seed 7
.venv/bin/python -m nexus.cli --plugin my_skills scene save tmp_build/my_yellow_on_blue.yaml
.venv/bin/python -m nexus.cli --plugin my_skills scene list
```

### A.4 运行轨迹并核验产出

```bash
.venv/bin/python -m nexus.cli --plugin my_skills run \
  --scene my_yellow_on_blue \
  --seed 7 \
  --width 480 --height 360 \
  --output results/my-first-run
```

核验验收报告与 LeRobot v3.0 数据集：

```bash
# 查看独立物理验收结果（包含 5_hold_pose、bilateral_grasp、stack_contact、stable 等）
cat results/my-first-run/acceptance.json

# 验证导出的 LeRobot v3.0 数据集完整性
.venv/bin/python -c "from nexus.data.lerobot_exporter import verify_dataset; print(verify_dataset('results/my-first-run/dataset'))"

# macOS 上可直接预览渲染出的双机位视频
# open results/my-first-run/render/workcell.mp4
# open results/my-first-run/render/wrist.mp4
```

> **批量采数提示**：更换 `--seed`（如 `8`、`9`）与 `--output` 目录即可在随机无碰撞桌面布局下持续采集多条轨迹。

### A.5 清理演练产物

若本次仅为本地熟悉流程、不需要将练习资产与场景提交至代码库，可执行：

```bash
rm -rf tmp_build my_skills.py library/assets/objects/yellow_cube library/scenes/my_yellow_on_blue results/my-first-run
```
