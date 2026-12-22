# Nexus V3 使用指南

V3 将工作台和任务分开管理。两个堆叠任务共用同一份场景，任务文件指定目标、步骤和额外的验收检查。以下命令在仓库根目录执行。`--task` 离线运行，`--instruction` 调用在线模型。

## 1. 先跑通内置示例

使用已准备好的 Python 3.12 虚拟环境。命令入口是 `.venv/bin/python -m nexus.cli`，在仓库根目录可直接运行。可编辑安装后也可使用 `.venv/bin/nexus`。若本地已有构建依赖和运行依赖，可用 `uv pip install --python .venv/bin/python --offline --no-build-isolation --no-deps -e .` 安装。

```bash
.venv/bin/python -m nexus.cli asset list
.venv/bin/python -m nexus.cli skill list --robot franka_panda
.venv/bin/python -m nexus.cli scene list
.venv/bin/python -m nexus.cli task list
.venv/bin/python -m nexus.cli task show stack_blue_on_red
.venv/bin/python -m nexus.cli run --task stack_red_on_blue \
  --seed 42 --output results/panda-42
```

成功时终端返回 `"accepted": true`、帧数、相机名和数据集位置。每个回合请用独立的输出目录，避免覆盖已有数据集。仅检查指令和计划时加入 `--plan-only`。使用 `--task` 时可指定任务 ID 或 YAML 路径。用 `--plan plan.json` 提供替代步骤，仍须满足相同任务目标。

Panda 采用七个转动关节、两个平移指关节和简化的连杆碰撞几何。机械臂与环境发生碰撞，简化的连杆之间关闭自碰撞。仿真以 500 Hz 运行，按 50 Hz 采样。夹爪通过两侧指垫的摩擦夹起红块。验收会检查双侧受力、抬升、松手、两块接触、蓝块由桌面支撑，以及末段连续 15 帧的稳定性。测试还会从原始 XML 重新仿真，只输入控制命令，逐帧对比完整关节和物体位姿。

### 只描述工作台，按指令组合技能

[扣式电池台](../library/scenes/o6_coin_cell_stage/scene.yaml)和[清洗台](../library/scenes/o6_cleaner_stage/scene.yaml)只声明机器人、物体、仪器和布局。可用 `cameras` 选取机器人相机。使用 `--instruction` 前，请在环境中设置 `DASHSCOPE_API_KEY`。指令、资产目录、任务、场景地址和可用技能会发送给模型。默认模型为 `qwen-plus`，可通过 `NEXUS_LLM_MODEL` 和 `NEXUS_LLM_BASE_URL` 配置模型及兼容接口地址。缺少密钥或服务请求失败时，命令会报错退出。

指令中可以指定场景 ID。省略时，系统优先复用满足要求且多余实体最少的场景。若需新建场景，系统在机器人工作空间与桌面的交集内随机摆放物体。加入 `--save-scene` 可将新场景保存到 `library/scenes/<id>/scene.yaml`。缺少资产时，命令列出缺失项并以状态码 2 退出。

```bash
.venv/bin/python -m nexus.cli run --instruction "用franka把蓝色方块放在红色方块上" \
  --seed 42 --output results/blue-on-red

.venv/bin/python -m nexus.cli run \
  --instruction "请调用 o6_coin_cell_stage 场景，用灵巧手 O6 拿镊子把第一片隔膜夹起来放进电池外壳里面，然后把镊子放回支架" \
  --seed 7 --width 480 --height 360 --output results/o6-decoupled-cell

.venv/bin/python -m nexus.cli run \
  --instruction "请调用 o6_cleaner_stage 场景，用灵巧手 O6 把清洗练习件放进超声清洗仪网篮并拧动定时旋钮" \
  --width 480 --height 360 --output results/o6-decoupled-cleaner
```

可用 `--task o6_coin_cell_separator` 离线复现扣式电池任务。该任务先调用 `o6_tweezer_grasp_park` 取镊子，再调用 `o6_tweezer_micro_manipulate` 把隔膜放入底壳，最后调用 `o6_tweezer_grasp_park` 归还镊子。

离线任务 `--task o6_ultrasonic_clean` 用 `o6_precision_pinch_place` 徒手夹取练习件，再用 `o6_finger_twist_and_press` 从面板正面看逆时针转一圈。

内置载台有六个位置伺服轴，右手使用官方 O6 网格、六个主动关节和五个联动关节。镊子支架（`layout.supports.blab_tweezers.type: tweezer_stand`）让镊尖朝下。编译器保留原始镊子网格和自由关节，为直径 16 mm 的薄片扩大初始开口，在两侧镊尖加装柔性接触垫，并将 `tw_close` 配置为由手指施力闭合的被动弹簧铰链。0.3 mm 隔膜放在窄支座上，便于两侧镊尖夹住边缘。源底壳为闭合圆柱，编译时保留外径、高度和质量，将底面与环壁分开建模。验收检查拇指和对指对镊子的法向力各自超过 0.05 N、隔膜悬空搬运时两侧镊尖同时受力、归还镊子后隔膜仍稳定落在壳内。清洗台另行检查双指夹取、网篮支撑及手指接触时的旋钮关节位移。

在输出目录查看 `render/workcell.mp4` 和 `render/wrist.mp4`。通过验收后导出并校验 `dataset/` 下的 LeRobot v3.0 数据。通用运行器将 50 Hz 观测写入 `physics.jsonl`，将每个物理步的执行器命令写入 `controls.npy`。用新建的 `MjData` 逐行设置 `ctrl` 并调用 `mj_step` 即可复现轨迹，见[回放测试](../tests/test_decoupled_o6_skills.py)。

### 批量生成与回读

```bash
.venv/bin/nexus batch --task stack_red_on_blue --episodes 6 --workers 2 \
  --width 160 --height 120 --seed 0 --output results/stack-batch
.venv/bin/python -c "from nexus.data.reader import verify_dataset; print(verify_dataset('results/stack-batch/dataset')['total_episodes'])"
```

`run` 和 `batch` 默认分辨率均为 640×480。批处理按编号尝试 `--episodes` 个回合。场景或物理验收失败时，`--retries R` 允许每个回合再试 R 次，默认 0 次。编号从 0 开始，回合 i 的首次种子为 `seed + i * (R + 1)`，每次重试加 1，始终复用同一计划。单回合 `run` 同样支持 `--retries`。

`batch_report.json` 记录各回合的最终种子、重试次数、验收结果和失败原因。只有通过验收的回合按编号顺序写入 `dataset/`，全部失败时仅生成报告。批处理只保留训练用 RGB 视频和数值数据。`meta/nexus_lineage.jsonl` 和回合 Parquet 元数据记录指令、任务和场景哈希、资产哈希、代码版本、种子、规划方式及实际随机化参数。Python 接口 `read_dataset` 会校验整个数据集，并返回包含 `info`、`tasks`、`episodes`、`lineage`、`stats` 和 Arrow 表 `data` 的字典。

任务 YAML 中的 `randomization` 默认关闭。各项支持 `false`、`true` 或参数映射。以下示例列出启用各项时的默认范围。

```text
randomization:
  lighting: {intensity_pct: 0.3, direction_deg: 20.0}
  color: {delta: 0.12}
  camera: {pos_m: 0.02, rot_deg: 3.0}
  physics: {friction_pct: 0.2, mass_pct: 0.2}
```

`batch --paraphrase 3` 会将任务指令发送给已配置的模型，调用一次生成三种表述，按回合轮换。任务目标、步骤和物理验收规则保持不变。省略该参数时可全程离线运行。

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

`kind` 还支持 `instrument` 和 `robot`。机器人清单要写明 `capabilities` 和 `cameras`，可参考 [Panda 清单](../library/assets/robots/franka_panda/asset.yaml)。注册模型负责发现和编译。要驱动新机器人，还需要实现 [RobotAdapter](../nexus/robots/base.py)，用 [`@register_robot("robot_id")`](../nexus/core/registry.py) 注册控制器，并在资产清单中填写 `adapter`。场景准入时会调用 `initialize` 和 `ik`，检查所有物体抓取点和清单声明的站点及控件是否可达。

自动组合场景时，机器人清单中的 `workspace.region_xy` 限定物体中心的采样区域。物体和仪器可用 `footprint.half_size` 或 `footprint.radius` 声明水平尺寸。基本几何体也可从 `geometry.size` 计算尺寸。仪器可通过 `placement.pos` 指定坐标，省略时沿区域边缘放置。`placement.z` 可单独指定高度。作为容器的物体需在 `tags` 中声明 `container`。

场景中的物体和仪器可以直接写资产 ID，也可以写成 `{asset: red_cube, name: red_cube_2}`。布局和技能参数都使用实例名。仪器资产用 `sites` 和 `controls` 声明站点及控件。每个名称可指向一个 MJCF 站点，也可用映射指定 `body`、`site` 或三维局部坐标 `offset`。多个实例声明同名站点时，使用 `实例名.站点名`。例如[清洗仪清单](../library/assets/instruments/battery_lab/scientz_cleaner/asset.yaml)将网篮声明为放置目标和容器，`roles` 包含 `destination` 和 `container`，同时指定了篮体、区域站点和篮沿几何体。

## 3. 注册新技能

新建目录 `tmp_build/providers` 并在其中保存 `my_skills.py`。以下技能让 Panda 保持当前位置，并检查记录时长。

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
.venv/bin/python -m nexus.cli --extensions tmp_build/providers skill show hold_pose
```

装饰器在模块导入时注册类。每次启动命令时，在子命令前传入 `--extensions tmp_build/providers`，可以重复指定多个可信目录。在 Python 中先执行 `import my_skills` 即可。无需改动规划器或运行器。

- `parameters` 默认必填，可用 `required: false` 声明可选参数。物体参数使用 `{"type": "string", "role": "object"}`，校验器会检查它是否出现在场景中。
- 通用场景初始事实为 `empty`。抓取时要求 `empty`，执行后用 `-empty` 删除该事实，用 `held:{object}` 增加持有事实。参数名会被替换成实例名。删除效果支持通配符，例如 `-on:{object}:*` 会移除该物体原有的堆叠关系。规划器检查能力、类型、范围、前置条件和最终目标。
- `execute` 通过适配器发控制指令。`verify` 依靠该步骤的帧记录检查结果。常用字段有 `time`、`positions`、`contacts`、`tcp`、`qpos` 和 `ctrl`。接触记录是两个物体名和法向力，单位为牛顿。不要在执行中改写物体位姿。
- 通过 `SkillRegistry().to_llm_catalog(robot_capabilities)` 检查规划器能看到的技能。内置八个通用技能见 [atomic.py](../nexus/skills/atomic.py)。

## 4. 保存、构建、运行自己的场景

完成上面的资产和技能示例后，将以下内容保存为 `tmp_build/my_stack.yaml`。这里定义绿块和蓝块的初始位置。

```yaml
id: my_stack
description: 绿块和蓝块工作台
robot: franka_panda
objects: [green_cube, blue_cube]
layout:
  mode: fixed
  positions:
    green_cube: [0.44, -0.10]
    blue_cube: [0.48, 0.10]
```

将任务另存为 `tmp_build/green_on_blue.yaml`。

```yaml
id: green_on_blue
scene: my_stack
robot: franka_panda
instruction: 把绿块叠放在蓝块上，撤手后保持半秒
objects: [green_cube, blue_cube]
goal: ['on:green_cube:blue_cube']
steps:
  - {skill: grasp, object: green_cube}
  - {skill: lift, object: green_cube}
  - {skill: place_on, object: green_cube, target: blue_cube}
  - {skill: retreat}
  - {skill: hold_pose, seconds: 0.5}
```

```bash
.venv/bin/python -m nexus.cli --extensions tmp_build/providers scene validate tmp_build/my_stack.yaml --seed 7
.venv/bin/python -m nexus.cli --extensions tmp_build/providers scene save tmp_build/my_stack.yaml
.venv/bin/python -m nexus.cli --extensions tmp_build/providers scene show my_stack
.venv/bin/python -m nexus.cli --extensions tmp_build/providers scene build my_stack --seed 7 --output tmp_build/preview
.venv/bin/python -m nexus.cli --extensions tmp_build/providers run --task tmp_build/green_on_blue.yaml --seed 7 --output results/my-stack-7
```

1. `scene validate` 在临时目录检查物理布局并构建场景，可传 YAML 路径或场景 ID。`scene save` 将配置保存到 `library/scenes/my_stack/scene.yaml`。更新时加 `--overwrite`。
2. `scene build` 输出 `scene.xml` 和 `scene_meta.json`。桌面高度为 0，固定坐标可以只填 x、y，由模型碰撞体计算落桌高度。普通桌面场景会核对重力、焊接约束和初始穿透，再进行 0.4 秒静置检查。
3. `run --task` 从任务指定的场景构建并执行。相同配置与种子可重现布局。每一步都要通过技能验收，产生目标事实的步骤还会用最后 15 帧复验。使用 `--instruction` 时先编译场景并检查可达性，再请求技能计划。若计划未通过符号校验，模型会收到具体错误，最多共尝试三次。

要随机布局，只需替换上例的 `layout` 段，重新保存并运行。区间依次是物体中心的 x 范围与 y 范围。采样器用水平包围圆检查物体之间的最小边缘间距。物理准入失败时最多尝试 50 次，区域过小或间距过大会报错，可扩大范围或减小间距，同时注意机械臂的可达范围。

```yaml
layout:
  mode: random_region
  region_xy: [[0.38, 0.54], [-0.17, 0.17]]
  min_clearance_m: 0.08
```

## 5. 查看证据和数据集

| 输出 | 如何检查 |
|---|---|
| `plan.json`、`scene_meta.json` | 查看技能步骤、参数、随机种子、物体位姿和场景检查结果 |
| `physics.jsonl`、`acceptance.json` | 查看逐帧测量、接触力、设备观测和各项验收结果 |
| `render/<相机名>.mp4` | 查看工作台和腕部相机 RGB 视频。可用 `--width` 和 `--height` 指定正偶数分辨率 |
| `render/*.depth.npy`、`render/*.segmentation.npy` | 数组维度为帧数、高、宽。深度为 float32 米，分割为 int32 的 MuJoCo geom ID，背景为 -1 |
| `render/semantics.json` | 用分割图中的非负 ID 转成字符串查表，读取 geom 名、body 名、资产 ID、类型和标签。文件名见 `render/render.json` 的 `semantics` 字段 |
| `dataset/` | LeRobot v3.0 的 Parquet、MP4、meta、控制通道说明和文件校验清单 |

动作时序见 `dataset/control-spec.json` 的 `action_timing` 字段。Panda 和 O6 载台的 `at_observation` 表示观测时刻采到的伺服目标。旧版 G2 记录的 `next_interval` 采用另一种约定，状态对应下一段 20 毫秒的控制命令，最后一个状态留在原始记录中。

渲染只回放记录的状态。优先使用 MuJoCo 离屏渲染器。无法建立图形上下文时，使用 MuJoCo `mj_multiRay` 在 CPU 上求交，支持透视相机、材质颜色和简化光照。实际后端见 `render/render.json`。所有相机和数据行共用同一采样时钟。只有通过物理验收的回合才能发布。可用下面的命令重新检查帧数、字段、时间戳和文件摘要。

```bash
.venv/bin/python -c "from nexus.data.reader import verify_dataset; print(verify_dataset('results/panda-42/dataset')['total_frames'])"
```

## 6. 设备与工位

`franka_ultrasonic_clean` 在装载后按下预设为一分钟的清洗仪旋钮。设备在每个物理步后读取面板状态，`cleaner_ran_full_timer` 检查物理按压、连续计时和网篮支撑。这个模型只验证设备状态，不评估清洗效果。O6 示例分别演示网篮装载与旋钮转动、镊子夹取隔膜与归位。

```bash
.venv/bin/nexus run --task franka_ultrasonic_clean --output results/wash
.venv/bin/nexus run --task o6_ultrasonic_clean --output results/o6-wash
.venv/bin/nexus run --task o6_coin_cell_separator --output results/o6-cell
```

G2/O6 的 15 阶段采集通过下方的 Route B 导入。电池实验室五站仍在等待本地场景资产，迁移进度见 [待办清单](../README.md)。

自定义设备使用 `@register_device("my_device")` 注册，在仪器清单填写 `device: my_device`。运行器为每个实例分别调用构造函数 `(model, data, name, info, params)`，每次物理积分后调用 `step(model, data, t)`，每次采样时将 `observe()` 返回值写入该帧的 `devices[name]`。设备不能直接改写物体的 `qpos`。

技能声明了效果时，必须实现物理验证。首次调用 `verify` 时，`evidence.frames` 为该步的记录。复验目标时，`evidence.settled` 还包含回合末尾的 15 帧。任务可在 `checks` 中列出额外检查名，对应 `@register_check("my_check")` 注册的 `check(evidence, task) -> bool`。额外检查可以读取整个回合的记录。可用 `@register_check("my_check", required_params=("limit",))` 声明检查所需的任务参数，缺少参数时计划校验会报错。参考[设备实现](../nexus/devices/ultrasonic_cleaner.py)和[计时验收](../nexus/checks/cleaner.py)。

## 7. Route B 导入、复跑与轨迹增强

以下示例使用第 1 节的批量数据。也可将输入目录换成符合 [v3 读取器](../nexus/data/reader.py) 约定的用户数据集。`--scene` 和 `--task` 均支持库 ID 或 YAML 路径。

```bash
.venv/bin/nexus ingest results/stack-batch/dataset --robot franka_panda \
  --scene franka_tabletop_cubes --task stack_red_on_blue --output results/replay
.venv/bin/nexus augment results/replay --samples 50 --workers 2 --seed 0 \
  --width 160 --height 120 --output results/augmented
```

导入时先校验数据集，再按机器人清单逐项核对 `observation.state` 和 `action` 的通道顺序。当前读取器要求每个回合独占数值分片和各路视频分片。外部数据可省略 Nexus 血缘列和日志。没有 `control-spec.json` 时，动作按 `at_observation` 处理，每条命令保持一个采样周期后记录状态。`next_interval` 在执行命令前采样。

初始位姿可通过 `--poses episodes_poses.json` 提供。文件顶层为按回合排列的列表或以回合编号为键的映射。每个物体使用世界坐标，单位为米，四元数顺序为 `qw,qx,qy,qz`。以下为一个回合。

```json
{"0":{"red_cube":[0.43,-0.13,0.02],"blue_cube":[0.44,0.13,0.02,1,0,0,0]}}
```

也可使用固定场景的 `layout.positions`。随机布局需要逐回合位姿或同一场景的 Nexus 种子。导入结果包含 `ingested.json`、每回合的 `physics.jsonl` 和积分初态，以及 `replay_report.json`。省略任务时仅验收物理复跑和记录一致性。指定任务后还会检查技能、目标和任务声明的检查项。

增强从通过复跑验收的示范中检测夹持和松开，按新物体位姿变换末端轨迹，再求解逆运动学并执行物理仿真。每个样本使用一个连续种子。只有通过验收的样本写入 `dataset/`，两个血缘记录中的 `parent_episode_id` 均指向源回合。`augment_report.json` 列出各样本的位姿、检查结果和失败原因。

### 导入 G2/O6 完整采集

```bash
.venv/bin/python -m cell_cycle.route_b assets/cell-cycle --output results/cell-import
```

[转换器](../cell_cycle/route_b.py) 核验 167 个文件，生成 `dataset/` 和 `ingested/replay_report.json`。数据集保留原始观测与全景视频，使用 39 个状态通道、29 个机器人动作通道和 50 Hz 采样。子帧文件保留 250 Hz 命令和浮点精度差值，包括末尾 4 毫秒。复跑仍需访问原始目录中的场景与证据。

`acceptance_scope=physics_replay` 表示本机复跑验收。`replay_fidelity` 逐条比较转换后的控制与原始控制在两套本机模型上的积分结果。`source_qpos_exact` 标明是否与采集平台保存的位置完全一致，`source_physical_acceptance` 保留原有物理审计结论。该记录未通过严格装配验收，仅写入 `validation` 分区。专用工位的完整录制用于复跑，不参与通用物体布局增强。详见 [工位说明](cell-cycle.md)。

## 8. 写实渲染扩展

使用 [PhotorealRenderer](../nexus/rendering/photoreal.py) 和 `@register_renderer("my_renderer")` 注册实现，导入模块后通过 `get_renderer` 取回实现类。完整示例见 [接口测试](../tests/test_data_interfaces.py)。

用 `check_segmentation_consistency(before, after, min_iou=0.85, ignore_ids=(-1,))` 比较处理前后的同形状 geom ID 掩码。跨帧统计每个标签的交并比，任一非忽略标签低于阈值即失败。可运行的示例见 [README 第 6 节](../README.md)。
