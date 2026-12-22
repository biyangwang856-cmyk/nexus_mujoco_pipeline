# Nexus MuJoCo 轨迹生成管线

**V3 入口**　请先阅读 [使用指南](docs/USER_GUIDE.md)。其中介绍本地 Panda 堆叠、清洗仪与 O6 示例，以及资产、技能、场景和任务的注册方式。下文保留原版 G2 环境及脚本的使用说明。

这个独立项目用 Qwen 把自然语言解析为技能计划，再由 MuJoCo 执行 G2 控制并验收物理结果。单任务管线提供平台 API、作业队列、三路视频和 LeRobot v3.0 数据。共用实验台入口在同一场景中连续执行五项实验室操作，保存原始轨迹和四路同步视频。[单工位验收](examples/verified-lab-runs.json) · [五站连续回合验收](examples/shared-bench/workflow-acceptance.json)

## 安装

已验证环境使用 Linux、Python 3.12.3 和 MuJoCo 3.3.7。使用 EGL 离屏渲染时，先安装系统的 OpenGL 和 EGL 库。Ubuntu 上可用 `libgl1 libegl1 libegl-mesa0 libgl1-mesa-dri`。

```bash
python3.12 -m venv reader-env
reader-env/bin/python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.7.1 torchvision==0.22.1
reader-env/bin/python -m pip install -r requirements-reader.txt
reader-env/bin/python -m pip install --target python-deps -r requirements-sim.txt
bash run.sh --help
```

`python-deps/` 提供仿真和编码所用版本。官方读回在 `reader-env/` 中运行。两个上游规划脚本随代码提供。[规划工具版本及许可证](vendor/deepmind/README.md)

## 准备场景资产

从团队授权的场景包取得完整目录，保留 `scene.xml`、网格、纹理以及同目录的来源和校准文件。将所需场景放在仓库根目录 `assets/` 下。

| 运行范围 | 场景目录 |
| --- | --- |
| 实验室五项任务 | `assets/scene-v2/` 和 `assets/battery-lab/`。共用实验台另外读取上游原桌和试剂瓶资产 |
| G2/O6 扣式电池连续装配 | `assets/cell-cycle/`，含原生控制和测量记录 |
| XPR204E 倒样称重 | `assets/scene-v2/` |
| 手机装盒、拿起归位以及跨场景示例 | `assets/finemanip-phone_in_box-v2/` |
| 双臂盖笔帽 | `assets/finemanip-cap_pen-v1/` |

持有原作者授权的 `battery-lab-mujoco` 源码时，可在本地准备设备资产。仓库保留了源资产导入脚本，按授权范围取得原文件后运行以下命令。[电池工位资产来源](https://github.com/SeolforFiver/battery-lab-mujoco)

```bash
reader-env/bin/python lab_scene.py /path/to/battery-lab-mujoco assets/battery-lab
sha256sum --check --ignore-missing docs/scene-assets.sha256
```

场景校验清单记录已验证场景的模型与校准文件版本。USD 转换工具在 `vendor/antigravity/`，使用时另装 `usd-core`，并提供有使用权的上游模型。

## 从自然语言启动

复制 `examples/qwen.example.json` 到 `secrets/qwen.json`，填入团队授权的 OpenAI 兼容 Qwen 网关地址和自己的密钥。

```bash
export GENIE_QWEN_CONFIG="$PWD/secrets/qwen.json"
bash run.sh --scene 0 '用 G2 右臂把手机放进开口盒中。'
```

`bash smoke.sh phone|return|compose|cross|cap|weigh|missing` 提供验收指令。`--prepare-only` 只调用 Qwen 并校验计划。提交数条轨迹时可反复传入 `--scene` 指定允许使用的布局。桌面变体修改真实碰撞体初始布局，保留工件碰撞几何。XPR204E 当前配置使用场景 0。

## 平台调用

```bash
bash run.sh platform serve --port 8793
bash run.sh platform work
```

```bash
curl -sS http://127.0.0.1:8793/v1/jobs \
  -H 'Content-Type: application/json' \
  -d '{"simulator":"mujoco","robot_id":"g2crsb90d","instruction":"用右臂把手机放进盒子","scenes":["0"],"execute":true}'
```

使用响应中的 `status_url` 查询。状态记录带尝试次数、物理失败位置以及读回成功的轨迹。每条数据使用独立的 LeRobot v3.0 数据目录。传入其他机器人的请求返回能力缺口。

`bash run.sh check-platform` 通过同一个 HTTP 路由和独立 SQLite 队列测试真实 Qwen 请求，使用准备模式。

## 轨迹验收

每次正式尝试从独立初始场景连续执行。失败可换候选和种子，并将物理失败信息反馈给 Qwen 进行有边界的计划修正。`raw/physics.jsonl`、`raw/trajectory.npz`、`raw/plan-execution-audit.json` 和 `raw/independent-acceptance.json` 保存控制、接触和验收证据。成功样本生成三路同步视频，使用实际 50 Hz 实测状态与下一时段实际下发控制量，末帧保留在原始记录中。发布格式随附 `control-spec.json` 和官方读取回执。

当前编译器对应装盒、归位、盖笔帽和已建模的倒样称重目标。资产检索针对已复制并带几何语义的候选集。新物体类型、新机器人和缺失控制原语通过结构化缺口返回。资产、原语及验收器新增后，才可扩大对应执行范围。

## 电池实验室仪器工位

工位接入了 SCIENTZ 清洗仪、XS205 天平、Crystalgen R3 移液枪、HERMLE Z 32 HK 离心机和 MSK-110 封口机。场景准入记录引用原资产的 SHA-256。XS205 使用可见的夹爪把手适配件，保留原滑门关节。清洗仪置于独立低位台面，保留原网篮、旋钮和设备控制。

```bash
bash smoke.sh cleaner
bash smoke.sh xs205
bash smoke.sh pipette
bash smoke.sh centrifuge
bash smoke.sh crimp
```

首批默认使用 25 g 惰性刚体、1 分钟仿真清洗和 50 μL 模拟水。清洗完成以设备物理按压事件和仿真计时为准。XS205 读数来自秤盘接触力。移液使用可分离、接触套合的吸头与实物活塞关节，液量使用受活塞操作和容器区域约束的守恒代理。清洗效果、流体动力学和真机量值均属于其他验证范围。

离心机的 DEMO-01 是惰性试管的仿真程序。按键带物理行程，启动状态依赖盖合与管底真实承载，开盖联锁依赖转子停转。封口使用带接触检测的右腕吸盘、被动送料滑台与原模型压头，并以零件次序、支撑、送料位移和压头受力验收。离心分层、材料塑性变形以及真实生产工艺参数需通过独立模型验证。

离心机与封口机的设备驱动通道留在原始记录中。LeRobot 动作记录 G2 驱动通道，封口另有吸盘真空开关。

每回合的 `raw/independent-acceptance.json` 是发布依据。失败会保存 `raw/physics.jsonl` 和实际运动数据。通过后继续渲染和导出，并写出官方读回回执。各工位目前使用一个固定场景配置。

## 原尺寸黑桌上的五站连续回合

共用场景复用原版 `photo_table` 整块黑桌，长 2.80 m、宽 1.08 m、台面距地 0.88 m。清洗、称重、移液、离心和组装压合共用同一个 MuJoCo 场景和仿真时钟。G2 使用轮式底盘转场，按工位调整躯干姿态和腕姿。清洗机使用加长的旋钮拨杆。[桌体几何核验](examples/shared-bench/table-geometry-audit.json)

用已授权的上游源码和已校准的 G2 场景准备资产，再执行一次整段自然语言请求。`--instruction` 可覆盖默认指令。

```bash
export GENIE_BATTERY_LAB_SOURCE=/path/to/battery-lab-mujoco
export GENIE_QWEN_CONFIG="$PWD/secrets/qwen.json"
reader-env/bin/python lab_scene.py "$GENIE_BATTERY_LAB_SOURCE" assets/battery-lab
bash run.sh shared-bench --output shared-workflow/new-run
```

在同一环境中复跑仓库内的 62 步已验证计划，可执行以下命令。

```bash
bash run.sh shared-bench --reuse-plan examples/shared-bench --output shared-workflow/replay-01
```

输出目录的 `plan/`、`scene/` 和 `source/` 保存计划、场景与源码快照。`episode/raw/` 保存 50 Hz 状态、控制指令和接触证据，`episode/workflow-acceptance.json` 记录各阶段及全程验收。成功后输出全景、俯视、左腕和右腕四路 25 fps 视频，逐帧解码核对时间戳。可设置 `GENIE_EGL_GPU` 指定 NVIDIA EGL 设备编号。

已验收的样本长 622.22 秒，保存 31,111 个物理采样点，各机位 15,556 帧。连续回合的数据交付为原始轨迹。LeRobot v3.0 导出和官方读回已在单工位链路验证。清洗用设备状态和定时模型，移液用接触约束的体积模型，离心用演示程序，封口记录压头接触力。[四路视频与原始轨迹下载](https://github.com/biyangwang856-cmyk/nexus_mujoco_pipeline/releases/tag/shared-bench-20261206) · [完整回合数据与解码核验](examples/shared-bench/delivery-audit.json)

## G2/O6 扣式电池连续装配

[离线回合与数据契约](docs/cell-cycle.md)覆盖四槽取件、叠装、双手移液、合壳、手动压封、卸压和取件落桌共 15 步。按文档准备独立的 MuJoCo 3.12.0 环境和授权输入后运行以下命令。

```bash
bash run.sh cell-cycle check
bash run.sh cell-cycle import-recording --output artifacts/cell-review
```

当前回合动作完整，部分接触和姿态未通过严格验收。导入只生成供复核的 LeRobot v3.0 数据，包含三路 50 Hz 图像及对应的 250 Hz 控制序列。使用 `bash run.sh cell-cycle run --output artifacts/cell-strict` 检查精确积分与正式准入。

## 产物位置

运行记录放在 `artifacts/<作业 ID>/sample-*/`。该目录内的 `raw/` 保存 `workcell.mp4`、`left_wrist.mp4`、`right_wrist.mp4` 和 `trajectory.npz`，`dataset-v3-0/` 保存已导出的训练数据。平台队列写入 `platform-state/`。

团队可以通过已有授权渠道取得已验收视频和数据。离线展示页使用 `offline-showcase/media/` 中的同名 MP4 文件，渲染现有清洗回合的命令如下。

```bash
bash run.sh render-cleaner-preview "artifacts/$JOB_ID/$ATTEMPT" offline-showcase/media/cleaner-attempt.mp4
```
