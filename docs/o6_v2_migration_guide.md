# `G2_crsB_o6_v2` 灵巧手 MuJoCo 管线适配说明

本分支（`feat/g2-o6-v2-centrifuge`）在保持 `g2crsb90d` 原有五工位与共享实验台零回归的前提下，将已在 Isaac Sim `n18` 实测 13/13 零重试验真的 **`G2_crsB_o6_v2`**（双侧 LinkerHand O6 五指灵巧手 + 腕背 12° 紧凑相机 + 离心机结尾闭盖合约）接入 `nexus_mujoco_pipeline`。

## 1. 准备 LinkerHand O6 MJCF 资产

从官方 `linker-sim-assets` 取得授权的 `linkerhand_o6` 目录，包含：
- `linkerhand_o6_left.xml`
- `linkerhand_o6_right.xml`
- `meshes/{visual,collision}/*.obj`

放置到 `assets/linkerhand_o6/`（或通过环境变量 `GENIE_O6_ASSETS_DIR=/path/to/linkerhand_o6` 指定）。

## 2. 核心适配点

| 模块 | 改动说明 |
|---|---|
| `o6_hand.py` | ① `swap_g2_to_o6_v2()` 自动拆除 G2 旧 90D `gripper_{l,r}_*` 与掌侧 `+77 mm` 支架，按精确 `0.007 m` 法兰偏置挂载左右 LinkerHand O6 MJCF（保留官方 `1.86×` / `0.89×` `<equality>` 欠驱动耦合、`1.0–3.8148 N·m` 力矩限幅及自碰排除），在 `arm_{l,r}_end_link` 腕背 `-X` 侧挂载 `12°` 正立第一视角 `left_wrist`/`right_wrist` 相机并建立 `tcp_{l,r}`（距法兰 `0.152 m`）与 `palm_press_{l,r}` 锚点；② 提供 6 组 O6 标准原语（`open` / `pinch_3finger` / `poke_index` / `hook_edge` / `palm_press` / `fist`）及拇指-对指双向接触判据 |
| `pipeline/robots/g2crsb_o6_v2.json` & `vendor/platform/robot_adapters.py` | 注册 `G2O6Adapter`（`adapter_class = g2_o6_v1`），支持 `g2crsb_o6` / `g2crsb_o6_v2` |
| `task_plan.py` & `collection.py` | 扩展 `SUPPORTED_ROBOTS = ("g2crsb90d", "g2crsb_o6", "g2crsb_o6_v2")`；CLI 支持 `--robot-id g2crsb_o6_v2`，平台 `registry()` 开放 O6 范围 |
| `lab_contracts.py` & `lab_acceptance.py` | 保留 `g2crsb90d` 原 13 步离心机合约；新增可选结尾二次闭盖（`close_lid` + `retreat` → `close_lid_at_end = True` + `lid_closed_at_verdict` 验收），并允许 `g2crsb_o6_v2` 双臂分工操作离心机盖与面板键 |
| `dataset.py` | 新增 `resolve_actuator_qpos_addresses()`，通过 MuJoCo 原生 `actuator_trnid` 映射到真实关节 `qpos` 地址（彻底避免执行器/关节索引漂移），并在 `meta/info.json` 与 `control-spec.json` 写出 `mujoco_<robot_id>` 与 `robot_id` |
| `plant.py` / `controller.py` / `finemanip_control.py` / `lab_runner.py` | 通过 `is_o6_model()` 透明分流抓握指令、双向接触判据、指腹距离与碰撞排除；`g2crsb90d` 路径 100% 保持原样 |

## 3. Linux + MuJoCo 3.3.7 启动示例

```bash
export GENIE_QWEN_CONFIG="$PWD/secrets/qwen.json"
export GENIE_O6_ASSETS_DIR="$PWD/assets/linkerhand_o6"
bash run.sh --robot-id g2crsb_o6_v2 --scene 0 --prepare-only '用 G2_crsB_o6_v2 完成 1 号管位离心机 DEMO-01 流程并在取管回架后关闭盖子。'
```

## 4. 本地单测（无需资产包）

```bash
python -m pytest -q tests/test_o6_v2_mujoco_adaptation.py
```
