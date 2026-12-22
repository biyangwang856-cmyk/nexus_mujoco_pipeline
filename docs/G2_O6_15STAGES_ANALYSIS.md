# G2 + Linker Hand O6 15 步扣式电池装配与灵巧手技能拆解分析

本文档基于 PR #2（`cell_cycle/`：`acceptance.py`、`lab_views.py`、`left.json`、`right.json`、`trajectory.py`）对 15 个步骤、15 段特写视角及 Linker Hand O6 双灵巧手控制轨迹进行系统拆解，并将其抽象映射为 Nexus V2 三库（资产库 / 技能库 / 场景库）中可跨任务复用的灵巧手通用原语（包括 **G2 + O6 超声波清洗** 等任务）。

---

## 一、Linker Hand O6 灵巧手控制自由度与接触特征

每只 Linker Hand O6 拥有 **6 个主动控制自由度 + 5 个被动耦合自由度**（左/右手分别以 `lh_` / `rh_` 为前缀）：
- **主动通道（6-DOF）**：`thumb_cmc_yaw`、`thumb_cmc_pitch`、`index_mcp_pitch`、`middle_mcp_pitch`、`ring_mcp_pitch`、`pinky_mcp_pitch`
- **被动耦合通道（5-DOF）**：`thumb_ip`、`index_dip`、`middle_dip`、`ring_dip`、`pinky_dip`
- **G2 本体（17-DOF）**：轮式底盘 3 轴（`base_x/y/yaw`）+ 左右 7-DOF 机械臂（`idx21..27_arm_l_joint1..7`、`idx61..67_arm_r_joint1..7`），总计 **29 维机器人动作 / 39 维机器人观测状态**（不含 5 维仪器被动关节）。

---

## 二、15 个步骤（15 段视频）逐阶段拆解与三库映射表

| 阶段 | 中文动作 | 主控手与关键指节 | 对应 V2 阶段技能 | 抽象出的通用灵巧手原语（`dexterous_o6.py`） | 涉及资产（资产库 ID） | 验收核心接触判据（`acceptance.py`） | 特写机位（`lab_views.py`） |
| :---: | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **1** | 取镊 | 右手五指包握，左手初始持枪 | `o6_pick_tweezers` | `o6_tweezer_grasp_park(mode=pickup)` | `g2_o6`, `o6_tweezers`, `o6_pipette_r3` | `pickup_from_blue_lid`, `pickup_from_red_lid` | `take` |
| **2** | 旋腕对槽 | 右手稳持镊子并旋腕对准四槽夹盒 | `o6_align_wrist_slot` | `o6_tweezer_grasp_park(mode=align_slot)` | `o6_tweezers`, `o6_four_slot_jig` | 腕姿对齐与槽位对准 | `pick` → `rack` |
| **3** | 底壳落座 | 右手拇指/食指驱动镊尖夹取底壳 | `o6_seat_case` | `o6_tweezer_micro_manipulate(operation=seat)` | `o6_tweezers`, `o6_coin_case`, `o6_four_slot_jig` | `bottom_shell` + 拇指载荷 > 10 µN | `rack` → `place` → `push` |
| **4** | 隔膜入壳 | 右手拇/食指微力捏合镊片夹取隔膜 | `o6_place_separator` | `o6_tweezer_micro_manipulate(operation=place)` | `o6_tweezers`, `o6_separator`, `o6_coin_case` | `separator_placement` + 双镊片防触底限位 | `rack` → `place` → `drop` |
| **5** | 镊尖微调 | 右手镊尖对隔膜做亚毫米平面微调 | `o6_adjust_separator` | `o6_tweezer_micro_manipulate(operation=nudge_align)` | `o6_tweezers`, `o6_separator` | `separator_alignment`（高度起伏 < 0.01 mm） | `place` → `push` → `place` |
| **6** | 叠金属垫片 | 右手镊尖夹取金属垫片叠放于隔膜上 | `o6_stack_spacer` | `o6_tweezer_micro_manipulate(operation=place)` | `o6_tweezers`, `o6_metal_spacer` | `metal_spacer` + 双垫片连续受力 | `rack` → `place` → `drop` → `pick` |
| **7** | 双手吸液 | 左手拇/食/中三指持枪 + **右手小指按活塞** | `o6_aspirate_electrolyte` | `o6_bimanual_pipette_dose(phase=aspirate, dose_ul=100)` | `o6_pipette_r3` | `pinky_on_plunger_aspirate`（模拟计量 100 µL） | `well` → `hands` |
| **8** | 移液滴加 | 左手定位枪口 + **右手小指按压排液** | `o6_dispense_electrolyte` | `o6_bimanual_pipette_dose(phase=dispense, dose_ul=100)` | `o6_pipette_r3`, `o6_coin_case` | `pinky_on_plunger_dispense`（100 µL 滴入壳内） | `push` → `hands` |
| **9** | 取盖合壳 | 右手镊尖取扣式电池顶盖盖合 | `o6_place_cap` | `o6_tweezer_micro_manipulate(operation=place)` | `o6_tweezers`, `o6_cell_cap`, `o6_coin_case` | `cap_placement` + 启用 32 面内唇接触 | `rack` → `place` → `push` |
| **10** | 轻压调平 | 右手镊尖轻压顶盖调平倾角 | `o6_level_cap` | `o6_tweezer_micro_manipulate(operation=level)` | `o6_tweezers`, `o6_cell_cap` | `cap_alignment`（盖壳倾角 < 0.5°） | `place` → `push` → `place` |
| **11** | 整件入模 | 右手镊尖夹持合壳电池移入 MSK-110 下模 | `o6_load_cell_into_die` | `o6_tweezer_micro_manipulate(operation=load_die)` | `o6_tweezers`, `o6_msk110_press` | `blade_a_on_stack`, `blade_b_on_stack`, `stack_on_lower_die` | `pick` → `drop` → `seat` → `rear` |
| **12** | 镊子归盒 | 右手将镊子放回蓝/红盖归位 | `o6_park_tweezers` | `o6_tweezer_grasp_park(mode=park)` | `o6_tweezers`, `o6_four_slot_jig` | `return_to_blue_lid`, `return_to_red_lid` | `rear` → `side2` → `take` → `side2` |
| **13** | 手动压封 | 右手五指**全掌力握** MSK-110 手柄压封 | `o6_manual_crimp` | `o6_power_grasp_lever(target=msk110_handle)` | `o6_msk110_press` | `lever`, `stack_on_upper_die` + 液压回路响应 | `side2` → `hydraulic` → `pump` → `die` |
| **14** | 转阀卸压 | 右手拇指+食指**捏拧卸压阀** | `o6_release_valve` | `o6_finger_twist_and_press(action=twist_ccw)` | `o6_msk110_press` | `release_valve`（压机卸压复位） | `pump` → `release` → `valve` → `pump` |
| **15** | 取件落桌 | 右手拇指+食指**指尖精密捏取成品**落桌 | `o6_retrieve_cell_to_table` | `o6_precision_pinch_place(target=table)` | `o6_coin_case`, `o6_cell_cap` | `thumb_on_cell`, `index_on_cell`, `cell_on_table` | `release` → `rear` → `seat` → `product` |

---

## 三、灵巧手原语如何直接复用到「G2 + Linker O6 超声波清洗」

从上表可以看到，**Stage 14（指尖拧阀）** 与 **Stage 15（拇指-食指指尖精密捏取）** 抽象出的两个通用灵巧手技能原语，可以直接零改造复用到 **G2 + Linker O6 超声波清洗场景（`g2_o6_ultrasonic_clean`）**：

1. `o6_precision_pinch_place(object=cleaning_part, target=uc_basket, hand=right)` —— 用 O6 灵巧手原生捏取练习件放入 SCIENTZ 网篮（对应 `5090` 已验收集 `cleaner_load_native_grasp: true`）；
2. `o6_finger_twist_and_press(target=scientz_cleaner_dial, action=twist_ccw, value=timer_minutes)` —— 用 O6 指尖旋转清洗仪定时旋钮（对应 `cleaner_turn: true`）；
3. `o6_finger_twist_and_press(target=scientz_cleaner_dial, action=press_confirm / press_start)` —— 轴向按压确认与启动（对应 `cleaner_presses: true`）；
4. `o6_precision_pinch_place(object=cleaning_part, target=cleaner_handoff, hand=right)` —— 清洗完毕用 O6 原生捏取回放交接位（对应 `cleaner_return_native_grasp: true`）。
