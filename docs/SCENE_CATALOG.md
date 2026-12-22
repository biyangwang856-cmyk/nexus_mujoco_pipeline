# Nexus V2 场景库手册（Scene Catalog）

> **维护约定**：本手册记录 `library/scenes/` 中全部已注册场景。每次通过 `nexus scene save` 或 `SceneRegistry.save()` 注册新场景时，系统会自动刷新本文件；也可随时运行 `.venv/bin/python -m nexus.cli scene catalog` 重新生成。

当前已注册场景总数：**18**

| 场景全景图 | 场景代号 | 包含资产（机器人 / 仪器 / 物体） |
| :---: | :--- | :--- |
| ![battery_assemble_crimp_cell](scene_previews/battery_assemble_crimp_cell.png) | **`battery_assemble_crimp_cell`**<br>Assemble the ordered layers in the nest and actuate the MSK-110 crimper. | **机器人**：`g2crsb90d`<br>**仪器**：`msk110_crimper`<br>**物体**：`case_shell`、`graphite_layer`、`separator`、`zinc_sheet`、`spring_washer` |
| ![battery_centrifuge_tube](scene_previews/battery_centrifuge_tube.png) | **`battery_centrifuge_tube`**<br>Run the indexed HERMLE demonstration cycle and return the tube to the rack. | **机器人**：`g2crsb90d`<br>**仪器**：`hermle_z32hk`<br>**物体**：`sample_tube` |
| ![battery_pipette_transfer](scene_previews/battery_pipette_transfer.png) | **`battery_pipette_transfer`**<br>Fit the Crystalgen tip and transfer simulated water to the receiving vial. | **机器人**：`g2crsb90d`<br>**仪器**：`crystalgen_pipette`<br>**物体**：`pipette_tip` |
| ![battery_shared_bench](scene_previews/battery_shared_bench.png) | **`battery_shared_bench`**<br>Run all five stations on one table with a single G2 and a continuous physics clock. | **机器人**：`g2crsb90d`<br>**仪器**：`scientz_cleaner`、`xs205_balance`、`crystalgen_pipette`、`hermle_z32hk`、`msk110_crimper`<br>**物体**：`cleaning_part`、`weighing_part`、`pipette_tip`、`sample_tube`、`case_shell`、`graphite_layer`、`separator`、`zinc_sheet`、`spring_washer` |
| ![battery_ultrasonic_clean](scene_previews/battery_ultrasonic_clean.png) | **`battery_ultrasonic_clean`**<br>Wash the practice block in the SCIENTZ basket and return it to the handoff pad. | **机器人**：`g2crsb90d`<br>**仪器**：`scientz_cleaner`<br>**物体**：`cleaning_part` |
| ![battery_xs205_weigh](scene_previews/battery_xs205_weigh.png) | **`battery_xs205_weigh`**<br>Open the right XS205 door, load the pan, close the door and read the balance. | **机器人**：`g2crsb90d`<br>**仪器**：`xs205_balance`<br>**物体**：`weighing_part` |
| *(待生成全景图：运行 `nexus scene catalog` 或补充授权资产包)* | **`cap_pen`**<br>用 G2 双臂协同完成给笔盖上笔帽并放回桌面 | **机器人**：`g2crsb90d`<br>**物体**：`pen`、`cap` |
| ![franka_red_blue_stack](scene_previews/franka_red_blue_stack.png) | **`franka_red_blue_stack`**<br>使用 Franka Panda 将红色方块叠在蓝色方块上 | **机器人**：`franka_panda`<br>**物体**：`red_cube`、`blue_cube` |
| ![franka_ultrasonic_clean](scene_previews/franka_ultrasonic_clean.png) | **`franka_ultrasonic_clean`**<br>使用真实 Franka Emika Panda 机械臂将清洗练习件抓取并平稳放入 SCIENTZ SB-5200DTD 超声波清洗仪网篮中 | **机器人**：`franka_panda`<br>**仪器**：`scientz_cleaner`<br>**物体**：`cleaning_part` |
| ![g2_o6_cell_cycle](scene_previews/g2_o6_cell_cycle.png) | **`g2_o6_cell_cycle`**<br>用 G2 双臂与双 Linker O6 灵巧手完成 15 步扣式电池装配、移液、手动压封与取件落桌 | **机器人**：`g2_o6`<br>**仪器**：`o6_msk110_press`、`o6_pipette_r3`<br>**物体**：`o6_tweezers`、`o6_coin_case`、`o6_separator`、`o6_metal_spacer`、`o6_cell_cap`、`o6_four_slot_jig` |
| ![g2_o6_ultrasonic_clean](scene_previews/g2_o6_ultrasonic_clean.png) | **`g2_o6_ultrasonic_clean`**<br>使用 G2 双臂与双 Linker Hand O6 灵巧手（非平行夹爪）完成 SCIENTZ SB-5200DTD 超声波清洗全流程：指尖捏取入篮、拧旋钮定时、按压确认与启动、等待结束并取回交接位 | **机器人**：`g2_o6`<br>**仪器**：`scientz_cleaner`<br>**物体**：`cleaning_part` |
| ![g2_o6_v2_centrifuge](scene_previews/g2_o6_v2_centrifuge.png) | **`g2_o6_v2_centrifuge`**<br>G2_crsB_o6_v2 双灵巧手完成 HERMLE Z 32 HK 离心机取放管、DEMO-01 离心、取管回架并结尾闭盖 | **机器人**：`g2crsb_o6_v2`<br>**仪器**：`hermle_z32hk`<br>**物体**：`sample_tube` |
| ![g2_o6_v2_crimp](scene_previews/g2_o6_v2_crimp.png) | **`g2_o6_v2_crimp`**<br>G2_crsB_o6_v2 灵巧手 23 步自主镊子叠片装配与裸手 MSK-110 压合封口（Task 5） | **机器人**：`g2crsb_o6_v2`<br>**仪器**：`msk110_crimper`<br>**物体**：`case_shell`、`graphite_layer`、`separator`、`zinc_sheet`、`spring_washer` |
| ![o6_cleaner_stage](scene_previews/o6_cleaner_stage.png) | **`o6_cleaner_stage`**<br>Linker Hand O6 超声清洗工作台，配有 SCIENTZ SB-5200DTD、网篮、定时旋钮和清洗练习件 | **机器人**：`linkerhand_o6_arm`<br>**仪器**：`scientz_cleaner`<br>**物体**：`cleaning_part` |
| ![o6_coin_cell_stage](scene_previews/o6_coin_cell_stage.png) | **`o6_coin_cell_stage`**<br>Linker Hand O6 扣式电池工作台，配有底壳、隔膜、精密镊子、镊子支架和 MSK-110 压封机 | **机器人**：`linkerhand_o6_arm`<br>**仪器**：`msk110_crimper`、`blab_tweezers`<br>**物体**：`case_shell`、`separator` |
| *(待生成全景图：运行 `nexus scene catalog` 或补充授权资产包)* | **`phone_in_box`**<br>用 G2 右臂把手机放进开口手机盒中 | **机器人**：`g2crsb90d`<br>**物体**：`phone`、`phone_box` |
| *(待生成全景图：运行 `nexus scene catalog` 或补充授权资产包)* | **`phone_on_table`**<br>用 G2 右臂拿起手机并放回桌面原位 | **机器人**：`g2crsb90d`<br>**物体**：`phone`、`phone_box` |
| ![weigh_sample](scene_previews/weigh_sample.png) | **`weigh_sample`**<br>用 G2 右臂在 XPR204E 分析天平上完成 1.25 g 样品倒样称重 | **机器人**：`g2crsb90d`<br>**仪器**：`xpr204e_balance`<br>**物体**：`petri_dish`、`sample_vial_weigh` |
