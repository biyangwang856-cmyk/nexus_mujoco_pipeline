# Nexus V3 场景库手册（Scene Catalog）

> **维护约定**：本手册记录 `library/scenes/` 中全部已注册场景。每次通过 `nexus scene save` 或 `SceneRegistry.save()` 注册新场景时，系统会自动刷新本文件；也可随时运行 `.venv/bin/python -m nexus.cli scene catalog` 重新生成。

当前已注册场景总数：**15**

| 场景全景图 | 场景代号 | 包含资产（机器人 / 仪器 / 物体） |
| :---: | :--- | :--- |
| ![battery_assemble_crimp_cell](scene_previews/battery_assemble_crimp_cell.png) | **`battery_assemble_crimp_cell`**<br>G2 workcell with a coin-cell shell, loose layers and an MSK-110 crimper. | **机器人**：`g2crsb90d`<br>**仪器**：`msk110_crimper`<br>**物体**：`case_shell`、`graphite_layer`、`separator`、`zinc_sheet`、`spring_washer` |
| ![battery_centrifuge_tube](scene_previews/battery_centrifuge_tube.png) | **`battery_centrifuge_tube`**<br>G2 workcell with a HERMLE centrifuge and sample tube. | **机器人**：`g2crsb90d`<br>**仪器**：`hermle_z32hk`<br>**物体**：`sample_tube` |
| ![battery_pipette_transfer](scene_previews/battery_pipette_transfer.png) | **`battery_pipette_transfer`**<br>G2 workcell with a Crystalgen pipette and detachable tip. | **机器人**：`g2crsb90d`<br>**仪器**：`crystalgen_pipette`<br>**物体**：`pipette_tip` |
| ![battery_shared_bench](scene_previews/battery_shared_bench.png) | **`battery_shared_bench`**<br>Shared G2 bench with five stations for cleaning, weighing, pipetting, centrifugation and crimping. | **机器人**：`g2crsb90d`<br>**仪器**：`scientz_cleaner`、`xs205_balance`、`crystalgen_pipette`、`hermle_z32hk`、`msk110_crimper`<br>**物体**：`cleaning_part`、`weighing_part`、`pipette_tip`、`sample_tube`、`case_shell`、`graphite_layer`、`separator`、`zinc_sheet`、`spring_washer` |
| ![battery_ultrasonic_clean](scene_previews/battery_ultrasonic_clean.png) | **`battery_ultrasonic_clean`**<br>G2 workcell with a SCIENTZ ultrasonic bath and practice block. | **机器人**：`g2crsb90d`<br>**仪器**：`scientz_cleaner`<br>**物体**：`cleaning_part` |
| ![battery_xs205_weigh](scene_previews/battery_xs205_weigh.png) | **`battery_xs205_weigh`**<br>G2 workcell with an XS205 balance and weighing sample. | **机器人**：`g2crsb90d`<br>**仪器**：`xs205_balance`<br>**物体**：`weighing_part` |
| ![franka_chemlab_bench](scene_previews/franka_chemlab_bench.png) | **`franka_chemlab_bench`**<br>Franka Panda 化学实验工作台，配有 MBZUAI ChemLab-Assets 分析天平（XPR204E）、磁力加热搅拌器（IKA Plate RCT）和样品方块 | **机器人**：`franka_panda`<br>**仪器**：`chemlab_mt_xpr204e`、`chemlab_ika_plate_rctdigital`<br>**物体**：`red_cube` |
| ![franka_cleaner_stage](scene_previews/franka_cleaner_stage.png) | **`franka_cleaner_stage`**<br>Franka Panda, SCIENTZ SB-5200DTD cleaner and a 25 g practice block. | **机器人**：`franka_panda`<br>**仪器**：`scientz_cleaner`<br>**物体**：`cleaning_block_36mm`（实例 `cleaning_part`） |
| ![franka_tabletop_cubes](scene_previews/franka_tabletop_cubes.png) | **`franka_tabletop_cubes`**<br>Franka Panda workcell with two free cubes on a table. | **机器人**：`franka_panda`<br>**物体**：`red_cube`、`blue_cube` |
| ![g2_o6_cell_cycle](scene_previews/g2_o6_cell_cycle.png) | **`g2_o6_cell_cycle`**<br>G2 双臂与双 Linker O6 灵巧手工作台，配有扣式电池零件、四槽夹具、移液器和压封机 | **机器人**：`g2_o6`<br>**仪器**：`o6_msk110_press`、`o6_pipette_r3`<br>**物体**：`o6_tweezers`、`o6_coin_case`、`o6_separator`、`o6_metal_spacer`、`o6_cell_cap`、`o6_four_slot_jig` |
| ![g2_o6_ultrasonic_clean](scene_previews/g2_o6_ultrasonic_clean.png) | **`g2_o6_ultrasonic_clean`**<br>G2 双臂与双 Linker Hand O6 灵巧手工作台，配有 SCIENTZ SB-5200DTD 超声清洗仪和清洗练习件 | **机器人**：`g2_o6`<br>**仪器**：`scientz_cleaner`<br>**物体**：`cleaning_part` |
| ![g2_o6_v2_centrifuge](scene_previews/g2_o6_v2_centrifuge.png) | **`g2_o6_v2_centrifuge`**<br>G2_crsB_o6_v2 双灵巧手工作台，配有 HERMLE Z 32 HK 离心机和样品管 | **机器人**：`g2crsb_o6_v2`<br>**仪器**：`hermle_z32hk`<br>**物体**：`sample_tube` |
| ![g2_o6_v2_crimp](scene_previews/g2_o6_v2_crimp.png) | **`g2_o6_v2_crimp`**<br>G2_crsB_o6_v2 双灵巧手工作台，配有扣式电池零件和 MSK-110 压封机 | **机器人**：`g2crsb_o6_v2`<br>**仪器**：`msk110_crimper`<br>**物体**：`case_shell`、`graphite_layer`、`separator`、`zinc_sheet`、`spring_washer` |
| ![o6_cleaner_stage](scene_previews/o6_cleaner_stage.png) | **`o6_cleaner_stage`**<br>Linker Hand O6 超声清洗工作台，配有 SCIENTZ SB-5200DTD、网篮、定时旋钮和清洗练习件 | **机器人**：`linkerhand_o6_arm`<br>**仪器**：`scientz_cleaner`<br>**物体**：`cleaning_part` |
| ![o6_coin_cell_stage](scene_previews/o6_coin_cell_stage.png) | **`o6_coin_cell_stage`**<br>Linker Hand O6 扣式电池工作台，配有底壳、隔膜、精密镊子、镊子支架和 MSK-110 压封机 | **机器人**：`linkerhand_o6_arm`<br>**仪器**：`msk110_crimper`、`blab_tweezers`<br>**物体**：`case_shell`、`separator` |
