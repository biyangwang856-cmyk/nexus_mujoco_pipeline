# Nexus V3 资产库手册（Asset Catalog）

> **维护约定**：本手册记录 `library/assets/` 中全部已注册资产。随时运行 `.venv/bin/python -m nexus.cli asset catalog` 刷新表格，加 `--render` 可在 MuJoCo 中批量生成缺失的预览图。

当前已注册资产总数：**256**（机器人 **7** · 物体 **33** · 仪器 **216**）

## 机器人（Robots）（7）

<table>
  <thead>
    <tr>
      <th width="260" align="center">预览图</th>
      <th width="240" align="left">资产 ID / 来源</th>
      <th align="left">说明 / 尺寸 / 控件</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td width="260" align="center"><img src="asset_previews/franka_panda.png" width="240" alt="franka_panda"></td>
      <td width="240"><b><code>franka_<wbr>panda</code></b><br>google-deepmind/mujoco_menagerie/franka_emika_panda</td>
      <td>Official MuJoCo Menagerie Franka Emika Panda 7-DOF arm with parallel gripper and full visual/collision meshes<br>能力：manipulation、press_control</td>
    </tr>
    <tr>
      <td width="260" align="center"><img src="asset_previews/g2_o6.png" width="240" alt="g2_o6"></td>
      <td width="240"><b><code>g2_<wbr>o6</code></b><br>cell-cycle</td>
      <td>G2 dual-arm robot with dual Linker O6 dexterous hands 双臂灵巧手扣式电池装配机器人<br>能力：manipulation、dual_arm、dexterous_o6</td>
    </tr>
    <tr>
      <td width="260" align="center">*(待生成预览图：运行 `nexus asset catalog --render`)*</td>
      <td width="240"><b><code>g2crsb90d</code></b><br>仓库内置</td>
      <td>G2 CRSB90D mobile dual-arm robot with calibrated lab tooling<br>能力：manipulation、battery_lab、dual_arm、vacuum</td>
    </tr>
    <tr>
      <td width="260" align="center">*(待生成预览图：运行 `nexus asset catalog --render`)*</td>
      <td width="240"><b><code>g2crsb_<wbr>o6_<wbr>v2</code></b><br>仓库内置</td>
      <td>G2_crsB_o6_v2 dual-arm robot with dual LinkerHand O6 dexterous hands and 12-deg dorsal wrist cameras<br>能力：manipulation、battery_lab、dual_arm、dexterous_o6、dorsal_wrist_camera_12deg</td>
    </tr>
    <tr>
      <td width="260" align="center"><img src="asset_previews/linkerhand_o6_arm.png" width="240" alt="linkerhand_o6_arm"></td>
      <td width="240"><b><code>linkerhand_<wbr>o6_<wbr>arm</code></b><br>assets/linkerhand_o6/linkerhand_o6_right.xml</td>
      <td>Six-axis wrist carrier with official Linker Hand O6 right hand 灵巧手<br>能力：manipulation、dexterous_o6</td>
    </tr>
    <tr>
      <td width="260" align="center"><img src="asset_previews/linkerhand_o6_left.png" width="240" alt="linkerhand_o6_left"></td>
      <td width="240"><b><code>linkerhand_<wbr>o6_<wbr>left</code></b><br>linker-bot/linker-sim-assets</td>
      <td>Official Linker Hand O6 left dexterous hand (6 active DOFs + 5 coupled DIP/IP DOFs) 灵心巧手 O6 左手<br>能力：dexterous_o6</td>
    </tr>
    <tr>
      <td width="260" align="center"><img src="asset_previews/linkerhand_o6_right.png" width="240" alt="linkerhand_o6_right"></td>
      <td width="240"><b><code>linkerhand_<wbr>o6_<wbr>right</code></b><br>linker-bot/linker-sim-assets</td>
      <td>Official Linker Hand O6 right dexterous hand (6 active DOFs + 5 coupled DIP/IP DOFs) 灵心巧手 O6 右手<br>能力：dexterous_o6</td>
    </tr>
  </tbody>
</table>

## 物体（Objects）（33）

<table>
  <thead>
    <tr>
      <th width="260" align="center">预览图</th>
      <th width="240" align="left">资产 ID / 来源</th>
      <th align="left">说明 / 尺寸 / 控件</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td width="260" align="center"><img src="asset_previews/blab_cleaner_beaker_samples.png" width="240" alt="blab_cleaner_beaker_samples"></td>
      <td width="240"><b><code>blab_<wbr>cleaner_<wbr>beaker_<wbr>samples</code></b><br>SeolforFiver/battery-lab-mujoco</td>
      <td>Glass beaker with seven metal sample discs 含七片金属样件烧杯</td>
    </tr>
    <tr>
      <td width="260" align="center"><img src="asset_previews/blab_powder_vial.png" width="240" alt="blab_powder_vial"></td>
      <td width="240"><b><code>blab_<wbr>powder_<wbr>vial</code></b><br>SeolforFiver/battery-lab-mujoco</td>
      <td>Powder bottle with detachable cap 粉末瓶及瓶盖</td>
    </tr>
    <tr>
      <td width="260" align="center"><img src="asset_previews/blab_reagent_1000ml_amber.png" width="240" alt="blab_reagent_1000ml_amber"></td>
      <td width="240"><b><code>blab_<wbr>reagent_<wbr>1000ml_<wbr>amber</code></b><br>SeolforFiver/battery-lab-mujoco</td>
      <td>1000 mL amber reagent bottle 1000毫升棕色试剂瓶</td>
    </tr>
    <tr>
      <td width="260" align="center"><img src="asset_previews/blab_reagent_1000ml_clear.png" width="240" alt="blab_reagent_1000ml_clear"></td>
      <td width="240"><b><code>blab_<wbr>reagent_<wbr>1000ml_<wbr>clear</code></b><br>SeolforFiver/battery-lab-mujoco</td>
      <td>1000 mL clear reagent bottle 1000毫升透明试剂瓶</td>
    </tr>
    <tr>
      <td width="260" align="center"><img src="asset_previews/blab_reagent_100ml_amber.png" width="240" alt="blab_reagent_100ml_amber"></td>
      <td width="240"><b><code>blab_<wbr>reagent_<wbr>100ml_<wbr>amber</code></b><br>SeolforFiver/battery-lab-mujoco</td>
      <td>100 mL amber reagent bottle 100毫升棕色试剂瓶</td>
    </tr>
    <tr>
      <td width="260" align="center"><img src="asset_previews/blab_reagent_100ml_clear.png" width="240" alt="blab_reagent_100ml_clear"></td>
      <td width="240"><b><code>blab_<wbr>reagent_<wbr>100ml_<wbr>clear</code></b><br>SeolforFiver/battery-lab-mujoco</td>
      <td>100 mL clear reagent bottle 100毫升透明试剂瓶</td>
    </tr>
    <tr>
      <td width="260" align="center"><img src="asset_previews/blab_reagent_250ml_amber.png" width="240" alt="blab_reagent_250ml_amber"></td>
      <td width="240"><b><code>blab_<wbr>reagent_<wbr>250ml_<wbr>amber</code></b><br>SeolforFiver/battery-lab-mujoco</td>
      <td>250 mL amber reagent bottle 250毫升棕色试剂瓶</td>
    </tr>
    <tr>
      <td width="260" align="center"><img src="asset_previews/blab_reagent_250ml_clear.png" width="240" alt="blab_reagent_250ml_clear"></td>
      <td width="240"><b><code>blab_<wbr>reagent_<wbr>250ml_<wbr>clear</code></b><br>SeolforFiver/battery-lab-mujoco</td>
      <td>250 mL clear reagent bottle 250毫升透明试剂瓶</td>
    </tr>
    <tr>
      <td width="260" align="center"><img src="asset_previews/blab_reagent_25ml_amber.png" width="240" alt="blab_reagent_25ml_amber"></td>
      <td width="240"><b><code>blab_<wbr>reagent_<wbr>25ml_<wbr>amber</code></b><br>SeolforFiver/battery-lab-mujoco</td>
      <td>25 mL amber reagent bottle 25毫升棕色试剂瓶</td>
    </tr>
    <tr>
      <td width="260" align="center"><img src="asset_previews/blab_reagent_25ml_clear.png" width="240" alt="blab_reagent_25ml_clear"></td>
      <td width="240"><b><code>blab_<wbr>reagent_<wbr>25ml_<wbr>clear</code></b><br>SeolforFiver/battery-lab-mujoco</td>
      <td>25 mL clear reagent bottle 25毫升透明试剂瓶</td>
    </tr>
    <tr>
      <td width="260" align="center"><img src="asset_previews/blab_reagent_500ml_amber.png" width="240" alt="blab_reagent_500ml_amber"></td>
      <td width="240"><b><code>blab_<wbr>reagent_<wbr>500ml_<wbr>amber</code></b><br>SeolforFiver/battery-lab-mujoco</td>
      <td>500 mL amber reagent bottle 500毫升棕色试剂瓶</td>
    </tr>
    <tr>
      <td width="260" align="center"><img src="asset_previews/blab_reagent_500ml_clear.png" width="240" alt="blab_reagent_500ml_clear"></td>
      <td width="240"><b><code>blab_<wbr>reagent_<wbr>500ml_<wbr>clear</code></b><br>SeolforFiver/battery-lab-mujoco</td>
      <td>500 mL clear reagent bottle 500毫升透明试剂瓶</td>
    </tr>
    <tr>
      <td width="260" align="center"><img src="asset_previews/blab_reagent_50ml_amber.png" width="240" alt="blab_reagent_50ml_amber"></td>
      <td width="240"><b><code>blab_<wbr>reagent_<wbr>50ml_<wbr>amber</code></b><br>SeolforFiver/battery-lab-mujoco</td>
      <td>50 mL amber reagent bottle 50毫升棕色试剂瓶</td>
    </tr>
    <tr>
      <td width="260" align="center"><img src="asset_previews/blab_reagent_50ml_clear.png" width="240" alt="blab_reagent_50ml_clear"></td>
      <td width="240"><b><code>blab_<wbr>reagent_<wbr>50ml_<wbr>clear</code></b><br>SeolforFiver/battery-lab-mujoco</td>
      <td>50 mL clear reagent bottle 50毫升透明试剂瓶</td>
    </tr>
    <tr>
      <td width="260" align="center"><img src="asset_previews/blab_sample_vial.png" width="240" alt="blab_sample_vial"></td>
      <td width="240"><b><code>blab_<wbr>sample_<wbr>vial</code></b><br>SeolforFiver/battery-lab-mujoco</td>
      <td>Glass sample vial 玻璃样品瓶</td>
    </tr>
    <tr>
      <td width="260" align="center"><img src="asset_previews/blue_cube.png" width="240" alt="blue_cube"></td>
      <td width="240"><b><code>blue_<wbr>cube</code></b><br>内置基本几何体</td>
      <td>4 cm blue cube 蓝色方块<br>交互点：grip_point</td>
    </tr>
    <tr>
      <td width="260" align="center"><img src="asset_previews/case_shell.png" width="240" alt="case_shell"></td>
      <td width="240"><b><code>case_<wbr>shell</code></b><br>battery-lab</td>
      <td>coin-cell bottom case 壳体 电池壳<br>交互点：grip_point</td>
    </tr>
    <tr>
      <td width="260" align="center"><img src="asset_previews/cleaning_block_36mm.png" width="240" alt="cleaning_block_36mm"></td>
      <td width="240"><b><code>cleaning_<wbr>block_<wbr>36mm</code></b><br>内置基本几何体</td>
      <td>25 g orange practice block for parallel grippers 大号清洗练习件<br>交互点：grip_point</td>
    </tr>
    <tr>
      <td width="260" align="center"><img src="asset_previews/cleaning_part.png" width="240" alt="cleaning_part"></td>
      <td width="240"><b><code>cleaning_<wbr>part</code></b><br>battery-lab</td>
      <td>25 g inert orange cleaning practice block 清洗练习件<br>交互点：grip_point</td>
    </tr>
    <tr>
      <td width="260" align="center"><img src="asset_previews/graphite_layer.png" width="240" alt="graphite_layer"></td>
      <td width="240"><b><code>graphite_<wbr>layer</code></b><br>battery-lab</td>
      <td>graphite-layer geometry 石墨片 石墨层<br>交互点：grip_point</td>
    </tr>
    <tr>
      <td width="260" align="center"><img src="asset_previews/o6_cell_cap.png" width="240" alt="o6_cell_cap"></td>
      <td width="240"><b><code>o6_<wbr>cell_<wbr>cap</code></b><br>cell-cycle</td>
      <td>Coin-cell top cap seated and leveled prior to crimping 扣式电池顶盖</td>
    </tr>
    <tr>
      <td width="260" align="center"><img src="asset_previews/o6_coin_case.png" width="240" alt="o6_coin_case"></td>
      <td width="240"><b><code>o6_<wbr>coin_<wbr>case</code></b><br>cell-cycle</td>
      <td>Coin-cell bottom case for the G2/O6 15-stage assembly 扣式电池底壳</td>
    </tr>
    <tr>
      <td width="260" align="center"><img src="asset_previews/o6_four_slot_jig.png" width="240" alt="o6_four_slot_jig"></td>
      <td width="240"><b><code>o6_<wbr>four_<wbr>slot_<wbr>jig</code></b><br>cell-cycle</td>
      <td>Four-slot coin-cell assembly fixture box 四槽夹盒</td>
    </tr>
    <tr>
      <td width="260" align="center"><img src="asset_previews/o6_metal_spacer.png" width="240" alt="o6_metal_spacer"></td>
      <td width="240"><b><code>o6_<wbr>metal_<wbr>spacer</code></b><br>cell-cycle</td>
      <td>Coin-cell metal spacer stacked onto the separator 扣式电池金属垫片</td>
    </tr>
    <tr>
      <td width="260" align="center"><img src="asset_previews/o6_separator.png" width="240" alt="o6_separator"></td>
      <td width="240"><b><code>o6_<wbr>separator</code></b><br>cell-cycle</td>
      <td>Coin-cell separator placed and fine-aligned with tweezers 扣式电池隔膜</td>
    </tr>
    <tr>
      <td width="260" align="center"><img src="asset_previews/o6_tweezers.png" width="240" alt="o6_tweezers"></td>
      <td width="240"><b><code>o6_<wbr>tweezers</code></b><br>cell-cycle</td>
      <td>Precision tweezers operated by the right Linker O6 dexterous hand 精密镊子</td>
    </tr>
    <tr>
      <td width="260" align="center"><img src="asset_previews/pipette_tip.png" width="240" alt="pipette_tip"></td>
      <td width="240"><b><code>pipette_<wbr>tip</code></b><br>battery-lab</td>
      <td>detached matching press-fit pipette tip 吸头 枪头</td>
    </tr>
    <tr>
      <td width="260" align="center"><img src="asset_previews/red_cube.png" width="240" alt="red_cube"></td>
      <td width="240"><b><code>red_<wbr>cube</code></b><br>内置基本几何体</td>
      <td>4 cm red cube 红色方块<br>交互点：grip_point</td>
    </tr>
    <tr>
      <td width="260" align="center"><img src="asset_previews/sample_tube.png" width="240" alt="sample_tube"></td>
      <td width="240"><b><code>sample_<wbr>tube</code></b><br>battery-lab</td>
      <td>capped 50 ml Falcon inert test tube 离心管</td>
    </tr>
    <tr>
      <td width="260" align="center"><img src="asset_previews/separator.png" width="240" alt="separator"></td>
      <td width="240"><b><code>separator</code></b><br>battery-lab</td>
      <td>separator geometry 隔膜<br>交互点：grip_point</td>
    </tr>
    <tr>
      <td width="260" align="center"><img src="asset_previews/spring_washer.png" width="240" alt="spring_washer"></td>
      <td width="240"><b><code>spring_<wbr>washer</code></b><br>battery-lab</td>
      <td>spring washer 弹簧垫片 垫圈<br>交互点：grip_point</td>
    </tr>
    <tr>
      <td width="260" align="center"><img src="asset_previews/weighing_part.png" width="240" alt="weighing_part"></td>
      <td width="240"><b><code>weighing_<wbr>part</code></b><br>battery-lab</td>
      <td>inert 25 g test sample in the XS205 workcell 称重样品</td>
    </tr>
    <tr>
      <td width="260" align="center"><img src="asset_previews/zinc_sheet.png" width="240" alt="zinc_sheet"></td>
      <td width="240"><b><code>zinc_<wbr>sheet</code></b><br>battery-lab</td>
      <td>zinc-sheet geometry 锌片<br>交互点：grip_point</td>
    </tr>
  </tbody>
</table>

## 仪器（Instruments）（216）

<table>
  <thead>
    <tr>
      <th width="260" align="center">预览图</th>
      <th width="240" align="left">资产 ID / 来源</th>
      <th align="left">说明 / 尺寸 / 控件</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td width="260" align="center"><img src="asset_previews/blab_astra_camera.png" width="240" alt="blab_astra_camera"></td>
      <td width="240"><b><code>blab_<wbr>astra_<wbr>camera</code></b><br>SeolforFiver/battery-lab-mujoco</td>
      <td>Orbbec Astra RGB-D camera from battery-lab-mujoco 深度相机</td>
    </tr>
    <tr>
      <td width="260" align="center"><img src="asset_previews/blab_cleaner_lid.png" width="240" alt="blab_cleaner_lid"></td>
      <td width="240"><b><code>blab_<wbr>cleaner_<wbr>lid</code></b><br>SeolforFiver/battery-lab-mujoco</td>
      <td>SCIENTZ ultrasonic cleaner stainless lid 超声清洗仪盖板</td>
    </tr>
    <tr>
      <td width="260" align="center"><img src="asset_previews/blab_opentrons_rack.png" width="240" alt="blab_opentrons_rack"></td>
      <td width="240"><b><code>blab_<wbr>opentrons_<wbr>rack</code></b><br>SeolforFiver/battery-lab-mujoco</td>
      <td>Opentrons 4-in-1 50mL tube rack 离心管架</td>
    </tr>
    <tr>
      <td width="260" align="center"><img src="asset_previews/blab_parts_tray.png" width="240" alt="blab_parts_tray"></td>
      <td width="240"><b><code>blab_<wbr>parts_<wbr>tray</code></b><br>SeolforFiver/battery-lab-mujoco</td>
      <td>Five-slot coin-cell parts tray 五格电池零件托盘</td>
    </tr>
    <tr>
      <td width="260" align="center"><img src="asset_previews/blab_tweezers.png" width="240" alt="blab_tweezers"></td>
      <td width="240"><b><code>blab_<wbr>tweezers</code></b><br>SeolforFiver/battery-lab-mujoco</td>
      <td>Precision stainless tweezers from battery-lab-mujoco 不锈钢镊子<br>控件：tw_close<br>交互点：grip_point、tw_tip_a、tw_tip_b</td>
    </tr>
    <tr>
      <td width="260" align="center"><img src="asset_previews/blab_workbench.png" width="240" alt="blab_workbench"></td>
      <td width="240"><b><code>blab_<wbr>workbench</code></b><br>SeolforFiver/battery-lab-mujoco</td>
      <td>Battery lab workbench table from battery-lab-mujoco 实验工作台</td>
    </tr>
    <tr>
      <td width="260" align="center"><img src="asset_previews/chemlab_agilent_1260infinity.png" width="240" alt="chemlab_agilent_1260infinity"></td>
      <td width="240"><b><code>chemlab_<wbr>agilent_<wbr>1260infinity</code></b><br>MBZUAI/ChemLab-Assets</td>
      <td>Supercritical fluid chromatograph (SFC) (Agilent 1260 Infinity III SFC) — Agilent 1260 Infinity III SFC 超临界流体色谱系统<br>尺寸：0.695 × 0.494 × 1.061 m<br>控件：drawer_1、drawer_2、drawer_3、drawer_4、sampler_door 等 6 项</td>
    </tr>
    <tr>
      <td width="260" align="center"><img src="asset_previews/chemlab_agilent_1290infinity.png" width="240" alt="chemlab_agilent_1290infinity"></td>
      <td width="240"><b><code>chemlab_<wbr>agilent_<wbr>1290infinity</code></b><br>MBZUAI/ChemLab-Assets</td>
      <td>GPC/SEC system (Agilent 1290 Infinity II GPC/SEC) — Agilent 1290 Infinity II GPC/SEC 凝胶渗透体积排阻色谱系统<br>尺寸：0.436 × 0.481 × 0.900 m<br>控件：sampler_door、sample_drawer、column_cover</td>
    </tr>
    <tr>
      <td width="260" align="center"><img src="asset_previews/chemlab_agilent_7890b_ssl_fid.png" width="240" alt="chemlab_agilent_7890b_ssl_fid"></td>
      <td width="240"><b><code>chemlab_<wbr>agilent_<wbr>7890b_<wbr>ssl_<wbr>fid</code></b><br>MBZUAI/ChemLab-Assets</td>
      <td>Gas chromatograph (S/SL inlet + FID) (Agilent 7890B) — Agilent 7890B 气相色谱仪（分流/不分流进样口 + FID）<br>尺寸：0.580 × 0.545 × 0.490 m<br>控件：oven_door、detector_cover、start_key、stop_key、power_switch</td>
    </tr>
    <tr>
      <td width="260" align="center"><img src="asset_previews/chemlab_agilent_gc8890b.png" width="240" alt="chemlab_agilent_gc8890b"></td>
      <td width="240"><b><code>chemlab_<wbr>agilent_<wbr>gc8890b</code></b><br>MBZUAI/ChemLab-Assets</td>
      <td>Gas chromatograph (Agilent 8890B GC) — Agilent 8890B GC 气相色谱仪（单S/SL + FID迁移配置）<br>尺寸：0.580 × 0.550 × 0.490 m<br>控件：oven_door、detector_cover、power_switch、oven_door_button</td>
    </tr>
    <tr>
      <td width="260" align="center"><img src="asset_previews/chemlab_agilent_hplc1260.png" width="240" alt="chemlab_agilent_hplc1260"></td>
      <td width="240"><b><code>chemlab_<wbr>agilent_<wbr>hplc1260</code></b><br>MBZUAI/ChemLab-Assets</td>
      <td>HPLC system (Agilent 1260 Infinity III LC) — 高效液相色谱仪 Agilent \| 1260 Infinity III LC<br>尺寸：0.396 × 0.468 × 0.660 m<br>控件：injector_door</td>
    </tr>
    <tr>
      <td width="260" align="center"><img src="asset_previews/chemlab_agilent_hs8697.png" width="240" alt="chemlab_agilent_hs8697"></td>
      <td width="240"><b><code>chemlab_<wbr>agilent_<wbr>hs8697</code></b><br>MBZUAI/ChemLab-Assets</td>
      <td>Headspace autosampler (48-vial tray) (Agilent 8697) — CHEM-108 Agilent 8697 顶空自动进样器（48 位托盘）<br>尺寸：0.599 × 0.731 × 0.800 m<br>控件：lid_hinge、park_button、power_switch</td>
    </tr>
    <tr>
      <td width="260" align="center"><img src="asset_previews/chemlab_alicat_mc_1slpm_rev6.png" width="240" alt="chemlab_alicat_mc_1slpm_rev6"></td>
      <td width="240"><b><code>chemlab_<wbr>alicat_<wbr>mc_<wbr>1slpm_<wbr>rev6</code></b><br>MBZUAI/ChemLab-Assets</td>
      <td>Gas mass-flow controller (Alicat Scientific MC, 1 SLPM full scale, Rev6) — 气体质量流量控制器（Alicat MC，1 SLPM，标准精度，Rev6）<br>尺寸：0.091 × 0.027 × 0.103 m</td>
    </tr>
    <tr>
      <td width="260" align="center"><img src="asset_previews/chemlab_ametek_oxtran.png" width="240" alt="chemlab_ametek_oxtran"></td>
      <td width="240"><b><code>chemlab_<wbr>ametek_<wbr>oxtran</code></b><br>MBZUAI/ChemLab-Assets</td>
      <td>Oxygen transmission-rate analyzer (AMETEK MOCON OX-TRAN 2/22 L) — AMETEK MOCON OX-TRAN 2/22 L 氧气透过率分析仪<br>尺寸：0.305 × 0.615 × 0.501 m<br>控件：cover、drawer_a、clamp_a、drawer_b、clamp_b 等 6 项</td>
    </tr>
    <tr>
      <td width="260" align="center"><img src="asset_previews/chemlab_antonpaar_abbematadvanced.png" width="240" alt="chemlab_antonpaar_abbematadvanced"></td>
      <td width="240"><b><code>chemlab_<wbr>antonpaar_<wbr>abbematadvanced</code></b><br>MBZUAI/ChemLab-Assets</td>
      <td>Digital refractometer (Anton Paar Abbemat Advanced 5201) — Anton Paar Abbemat Advanced 5201数字折射仪<br>尺寸：0.226 × 0.334 × 0.124 m<br>控件：lid</td>
    </tr>
    <tr>
      <td width="260" align="center"><img src="asset_previews/chemlab_antonpaar_autosorb6100.png" width="240" alt="chemlab_antonpaar_autosorb6100"></td>
      <td width="240"><b><code>chemlab_<wbr>antonpaar_<wbr>autosorb6100</code></b><br>MBZUAI/ChemLab-Assets</td>
      <td>Gas physisorption surface-area & pore analyzer (Anton Paar Autosorb 6100) — Anton Paar Autosorb 6100 气体物理吸附比表面积与孔径分析仪<br>尺寸：0.806 × 0.712 × 1.079 m<br>控件：sample_0、sample_1、sample_2、dewar_lift、guard 等 8 项</td>
    </tr>
    <tr>
      <td width="260" align="center"><img src="asset_previews/chemlab_antonpaar_dma5002.png" width="240" alt="chemlab_antonpaar_dma5002"></td>
      <td width="240"><b><code>chemlab_<wbr>antonpaar_<wbr>dma5002</code></b><br>MBZUAI/ChemLab-Assets</td>
      <td>Oscillating U-tube density meter (Anton Paar DMA 5002) — Anton Paar DMA 5002振动管液体密度计<br>尺寸：0.361 × 0.530 × 0.252 m</td>
    </tr>
    <tr>
      <td width="260" align="center"><img src="asset_previews/chemlab_antonpaar_hit300.png" width="240" alt="chemlab_antonpaar_hit300"></td>
      <td width="240"><b><code>chemlab_<wbr>antonpaar_<wbr>hit300</code></b><br>MBZUAI/ChemLab-Assets</td>
      <td>Nanoindentation tester (Anton Paar HIT 300) — Anton Paar HIT 300 纳米压痕仪<br>尺寸：0.269 × 0.259 × 0.420 m<br>控件：stage_y、stage_x、clamp_jaw、load_head、stylus 等 6 项</td>
    </tr>
    <tr>
      <td width="260" align="center"><img src="asset_previews/chemlab_antonpaar_litesizerdia.png" width="240" alt="chemlab_antonpaar_litesizerdia"></td>
      <td width="240"><b><code>chemlab_<wbr>antonpaar_<wbr>litesizerdia</code></b><br>MBZUAI/ChemLab-Assets</td>
      <td>Dynamic image analyzer (particle shape) (Anton Paar Litesizer DIA 700) — Anton Paar Litesizer DIA700 Liquid Flow 动态颗粒图像分析仪<br>尺寸：0.790 × 0.311 × 0.400 m<br>控件：service_cover、objective_turret、power_switch、module_carriage、module_latch 等 7 项</td>
    </tr>
    <tr>
      <td width="260" align="center"><img src="asset_previews/chemlab_antonpaar_litesizerdls.png" width="240" alt="chemlab_antonpaar_litesizerdls"></td>
      <td width="240"><b><code>chemlab_<wbr>antonpaar_<wbr>litesizerdls</code></b><br>MBZUAI/ChemLab-Assets</td>
      <td>DLS & zeta-potential analyzer (Anton Paar Litesizer DLS 701) — Anton Paar Litesizer DLS 701 动态光散射与胶体电位仪<br>尺寸：0.452 × 0.511 × 0.135 m<br>控件：sample_lid、open_button、cell_select、cuvette、cell_cap 等 6 项</td>
    </tr>
    <tr>
      <td width="260" align="center"><img src="asset_previews/chemlab_antonpaar_mcr503.png" width="240" alt="chemlab_antonpaar_mcr503"></td>
      <td width="240"><b><code>chemlab_<wbr>antonpaar_<wbr>mcr503</code></b><br>MBZUAI/ChemLab-Assets</td>
      <td>Rotational & oscillatory rheometer (Anton Paar MCR 503) — Anton Paar MCR 503 旋转与振荡流变仪<br>尺寸：0.453 × 0.673 × 0.775 m<br>控件：head_lift、rotor、power_switch</td>
    </tr>
    <tr>
      <td width="260" align="center"><img src="asset_previews/chemlab_antonpaar_monowave400.png" width="240" alt="chemlab_antonpaar_monowave400"></td>
      <td width="240"><b><code>chemlab_<wbr>antonpaar_<wbr>monowave400</code></b><br>MBZUAI/ChemLab-Assets</td>
      <td>Microwave synthesis reactor (Anton Paar Monowave 400) — Anton Paar Monowave 400微波合成反应器<br>尺寸：0.420 × 0.559 × 0.310 m<br>控件：lid、lock_pin</td>
    </tr>
    <tr>
      <td width="260" align="center"><img src="asset_previews/chemlab_antonpaar_poremaster60.png" width="240" alt="chemlab_antonpaar_poremaster60"></td>
      <td width="240"><b><code>chemlab_<wbr>antonpaar_<wbr>poremaster60</code></b><br>MBZUAI/ChemLab-Assets</td>
      <td>Mercury intrusion porosimeter (Anton Paar PoreMaster 60) — Anton Paar PoreMaster 60 标准型压汞孔隙率分析仪<br>尺寸：0.527 × 0.666 × 0.786 m<br>控件：guard0、guard1、hp_cap、cell_x、cell_y 等 7 项</td>
    </tr>
    <tr>
      <td width="260" align="center"><img src="asset_previews/chemlab_antonpaar_psa1190.png" width="240" alt="chemlab_antonpaar_psa1190"></td>
      <td width="240"><b><code>chemlab_<wbr>antonpaar_<wbr>psa1190</code></b><br>MBZUAI/ChemLab-Assets</td>
      <td>Laser-diffraction particle sizer (Anton Paar PSA 1190) — Anton Paar PSA1190 L/D 激光衍射粒度仪<br>尺寸：0.895 × 0.547 × 0.430 m<br>控件：service_cover、tank_lid、stirrer、ultrasound_knob、circulation_pump 等 9 项</td>
    </tr>
    <tr>
      <td width="260" align="center"><img src="asset_previews/chemlab_antonpaar_rst300.png" width="240" alt="chemlab_antonpaar_rst300"></td>
      <td width="240"><b><code>chemlab_<wbr>antonpaar_<wbr>rst300</code></b><br>MBZUAI/ChemLab-Assets</td>
      <td>Coating scratch tester (Anton Paar RST 300) — Anton Paar RST 300 涂层划痕附着力试验机<br>尺寸：0.364 × 0.369 × 0.542 m<br>控件：load_head、stylus、stage_y、stage_x、clamp_jaw 等 6 项</td>
    </tr>
    <tr>
      <td width="260" align="center"><img src="asset_previews/chemlab_antonpaar_saxspace.png" width="240" alt="chemlab_antonpaar_saxspace"></td>
      <td width="240"><b><code>chemlab_<wbr>antonpaar_<wbr>saxspace</code></b><br>MBZUAI/ChemLab-Assets</td>
      <td>Small-angle X-ray scattering system (Anton Paar SAXSpace) — Anton Paar SAXSpace 小角/广角X射线散射仪（Cu密封管、Kratky块线/点准直、TCStage、MYTHEN2 R 1K探测器2θ臂、ASX自动进样器，含实验桌与柜体）<br>尺寸：1.800 × 0.922 × 1.685 m<br>控件：button_xray_off、button_standby、button_xray_on、button_emergency_stop、hv_enable_selector 等 13 项</td>
    </tr>
    <tr>
      <td width="260" align="center"><img src="asset_previews/chemlab_antonpaar_surpass3.png" width="240" alt="chemlab_antonpaar_surpass3"></td>
      <td width="240"><b><code>chemlab_<wbr>antonpaar_<wbr>surpass3</code></b><br>MBZUAI/ChemLab-Assets</td>
      <td>Solid-surface streaming-potential analyzer (Anton Paar SurPASS 3) — Anton Paar SurPASS 3 固体表面流动电位分析仪<br>尺寸：0.536 × 0.605 × 0.351 m<br>控件：cell_carriage、gap_jaw、cell_lock、beaker_lid、acid_piston 等 7 项</td>
    </tr>
    <tr>
      <td width="260" align="center"><img src="asset_previews/chemlab_antonpaar_trb.png" width="240" alt="chemlab_antonpaar_trb"></td>
      <td width="240"><b><code>chemlab_<wbr>antonpaar_<wbr>trb</code></b><br>MBZUAI/ChemLab-Assets</td>
      <td>Pin-on-disk tribometer (Anton Paar TRB³) — Anton Paar TRB³ 销盘摩擦磨损试验机<br>尺寸：0.532 × 0.443 × 0.501 m<br>控件：lid、radius_carriage、lever_arm、disk、estop 等 6 项</td>
    </tr>
    <tr>
      <td width="260" align="center"><img src="asset_previews/chemlab_antonpaar_ultrapyc5000.png" width="240" alt="chemlab_antonpaar_ultrapyc5000"></td>
      <td width="240"><b><code>chemlab_<wbr>antonpaar_<wbr>ultrapyc5000</code></b><br>MBZUAI/ChemLab-Assets</td>
      <td>Gas pycnometer (true density) (Anton Paar Ultrapyc 5000) — Anton Paar Ultrapyc 5000 气体置换真密度仪<br>尺寸：0.399 × 0.489 × 0.250 m<br>控件：home_button、lid_lift、lower_ring、upper_ring、sample_cup 等 6 项</td>
    </tr>
    <tr>
      <td width="260" align="center"><img src="asset_previews/chemlab_applied_sx20.png" width="240" alt="chemlab_applied_sx20"></td>
      <td width="240"><b><code>chemlab_<wbr>applied_<wbr>sx20</code></b><br>MBZUAI/ChemLab-Assets</td>
      <td>Stopped-flow kinetics spectrometer (Applied Photophysics SX20) — Applied Photophysics SX20 停流反应动力学光谱仪<br>尺寸：1.560 × 0.550 × 0.632 m<br>控件：bath_cover、drive_yoke、valve_a、valve_b、stop_plunger 等 6 项</td>
    </tr>
    <tr>
      <td width="260" align="center"><img src="asset_previews/chemlab_aqualab_4te.png" width="240" alt="chemlab_aqualab_4te"></td>
      <td width="240"><b><code>chemlab_<wbr>aqualab_<wbr>4te</code></b><br>MBZUAI/ChemLab-Assets</td>
      <td>Water-activity meter (AQUALAB 4TE) — AQUALAB 4TE水活度仪<br>尺寸：0.267 × 0.184 × 0.129 m<br>控件：lid、lever_lock</td>
    </tr>
    <tr>
      <td width="260" align="center"><img src="asset_previews/chemlab_arradiance_gemstarxt.png" width="240" alt="chemlab_arradiance_gemstarxt"></td>
      <td width="240"><b><code>chemlab_<wbr>arradiance_<wbr>gemstarxt</code></b><br>MBZUAI/ChemLab-Assets</td>
      <td>Atomic layer deposition system (Arradiance GEMStar XT-SP (PEALD / thermal ALD)) — Arradiance GEMStar XT-SP单歧管PEALD/热ALD系统<br>尺寸：1.173 × 0.641 × 0.637 m<br>控件：door、precursor_valve_0、precursor_valve_1、precursor_valve_2、precursor_valve_3 等 8 项</td>
    </tr>
    <tr>
      <td width="260" align="center"><img src="asset_previews/chemlab_azenta_automated_roll_heat_sealer_a4s.png" width="240" alt="chemlab_azenta_automated_roll_heat_sealer_a4s"></td>
      <td width="240"><b><code>chemlab_<wbr>azenta_<wbr>automated_<wbr>roll_<wbr>heat_<wbr>sealer_<wbr>a4s</code></b><br>MBZUAI/ChemLab-Assets</td>
      <td>Automated microplate heat sealer (Azenta Life Sciences Automated Roll Heat Sealer (a4S)) — 自动微孔板热封膜机<br>尺寸：0.231 × 0.507 × 0.403 m<br>控件：press</td>
    </tr>
    <tr>
      <td width="260" align="center"><img src="asset_previews/chemlab_azenta_intellixcap_s1_46_0001.png" width="240" alt="chemlab_azenta_intellixcap_s1_46_0001"></td>
      <td width="240"><b><code>chemlab_<wbr>azenta_<wbr>intellixcap_<wbr>s1_<wbr>46_<wbr>0001</code></b><br>MBZUAI/ChemLab-Assets</td>
      <td>Automated tube decapper/recapper (Azenta Life Sciences IntelliXcap S1 46-0001) — 自动开盖封盖机<br>尺寸：0.170 × 0.240 × 0.300 m<br>控件：spindle、jaw_left、jaw_right、power_selection_button、trigger_disc_key</td>
    </tr>
    <tr>
      <td width="260" align="center"><img src="asset_previews/chemlab_bd_facsariaiii.png" width="240" alt="chemlab_bd_facsariaiii"></td>
      <td width="240"><b><code>chemlab_<wbr>bd_<wbr>facsariaiii</code></b><br>MBZUAI/ChemLab-Assets</td>
      <td>Flow cytometer & cell sorter (BD Biosciences FACSAria III) — BD FACSAria III流式细胞分选仪（2018规格，四激光）<br>尺寸：2.135 × 0.729 × 0.710 m<br>控件：optics_door、power_button、flow_cell_door、aspirator_drawer、sort_chamber_door 等 10 项</td>
    </tr>
    <tr>
      <td width="260" align="center"><img src="asset_previews/chemlab_binder_fd056.png" width="240" alt="chemlab_binder_fd056"></td>
      <td width="240"><b><code>chemlab_<wbr>binder_<wbr>fd056</code></b><br>MBZUAI/ChemLab-Assets</td>
      <td>Forced-convection drying oven (BINDER FD 56) — 强制对流干燥箱BINDER FD 56（FD056-230V，标准配置）<br>尺寸：0.564 × 0.642 × 0.625 m<br>控件：flap_actuator、door、btn_up、btn_down、btn_ok 等 7 项</td>
    </tr>
    <tr>
      <td width="260" align="center"><img src="asset_previews/chemlab_binder_kbf115.png" width="240" alt="chemlab_binder_kbf115"></td>
      <td width="240"><b><code>chemlab_<wbr>binder_<wbr>kbf115</code></b><br>MBZUAI/ChemLab-Assets</td>
      <td>Constant climate (T/RH) chamber (BINDER KBF 115) — 恒温恒湿试验箱BINDER KBF 115（102 L，KBF115-230V，9020-0320）<br>尺寸：0.905 × 0.797 × 1.050 m<br>控件：glass_door、outer_door、power_switch</td>
    </tr>
    <tr>
      <td width="260" align="center"><img src="asset_previews/chemlab_binder_vd56.png" width="240" alt="chemlab_binder_vd56"></td>
      <td width="240"><b><code>chemlab_<wbr>binder_<wbr>vd56</code></b><br>MBZUAI/ChemLab-Assets</td>
      <td>Vacuum drying oven (BINDER VD 56) — BINDER VD 56 真空干燥箱（标准单铝搁板配置）<br>尺寸：0.638 × 0.538 × 0.815 m<br>控件：door、vacuum_valve、vent_valve</td>
    </tr>
    <tr>
      <td width="260" align="center"><img src="asset_previews/chemlab_biolin_mediuml.png" width="240" alt="chemlab_biolin_mediuml"></td>
      <td width="240"><b><code>chemlab_<wbr>biolin_<wbr>mediuml</code></b><br>MBZUAI/ChemLab-Assets</td>
      <td>Langmuir / Langmuir–Blodgett trough (Biolin Scientific KSV NIMA Medium L&LB Trough) — KSV NIMA Medium L&LB Langmuir 单分子膜槽<br>尺寸：0.662 × 0.308 × 0.455 m<br>控件：subphase、barrier_left、barrier_right、dipper、clamp_jaw 等 7 项</td>
    </tr>
    <tr>
      <td width="260" align="center"><img src="asset_previews/chemlab_biolin_sigma700.png" width="240" alt="chemlab_biolin_sigma700"></td>
      <td width="240"><b><code>chemlab_<wbr>biolin_<wbr>sigma700</code></b><br>MBZUAI/ChemLab-Assets</td>
      <td>Force tensiometer (Biolin Scientific Sigma 700) — Biolin Scientific Sigma700 力学式表面张力仪<br>尺寸：0.244 × 0.333 × 0.620 m<br>控件：door、stage、stirrer_rotor、probe_plate、probe_ring 等 7 项</td>
    </tr>
    <tr>
      <td width="260" align="center"><img src="asset_previews/chemlab_biolin_thetaflex.png" width="240" alt="chemlab_biolin_thetaflex"></td>
      <td width="240"><b><code>chemlab_<wbr>biolin_<wbr>thetaflex</code></b><br>MBZUAI/ChemLab-Assets</td>
      <td>Optical contact-angle meter (Biolin Scientific Theta Flex) — Biolin Scientific Theta Flex 光学接触角测量仪<br>尺寸：0.766 × 0.252 × 0.559 m<br>控件：stage_x、stage_y、stage_z、focus、dispenser 等 8 项</td>
    </tr>
    <tr>
      <td width="260" align="center"><img src="asset_previews/chemlab_biorad_cfxopus.png" width="240" alt="chemlab_biorad_cfxopus"></td>
      <td width="240"><b><code>chemlab_<wbr>biorad_<wbr>cfxopus</code></b><br>MBZUAI/ChemLab-Assets</td>
      <td>Real-time qPCR system (Bio-Rad CFX Opus 96) — Bio-Rad CFX Opus 96实时荧光定量PCR仪（12011319）<br>尺寸：0.330 × 0.561 × 0.360 m<br>控件：lid、touch_screen、switch_power</td>
    </tr>
    <tr>
      <td width="260" align="center"><img src="asset_previews/chemlab_biorad_miniprotean.png" width="240" alt="chemlab_biorad_miniprotean"></td>
      <td width="240"><b><code>chemlab_<wbr>biorad_<wbr>miniprotean</code></b><br>MBZUAI/ChemLab-Assets</td>
      <td>Gel electrophoresis system (Bio-Rad Mini-PROTEAN Tetra + power supply) — Bio-Rad Mini-PROTEAN Tetra垂直电泳槽（电极模块，可加陪伴模块运行1–4块胶）+ PowerPac Basic电源<br>尺寸：0.410 × 0.289 × 0.199 m<br>控件：key_display_mode、key_up、key_down、key_stop、key_run_pause 等 8 项</td>
    </tr>
    <tr>
      <td width="260" align="center"><img src="asset_previews/chemlab_biotage_extrahera_classic.png" width="240" alt="chemlab_biotage_extrahera_classic"></td>
      <td width="240"><b><code>chemlab_<wbr>biotage_<wbr>extrahera_<wbr>classic</code></b><br>MBZUAI/ChemLab-Assets</td>
      <td>Automated solid-phase extraction workstation (Biotage Extrahera Classic) — Biotage Extrahera Classic 自动固相萃取工作站<br>尺寸：0.860 × 0.570 × 0.730 m<br>控件：mains_switch</td>
    </tr>
    <tr>
      <td width="260" align="center"><img src="asset_previews/chemlab_biotage_selekt.png" width="240" alt="chemlab_biotage_selekt"></td>
      <td width="240"><b><code>chemlab_<wbr>biotage_<wbr>selekt</code></b><br>MBZUAI/ChemLab-Assets</td>
      <td>Automated flash chromatography system (Biotage Selekt (UV, single bed)) — Biotage Selekt双通道单床UV快速制备色谱仪<br>尺寸：0.335 × 0.393 × 0.545 m<br>控件：tray、collector_y、collector_x</td>
    </tr>
    <tr>
      <td width="260" align="center"><img src="asset_previews/chemlab_biotek_405ts.png" width="240" alt="chemlab_biotek_405ts"></td>
      <td width="240"><b><code>chemlab_<wbr>biotek_<wbr>405ts</code></b><br>MBZUAI/ChemLab-Assets</td>
      <td>Microplate washer (Agilent BioTek 405 TS (96-tube manifold)) — Agilent BioTek 405 TS微孔板洗板机（单96管洗头，内置四路缓冲切换A–D，标准SBS载板）<br>尺寸：0.356 × 0.432 × 0.254 m<br>控件：plate_carrier、manifold、switch_power</td>
    </tr>
    <tr>
      <td width="260" align="center"><img src="asset_previews/chemlab_bmg_clariostarplus.png" width="240" alt="chemlab_bmg_clariostarplus"></td>
      <td width="240"><b><code>chemlab_<wbr>bmg_<wbr>clariostarplus</code></b><br>MBZUAI/ChemLab-Assets</td>
      <td>Multi-mode microplate reader (BMG LABTECH CLARIOstar Plus) — 多模式微孔板读板仪BMG LABTECH CLARIOstar Plus（光谱仪吸光、LVF单色器荧光、偏振、发光，两个注射泵）<br>尺寸：0.451 × 0.517 × 0.401 m<br>控件：power_button、top_lid、plate_carrier、injector_a_plunger、injector_b_plunger</td>
    </tr>
    <tr>
      <td width="260" align="center"><img src="asset_previews/chemlab_bronkhorst_cemw.png" width="240" alt="chemlab_bronkhorst_cemw"></td>
      <td width="240"><b><code>chemlab_<wbr>bronkhorst_<wbr>cemw</code></b><br>MBZUAI/ChemLab-Assets</td>
      <td>Controlled evaporator & mixer (Bronkhorst CEM W-202A) — 受控蒸发与混气进料器Bronkhorst CEM W-202A-NN0-K（三通混合阀＋100 W换热器）<br>尺寸：0.120 × 0.110 × 0.382 m<br>控件：bleed_fitting</td>
    </tr>
    <tr>
      <td width="260" align="center"><img src="asset_previews/chemlab_bronkhorst_p702cv_5bar_gauge_n2.png" width="240" alt="chemlab_bronkhorst_p702cv_5bar_gauge_n2"></td>
      <td width="240"><b><code>chemlab_<wbr>bronkhorst_<wbr>p702cv_<wbr>5bar_<wbr>gauge_<wbr>n2</code></b><br>MBZUAI/ChemLab-Assets</td>
      <td>Electronic back-pressure controller (Bronkhorst EL-PRESS P-702CV) — 电子背压控制器<br>尺寸：0.127 × 0.025 × 0.123 m<br>控件：valve_poppet、multifunction_switch</td>
    </tr>
    <tr>
      <td width="260" align="center"><img src="asset_previews/chemlab_brooks_preciseflex_400.png" width="240" alt="chemlab_brooks_preciseflex_400"></td>
      <td width="240"><b><code>chemlab_<wbr>brooks_<wbr>preciseflex_<wbr>400</code></b><br>MBZUAI/ChemLab-Assets</td>
      <td>Lab sample-transfer robot arm (Brooks Automation PreciseFlex 400) — 实验室样品转运机械臂 — Brooks Automation PreciseFlex 400 标准臂400 mm行程<br>尺寸：0.715 × 0.211 × 0.682 m<br>控件：j1_z、j2_shoulder、j3_elbow、j4_wrist</td>
    </tr>
    <tr>
      <td width="260" align="center"><img src="asset_previews/chemlab_bruker_magnettechesr5000.png" width="240" alt="chemlab_bruker_magnettechesr5000"></td>
      <td width="240"><b><code>chemlab_<wbr>bruker_<wbr>magnettechesr5000</code></b><br>MBZUAI/ChemLab-Assets</td>
      <td>Benchtop EPR spectrometer (Bruker Magnettech ESR5000) — Bruker Magnettech ESR5000 电子顺磁共振谱仪<br>尺寸：0.397 × 0.426 × 0.203 m<br>控件：sample_lid</td>
    </tr>
    <tr>
      <td width="260" align="center"><img src="asset_previews/chemlab_bruker_minispecmq20.png" width="240" alt="chemlab_bruker_minispecmq20"></td>
      <td width="240"><b><code>chemlab_<wbr>bruker_<wbr>minispecmq20</code></b><br>MBZUAI/ChemLab-Assets</td>
      <td>Time-domain NMR relaxometer (Bruker minispec mq20) — Bruker minispec mq20时域核磁弛豫分析仪<br>尺寸：0.749 × 0.787 × 0.356 m<br>控件：sample_lid</td>
    </tr>
    <tr>
      <td width="260" align="center"><img src="asset_previews/chemlab_bruker_x4poseidon.png" width="240" alt="chemlab_bruker_x4poseidon"></td>
      <td width="240"><b><code>chemlab_<wbr>bruker_<wbr>x4poseidon</code></b><br>MBZUAI/ChemLab-Assets</td>
      <td>Micro X-ray computed tomography (Bruker X4 POSEIDON) — Bruker X4 POSEIDON台式三维X射线显微镜/微米CT（反射源基本配置：反射式X射线源、7 MP平板探测器、标准旋转台、固定扫描几何、7位滤片转换器，含工作站）<br>尺寸：1.885 × 0.622 × 0.722 m<br>控件：door_glass、button_emergency_stop、button_mains、filter_slide、sample_carriage 等 7 项</td>
    </tr>
    <tr>
      <td width="260" align="center"><img src="asset_previews/chemlab_buchi_encapsulatorb.png" width="240" alt="chemlab_buchi_encapsulatorb"></td>
      <td width="240"><b><code>chemlab_<wbr>buchi_<wbr>encapsulatorb</code></b><br>MBZUAI/ChemLab-Assets</td>
      <td>Vibrating-nozzle encapsulator (BUCHI Encapsulator B-390) — BUCHI Encapsulator B-390振动喷嘴微胶囊制备仪<br>尺寸：0.435 × 0.413 × 0.290 m<br>控件：pressure_regulator、membrane、electrode、flow_valve</td>
    </tr>
    <tr>
      <td width="260" align="center"><img src="asset_previews/chemlab_buchi_hydrolexh.png" width="240" alt="chemlab_buchi_hydrolexh"></td>
      <td width="240"><b><code>chemlab_<wbr>buchi_<wbr>hydrolexh</code></b><br>MBZUAI/ChemLab-Assets</td>
      <td>Acid hydrolysis unit (BUCHI HydrolEx H-506) — BUCHI HydrolEx H-506酸水解前处理仪<br>尺寸：0.312 × 0.615 × 0.468 m<br>控件：power_dial、lever、rack、stopcock_1、stopcock_2 等 9 项</td>
    </tr>
    <tr>
      <td width="260" align="center"><img src="asset_previews/chemlab_buchi_lyovapor_l250_pro.png" width="240" alt="chemlab_buchi_lyovapor_l250_pro"></td>
      <td width="240"><b><code>chemlab_<wbr>buchi_<wbr>lyovapor_<wbr>l250_<wbr>pro</code></b><br>MBZUAI/ChemLab-Assets</td>
      <td>Freeze dryer (BUCHI Lyovapor L-250 Pro) — 冷冻干燥机 BUCHI Lyovapor L-250 Pro<br>尺寸：0.503 × 0.645 × 0.927 m<br>控件：lid</td>
    </tr>
    <tr>
      <td width="260" align="center"><img src="asset_previews/chemlab_buchi_minispray.png" width="240" alt="chemlab_buchi_minispray"></td>
      <td width="240"><b><code>chemlab_<wbr>buchi_<wbr>minispray</code></b><br>MBZUAI/ChemLab-Assets</td>
      <td>Lab spray dryer (BUCHI Mini Spray Dryer S-300) — BUCHI Mini Spray Dryer S-300 实验室喷雾干燥机<br>尺寸：0.620 × 0.640 × 1.052 m<br>控件：cylinder_clamp、collection_vessel</td>
    </tr>
    <tr>
      <td width="260" align="center"><img src="asset_previews/chemlab_buchi_speedextractore.png" width="240" alt="chemlab_buchi_speedextractore"></td>
      <td width="240"><b><code>chemlab_<wbr>buchi_<wbr>speedextractore</code></b><br>MBZUAI/ChemLab-Assets</td>
      <td>Pressurized solvent extractor (BUCHI SpeedExtractor E-916) — BUCHI SpeedExtractor E-916 六位四溶剂加压萃取仪<br>尺寸：0.670 × 0.500 × 0.725 m<br>控件：shield、heater_drawer、heater_lift、collection_rack</td>
    </tr>
    <tr>
      <td width="260" align="center"><img src="asset_previews/chemlab_camag_tlcscanner.png" width="240" alt="chemlab_camag_tlcscanner"></td>
      <td width="240"><b><code>chemlab_<wbr>camag_<wbr>tlcscanner</code></b><br>MBZUAI/ChemLab-Assets</td>
      <td>TLC scanner (densitometer) (CAMAG TLC Scanner 4) — CAMAG TLC Scanner 4 薄层色谱扫描仪<br>尺寸：0.590 × 0.650 × 0.367 m<br>控件：door、stage_carriage、stage</td>
    </tr>
    <tr>
      <td width="260" align="center"><img src="asset_previews/chemlab_carbolite_tf1_12_60_300.png" width="240" alt="chemlab_carbolite_tf1_12_60_300"></td>
      <td width="240"><b><code>chemlab_<wbr>carbolite_<wbr>tf1_<wbr>12_<wbr>60_<wbr>300</code></b><br>MBZUAI/ChemLab-Assets</td>
      <td>Tube furnace (controlled atmosphere) (Carbolite Gero TF1 12/60/300) — 管式气氛炉 Carbolite Gero TF1 12/60/300<br>尺寸：0.876 × 0.480 × 0.575 m<br>控件：work_tube、end_seal_left_parking_frame、end_seal_left、end_seal_right_parking_frame、end_seal_right</td>
    </tr>
    <tr>
      <td width="260" align="center"><img src="asset_previews/chemlab_cem_libertyblue.png" width="240" alt="chemlab_cem_libertyblue"></td>
      <td width="240"><b><code>chemlab_<wbr>cem_<wbr>libertyblue</code></b><br>MBZUAI/ChemLab-Assets</td>
      <td>Automated microwave peptide synthesizer (CEM Liberty Blue 2.0) — CEM Liberty Blue 2.0 自动固相多肽合成仪<br>尺寸：1.149 × 0.500 × 0.750 m<br>控件：reactor_clamp、reactor_cover</td>
    </tr>
    <tr>
      <td width="260" align="center"><img src="asset_previews/chemlab_ch_chi440c.png" width="240" alt="chemlab_ch_chi440c"></td>
      <td width="240"><b><code>chemlab_<wbr>ch_<wbr>chi440c</code></b><br>MBZUAI/ChemLab-Assets</td>
      <td>Electrochemical quartz crystal microbalance (CH Instruments CHI440C) — CH Instruments CHI440C 电化学石英晶体微天平<br>尺寸：0.600 × 0.310 × 0.125 m<br>控件：cell_lid</td>
    </tr>
    <tr>
      <td width="260" align="center"><img src="asset_previews/chemlab_ch_chi920d.png" width="240" alt="chemlab_ch_chi920d"></td>
      <td width="240"><b><code>chemlab_<wbr>ch_<wbr>chi920d</code></b><br>MBZUAI/ChemLab-Assets</td>
      <td>Scanning electrochemical microscope (CH Instruments CHI920D) — CH Instruments CHI920D 扫描电化学显微镜<br>尺寸：0.760 × 0.360 × 0.450 m<br>控件：stage_x、stage_y、stage_z</td>
    </tr>
    <tr>
      <td width="260" align="center"><img src="asset_previews/chemlab_cytiva_biacoret200.png" width="240" alt="chemlab_cytiva_biacoret200"></td>
      <td width="240"><b><code>chemlab_<wbr>cytiva_<wbr>biacoret200</code></b><br>MBZUAI/ChemLab-Assets</td>
      <td>Surface plasmon resonance system (Cytiva Biacore T200) — Biacore T200表面等离子共振生物传感器（处理单元）<br>尺寸：0.600 × 0.615 × 0.690 m<br>控件：chip_port_cover、left_pump_door、peristaltic_clamp_lever、right_pump_door、rack_tray_carriage 等 7 项</td>
    </tr>
    <tr>
      <td width="260" align="center"><img src="asset_previews/chemlab_cytiva_ktaoligosynt.png" width="240" alt="chemlab_cytiva_ktaoligosynt"></td>
      <td width="240"><b><code>chemlab_<wbr>cytiva_<wbr>ktaoligosynt</code></b><br>MBZUAI/ChemLab-Assets</td>
      <td>Oligonucleotide synthesizer (Cytiva ÄKTA oligosynt) — Cytiva ÄKTA oligosynt 寡核苷酸合成仪<br>尺寸：0.702 × 0.507 × 0.630 m<br>控件：column_valve、recirculation_valve、column_clamp</td>
    </tr>
    <tr>
      <td width="260" align="center"><img src="asset_previews/chemlab_cytiva_nanoassemblrignite.png" width="240" alt="chemlab_cytiva_nanoassemblrignite"></td>
      <td width="240"><b><code>chemlab_<wbr>cytiva_<wbr>nanoassemblrignite</code></b><br>MBZUAI/ChemLab-Assets</td>
      <td>Microfluidic nanoparticle formulation system (Cytiva / Precision NanoSystems NanoAssemblr Ignite) — NanoAssemblr Ignite NIN0001微流控制备仪<br>尺寸：0.381 × 0.353 × 0.380 m<br>控件：lid、paddle_left、paddle_center、paddle_right、rotating_block 等 9 项</td>
    </tr>
    <tr>
      <td width="260" align="center"><img src="asset_previews/chemlab_eco_ncld822.png" width="240" alt="chemlab_eco_ncld822"></td>
      <td width="240"><b><code>chemlab_<wbr>eco_<wbr>ncld822</code></b><br>MBZUAI/ChemLab-Assets</td>
      <td>Chemiluminescence NO/NOx analyzer (ECO PHYSICS nCLD 822 M) — ECO PHYSICS nCLD 822 M 化学发光氮氧化物分析仪<br>尺寸：0.495 × 0.564 × 0.133 m</td>
    </tr>
    <tr>
      <td width="260" align="center"><img src="asset_previews/chemlab_edinburgh_fls1000tcspc.png" width="240" alt="chemlab_edinburgh_fls1000tcspc"></td>
      <td width="240"><b><code>chemlab_<wbr>edinburgh_<wbr>fls1000tcspc</code></b><br>MBZUAI/ChemLab-Assets</td>
      <td>Time-resolved fluorescence (TCSPC) spectrometer (Edinburgh Instruments FLS1000) — Edinburgh Instruments FLS1000 TCSPC 时间分辨荧光寿命光谱仪<br>尺寸：1.526 × 0.786 × 0.547 m<br>控件：sample_cover、em_grating、slit_left、slit_right</td>
    </tr>
    <tr>
      <td width="260" align="center"><img src="asset_previews/chemlab_elementar_isoprimeprecision.png" width="240" alt="chemlab_elementar_isoprimeprecision"></td>
      <td width="240"><b><code>chemlab_<wbr>elementar_<wbr>isoprimeprecision</code></b><br>MBZUAI/ChemLab-Assets</td>
      <td>Stable isotope-ratio mass spectrometer (Elementar isoprime precisION) — 稳定同位素比质谱仪Elementar isoprime precisION（标准通用收集器阵列，集成centrION）<br>尺寸：0.595 × 0.461 × 0.650 m<br>控件：power_switch、hood</td>
    </tr>
    <tr>
      <td width="260" align="center"><img src="asset_previews/chemlab_elementar_varioel.png" width="240" alt="chemlab_elementar_varioel"></td>
      <td width="240"><b><code>chemlab_<wbr>elementar_<wbr>varioel</code></b><br>MBZUAI/ChemLab-Assets</td>
      <td>Organic elemental (CHNS) analyzer (Elementar vario EL cube) — Elementar vario EL cube 有机元素分析仪<br>尺寸：0.815 × 0.562 × 0.570 m<br>控件：autosampler_carousel、front_door、furnace_carriage、ball_valve、oxygen_valve</td>
    </tr>
    <tr>
      <td width="260" align="center"><img src="asset_previews/chemlab_elga_purelab_flex3.png" width="240" alt="chemlab_elga_purelab_flex3"></td>
      <td width="240"><b><code>chemlab_<wbr>elga_<wbr>purelab_<wbr>flex3</code></b><br>MBZUAI/ChemLab-Assets</td>
      <td>Lab ultrapure water system (ELGA LabWater PURELAB flex 3) — 实验室超纯水系统<br>尺寸：0.236 × 0.470 × 0.900 m<br>控件：arm</td>
    </tr>
    <tr>
      <td width="260" align="center"><img src="asset_previews/chemlab_elma_elmasonics60h.png" width="240" alt="chemlab_elma_elmasonics60h"></td>
      <td width="240"><b><code>chemlab_<wbr>elma_<wbr>elmasonics60h</code></b><br>MBZUAI/ChemLab-Assets</td>
      <td>Ultrasonic cleaning bath (Elma Elmasonic S60H) — Elma Elmasonic S60H原版超声清洗槽<br>尺寸：0.365 × 0.210 × 0.273 m<br>控件：knob_drain、cover</td>
    </tr>
    <tr>
      <td width="260" align="center"><img src="asset_previews/chemlab_eppendorf_5910ri.png" width="240" alt="chemlab_eppendorf_5910ri"></td>
      <td width="240"><b><code>chemlab_<wbr>eppendorf_<wbr>5910ri</code></b><br>MBZUAI/ChemLab-Assets</td>
      <td>Refrigerated multipurpose centrifuge (Eppendorf 5910 Ri) — CHEM-010 冷冻多用途离心机 Eppendorf 5910 Ri<br>尺寸：0.720 × 0.680 × 0.370 m<br>控件：lid、rotor</td>
    </tr>
    <tr>
      <td width="260" align="center"><img src="asset_previews/chemlab_eppendorf_cellxpertc170i.png" width="240" alt="chemlab_eppendorf_cellxpertc170i"></td>
      <td width="240"><b><code>chemlab_<wbr>eppendorf_<wbr>cellxpertc170i</code></b><br>MBZUAI/ChemLab-Assets</td>
      <td>CO₂ cell-culture incubator (Eppendorf CellXpert C170i) — Eppendorf CellXpert C170i CO2细胞培养箱（O2 1–20 %、湿度与水位选件）<br>尺寸：0.720 × 0.715 × 0.900 m<br>控件：water_surface、inner_door、inner_door_latch、outer_door、switch_mains</td>
    </tr>
    <tr>
      <td width="260" align="center"><img src="asset_previews/chemlab_eppendorf_cryocubef570n.png" width="240" alt="chemlab_eppendorf_cryocubef570n"></td>
      <td width="240"><b><code>chemlab_<wbr>eppendorf_<wbr>cryocubef570n</code></b><br>MBZUAI/ChemLab-Assets</td>
      <td>Ultra-low temperature freezer (Eppendorf CryoCube F570n) — 超低温冰箱Eppendorf CryoCube F570n（570 L，230 V，F571300031）<br>尺寸：1.141 × 1.009 × 1.950 m<br>控件：outer_door、lock_key、mute_key、auto_vent_button、door_handle 等 12 项</td>
    </tr>
    <tr>
      <td width="260" align="center"><img src="asset_previews/chemlab_esco_ac24s8.png" width="240" alt="chemlab_esco_ac24s8"></td>
      <td width="240"><b><code>chemlab_<wbr>esco_<wbr>ac24s8</code></b><br>MBZUAI/ChemLab-Assets</td>
      <td>Biological safety cabinet (Esco Lifesciences AC2-4S8-TU) — 生物安全柜Esco Airstream Plus AC2-4S8-TU（II级A2型，4 ft，不锈钢侧壁，UV-30A）<br>尺寸：1.340 × 0.823 × 1.400 m<br>控件：fan_button、lamp_button、socket_button、uv_button、up_button 等 9 项</td>
    </tr>
    <tr>
      <td width="260" align="center"><img src="asset_previews/chemlab_esco_efa5uduvw.png" width="240" alt="chemlab_esco_efa5uduvw"></td>
      <td width="240"><b><code>chemlab_<wbr>esco_<wbr>efa5uduvw</code></b><br>MBZUAI/ChemLab-Assets</td>
      <td>Chemical fume hood (Esco Lifesciences Frontier Acela EFA-5UDUVW-9) — 台式化学通风柜Esco Frontier Acela EFA-5UDUVW-9（1.5 m美国版，选配Sentinel XL风速监视器）<br>尺寸：1.602 × 0.910 × 1.521 m<br>控件：sash、knob_water、knob_gas、light_switch、fan_switch 等 11 项</td>
    </tr>
    <tr>
      <td width="260" align="center"><img src="asset_previews/chemlab_evident_bx53p.png" width="240" alt="chemlab_evident_bx53p"></td>
      <td width="240"><b><code>chemlab_<wbr>evident_<wbr>bx53p</code></b><br>MBZUAI/ChemLab-Assets</td>
      <td>Polarizing microscope (Evident / Olympus BX53-P) — Evident / Olympus BX53-P偏光显微镜（锥光/正交配置：U-CPA勃氏镜、U-AN360P检偏镜、U-POC-2偏光聚光镜、U-SRP旋转台、四孔物镜转盘、倾斜三目筒）<br>尺寸：0.282 × 0.512 × 0.534 m<br>控件：knob_light、switch_power、stage_carrier、knob_coarse_focus、polarizer_ring 等 14 项</td>
    </tr>
    <tr>
      <td width="260" align="center"><img src="asset_previews/chemlab_freeman_ft4powder.png" width="240" alt="chemlab_freeman_ft4powder"></td>
      <td width="240"><b><code>chemlab_<wbr>freeman_<wbr>ft4powder</code></b><br>MBZUAI/ChemLab-Assets</td>
      <td>Powder rheometer (Freeman Technology / Micromeritics FT4 Powder Rheometer) — Freeman Technology / Micromeritics FT4 Powder Rheometer 粉体流动性流变仪<br>尺寸：0.480 × 0.306 × 0.760 m<br>控件：drive_head、spindle、clamp_left、clamp_right、safety_door 等 6 项</td>
    </tr>
    <tr>
      <td width="260" align="center"><img src="asset_previews/chemlab_frontier_egapy.png" width="240" alt="chemlab_frontier_egapy"></td>
      <td width="240"><b><code>chemlab_<wbr>frontier_<wbr>egapy</code></b><br>MBZUAI/ChemLab-Assets</td>
      <td>Multi-shot pyrolyzer (GC inlet) (Frontier Laboratories EGA/PY-3030D) — Frontier EGA/PY-3030D 热裂解进样器<br>尺寸：0.336 × 0.346 × 0.394 m<br>控件：power_switch、protective_guard、sampler、cup_drop</td>
    </tr>
    <tr>
      <td width="260" align="center"><img src="asset_previews/chemlab_fujifilm_dmp2850.png" width="240" alt="chemlab_fujifilm_dmp2850"></td>
      <td width="240"><b><code>chemlab_<wbr>fujifilm_<wbr>dmp2850</code></b><br>MBZUAI/ChemLab-Assets</td>
      <td>Materials inkjet printer (FUJIFILM Dimatix DMP-2850) — FUJIFILM Dimatix DMP-2850 S（SAMBA 12喷嘴）<br>尺寸：0.673 × 0.592 × 0.419 m<br>控件：head_carriage、head_lift、cartridge、platen</td>
    </tr>
    <tr>
      <td width="260" align="center"><img src="asset_previews/chemlab_gamry_reference620.png" width="240" alt="chemlab_gamry_reference620"></td>
      <td width="240"><b><code>chemlab_<wbr>gamry_<wbr>reference620</code></b><br>MBZUAI/ChemLab-Assets</td>
      <td>Potentiostat / electrochemical workstation (Gamry Reference 620) — Gamry Reference 620 电化学工作站<br>尺寸：0.090 × 0.274 × 0.190 m</td>
    </tr>
    <tr>
      <td width="260" align="center"><img src="asset_previews/chemlab_gas_flavourspec25gc.png" width="240" alt="chemlab_gas_flavourspec25gc"></td>
      <td width="240"><b><code>chemlab_<wbr>gas_<wbr>flavourspec25gc</code></b><br>MBZUAI/ChemLab-Assets</td>
      <td>GC–ion mobility spectrometer (G.A.S. FlavourSpec25 GC-IMS) — G.A.S. FlavourSpec25 GC-IMS 离子迁移谱正交分离系统<br>尺寸：1.010 × 0.800 × 0.790 m<br>控件：service_cover、gantry_x、gantry_y、syringe_z</td>
    </tr>
    <tr>
      <td width="260" align="center"><img src="asset_previews/chemlab_genevac_mivac2.png" width="240" alt="chemlab_genevac_mivac2"></td>
      <td width="240"><b><code>chemlab_<wbr>genevac_<wbr>mivac2</code></b><br>MBZUAI/ChemLab-Assets</td>
      <td>Centrifugal vacuum concentrator (Genevac / SP Industries miVac 2 Duo) — Genevac miVac 2 Duo离心真空浓缩仪 Rev00101/25<br>尺寸：0.360 × 0.457 × 0.300 m<br>控件：lid、rotor、basket_left、basket_right</td>
    </tr>
    <tr>
      <td width="260" align="center"><img src="asset_previews/chemlab_gilson_cpc250.png" width="240" alt="chemlab_gilson_cpc250"></td>
      <td width="240"><b><code>chemlab_<wbr>gilson_<wbr>cpc250</code></b><br>MBZUAI/ChemLab-Assets</td>
      <td>Centrifugal partition chromatograph (Gilson CPC 250) — Gilson CPC250与PLC2050液液分配纯化系统<br>尺寸：1.390 × 0.594 × 0.660 m<br>控件：rotor、collector_x、collector_y</td>
    </tr>
    <tr>
      <td width="260" align="center"><img src="asset_previews/chemlab_glatt_miniglatt.png" width="240" alt="chemlab_glatt_miniglatt"></td>
      <td width="240"><b><code>chemlab_<wbr>glatt_<wbr>miniglatt</code></b><br>MBZUAI/ChemLab-Assets</td>
      <td>Fluid-bed granulator / coater (Glatt Mini-Glatt) — Glatt Mini-Glatt2012流化床制粒包衣仪<br>尺寸：0.706 × 0.759 × 0.840 m<br>控件：air_dial、spray_dial、mains_switch、process_cup、clamp_bottom 等 9 项</td>
    </tr>
    <tr>
      <td width="260" align="center"><img src="asset_previews/chemlab_hach_dr6000.png" width="240" alt="chemlab_hach_dr6000"></td>
      <td width="240"><b><code>chemlab_<wbr>hach_<wbr>dr6000</code></b><br>MBZUAI/ChemLab-Assets</td>
      <td>UV-Vis spectrophotometer (Hach DR6000) — Hach DR6000 紫外可见分光光度计<br>尺寸：0.500 × 0.460 × 0.215 m<br>控件：lid_hinge</td>
    </tr>
    <tr>
      <td width="260" align="center"><img src="asset_previews/chemlab_hach_tl2300epa.png" width="240" alt="chemlab_hach_tl2300epa"></td>
      <td width="240"><b><code>chemlab_<wbr>hach_<wbr>tl2300epa</code></b><br>MBZUAI/ChemLab-Assets</td>
      <td>Benchtop turbidimeter (Hach TL2300 EPA) — Hach TL2300 EPA钨灯台式浊度仪<br>尺寸：0.396 × 0.309 × 0.153 m<br>控件：lid</td>
    </tr>
    <tr>
      <td width="260" align="center"><img src="asset_previews/chemlab_hepatochem_photoredoxbox.png" width="240" alt="chemlab_hepatochem_photoredoxbox"></td>
      <td width="240"><b><code>chemlab_<wbr>hepatochem_<wbr>photoredoxbox</code></b><br>MBZUAI/ChemLab-Assets</td>
      <td>Photochemical reactor (HepatoChem PhotoRedOx Box UV-Vis) — HepatoChem PhotoRedOx Box UV-Vis HCK1022-01-001受控光反应器<br>尺寸：0.356 × 0.356 × 0.305 m<br>控件：lid</td>
    </tr>
    <tr>
      <td width="260" align="center"><img src="asset_previews/chemlab_hot_tps2500.png" width="240" alt="chemlab_hot_tps2500"></td>
      <td width="240"><b><code>chemlab_<wbr>hot_<wbr>tps2500</code></b><br>MBZUAI/ChemLab-Assets</td>
      <td>Transient plane source thermal-conductivity analyzer (Hot Disk TPS 2500 S) — Hot Disk TPS 2500 S 瞬态平面热源导热仪<br>尺寸：0.698 × 0.566 × 0.325 m<br>控件：power_switch、clamp_head、hood</td>
    </tr>
    <tr>
      <td width="260" align="center"><img src="asset_previews/chemlab_ika_c6000.png" width="240" alt="chemlab_ika_c6000"></td>
      <td width="240"><b><code>chemlab_<wbr>ika_<wbr>c6000</code></b><br>MBZUAI/ChemLab-Assets</td>
      <td>Oxygen bomb calorimeter (IKA C 6000 isoperibol) — IKA C 6000 isoperibol 氧弹量热仪（Package 2/12：C 6000主机+C 6012耐卤素氧弹）<br>尺寸：0.505 × 0.477 × 0.425 m<br>控件：mains_switch、cover_shell、stirrer_shaft</td>
    </tr>
    <tr>
      <td width="260" align="center"><img src="asset_previews/chemlab_ika_electrasyn2.png" width="240" alt="chemlab_ika_electrasyn2"></td>
      <td width="240"><b><code>chemlab_<wbr>ika_<wbr>electrasyn2</code></b><br>MBZUAI/ChemLab-Assets</td>
      <td>Electro-organic synthesis system (IKA ElectraSyn 2.0) — IKA ElectraSyn 2.0 Package电有机合成仪<br>尺寸：0.130 × 0.251 × 0.150 m<br>控件：electrode_cap</td>
    </tr>
    <tr>
      <td width="260" align="center"><img src="asset_previews/chemlab_ika_ks4000.png" width="240" alt="chemlab_ika_ks4000"></td>
      <td width="240"><b><code>chemlab_<wbr>ika_<wbr>ks4000</code></b><br>MBZUAI/ChemLab-Assets</td>
      <td>Incubated orbital shaker (IKA KS 4000 i control) — IKA KS 4000 i control恒温轨道摇床<br>尺寸：0.580 × 0.750 × 0.520 m<br>控件：orbit_x、platform、hood</td>
    </tr>
    <tr>
      <td width="260" align="center"><img src="asset_previews/chemlab_ika_plate_rctdigital.png" width="240" alt="chemlab_ika_plate_rctdigital"></td>
      <td width="240"><b><code>chemlab_<wbr>ika_<wbr>plate_<wbr>rctdigital</code></b><br>MBZUAI/ChemLab-Assets</td>
      <td>Magnetic hotplate stirrer (IKA Plate RCT digital) — 磁力加热搅拌器IKA Plate (RCT digital)（25004601，附PT1000）<br>尺寸：0.160 × 0.270 × 0.085 m<br>控件：temp_push_key、knob_temperature、speed_push_key、knob_speed、menu_key 等 8 项</td>
    </tr>
    <tr>
      <td width="260" align="center"><img src="asset_previews/chemlab_ika_rv10_digital_v.png" width="240" alt="chemlab_ika_rv10_digital_v"></td>
      <td width="240"><b><code>chemlab_<wbr>ika_<wbr>rv10_<wbr>digital_<wbr>v</code></b><br>MBZUAI/ChemLab-Assets</td>
      <td>Rotary evaporator (IKA RV 10 digital V) — IKA RV 10 digital V 旋转蒸发仪<br>尺寸：0.500 × 0.440 × 0.682 m<br>控件：lift、rotation</td>
    </tr>
    <tr>
      <td width="260" align="center"><img src="asset_previews/chemlab_ika_t25.png" width="240" alt="chemlab_ika_t25"></td>
      <td width="240"><b><code>chemlab_<wbr>ika_<wbr>t25</code></b><br>MBZUAI/ChemLab-Assets</td>
      <td>Rotor–stator disperser (IKA T 25 digital ULTRA-TURRAX) — IKA T25digital转子定子分散机<br>尺寸：0.320 × 0.300 × 0.628 m<br>控件：drive、rotor</td>
    </tr>
    <tr>
      <td width="260" align="center"><img src="asset_previews/chemlab_inert_purelab_he_2gb.png" width="240" alt="chemlab_inert_purelab_he_2gb"></td>
      <td width="240"><b><code>chemlab_<wbr>inert_<wbr>purelab_<wbr>he_<wbr>2gb</code></b><br>MBZUAI/ChemLab-Assets</td>
      <td>Inert-atmosphere glovebox (Inert PureLab HE 2GB) — Inert PureLab HE 2GB 惰性气氛手套箱<br>尺寸：2.000 × 1.067 × 1.921 m<br>控件：inner_door、outer_door</td>
    </tr>
    <tr>
      <td width="260" align="center"><img src="asset_previews/chemlab_inert_puresolvmd.png" width="240" alt="chemlab_inert_puresolvmd"></td>
      <td width="240"><b><code>chemlab_<wbr>inert_<wbr>puresolvmd</code></b><br>MBZUAI/ChemLab-Assets</td>
      <td>Solvent purification system (Inert PureSolv MD 7) — 溶剂纯化系统Inert PureSolv MD 7（7路溶剂，双柱，17 L储罐）<br>尺寸：1.610 × 0.836 × 1.946 m<br>控件：cabinet_door_left、cabinet_door_right、valve_lever_1、station_gauge_needle_1、needle_valve_1 等 27 项</td>
    </tr>
    <tr>
      <td width="260" align="center"><img src="asset_previews/chemlab_inficon_ul1000fab.png" width="240" alt="chemlab_inficon_ul1000fab"></td>
      <td width="240"><b><code>chemlab_<wbr>inficon_<wbr>ul1000fab</code></b><br>MBZUAI/ChemLab-Assets</td>
      <td>Helium leak detector (INFICON UL1000 Fab) — 氦质谱检漏仪INFICON UL1000 Fab（移动式，干式涡旋泵，230 V 50 Hz）<br>尺寸：1.068 × 0.525 × 0.850 m<br>控件：mains_switch、display_panel、start_key、stop_key、zero_key 等 6 项</td>
    </tr>
    <tr>
      <td width="260" align="center"><img src="asset_previews/chemlab_ja_alphase.png" width="240" alt="chemlab_ja_alphase"></td>
      <td width="240"><b><code>chemlab_<wbr>ja_<wbr>alphase</code></b><br>MBZUAI/ChemLab-Assets</td>
      <td>Spectroscopic ellipsometer (J.A. Woollam alpha-SE) — J.A. Woollam alpha-SE光谱椭偏仪（2015规格：旋转补偿器+CCD，380–900 nm 180个波长，入射角65/70/75°与90°直通，手动换角，电动Z对准，真空吸盘，选配液池；含操作电脑）<br>尺寸：1.230 × 0.485 × 0.434 m<br>控件：button_power、sample_stage、source_arm、detector_arm、switch_vacuum</td>
    </tr>
    <tr>
      <td width="260" align="center"><img src="asset_previews/chemlab_jasco_cpl300.png" width="240" alt="chemlab_jasco_cpl300"></td>
      <td width="240"><b><code>chemlab_<wbr>jasco_<wbr>cpl300</code></b><br>MBZUAI/ChemLab-Assets</td>
      <td>Circularly polarized luminescence spectrometer (JASCO CPL-300) — JASCO CPL-300 圆偏振发光光谱仪<br>尺寸：2.400 × 0.700 × 1.000 m<br>控件：sample_cover、excitation_prism_carrier、emission_prism_carrier、excitation_shutter、emission_shutter</td>
    </tr>
    <tr>
      <td width="260" align="center"><img src="asset_previews/chemlab_jasco_fp8350.png" width="240" alt="chemlab_jasco_fp8350"></td>
      <td width="240"><b><code>chemlab_<wbr>jasco_<wbr>fp8350</code></b><br>MBZUAI/ChemLab-Assets</td>
      <td>Spectrofluorometer (JASCO FP-8350) — JASCO FP-8350 荧光分光光度计<br>尺寸：0.840 × 0.566 × 0.270 m<br>控件：sample_lid、shutter</td>
    </tr>
    <tr>
      <td width="260" align="center"><img src="asset_previews/chemlab_jasco_ftir4700.png" width="240" alt="chemlab_jasco_ftir4700"></td>
      <td width="240"><b><code>chemlab_<wbr>jasco_<wbr>ftir4700</code></b><br>MBZUAI/ChemLab-Assets</td>
      <td>FT-IR spectrometer (JASCO FT/IR-4700) — JASCO FT/IR-4700 傅里叶变换红外光谱仪<br>尺寸：0.460 × 0.645 × 0.290 m<br>控件：joint_sample_lid</td>
    </tr>
    <tr>
      <td width="260" align="center"><img src="asset_previews/chemlab_jasco_fvs6000.png" width="240" alt="chemlab_jasco_fvs6000"></td>
      <td width="240"><b><code>chemlab_<wbr>jasco_<wbr>fvs6000</code></b><br>MBZUAI/ChemLab-Assets</td>
      <td>Vibrational circular dichroism spectrometer (JASCO FVS-6000) — JASCO FVS-6000 振动圆二色光谱仪<br>尺寸：0.945 × 0.691 × 0.425 m<br>控件：sample_cover、sample_stage、interferometer_mirror、filter_wheel</td>
    </tr>
    <tr>
      <td width="260" align="center"><img src="asset_previews/chemlab_jasco_j1500.png" width="240" alt="chemlab_jasco_j1500"></td>
      <td width="240"><b><code>chemlab_<wbr>jasco_<wbr>j1500</code></b><br>MBZUAI/ChemLab-Assets</td>
      <td>Circular dichroism spectrometer (JASCO J-1500) — JASCO J-1500 150W标准PMT电子圆二色光谱仪<br>尺寸：1.055 × 0.665 × 0.390 m<br>控件：sample_lid、shutter</td>
    </tr>
    <tr>
      <td width="260" align="center"><img src="asset_previews/chemlab_jasco_nrs5500.png" width="240" alt="chemlab_jasco_nrs5500"></td>
      <td width="240"><b><code>chemlab_<wbr>jasco_<wbr>nrs5500</code></b><br>MBZUAI/ChemLab-Assets</td>
      <td>Raman microscope (JASCO NRS-5500) — JASCO NRS-5500 显微拉曼光谱仪<br>尺寸：1.150 × 0.890 × 0.670 m<br>控件：sample_door、stage_x、stage_y、stage_z</td>
    </tr>
    <tr>
      <td width="260" align="center"><img src="asset_previews/chemlab_jasco_p4200.png" width="240" alt="chemlab_jasco_p4200"></td>
      <td width="240"><b><code>chemlab_<wbr>jasco_<wbr>p4200</code></b><br>MBZUAI/ChemLab-Assets</td>
      <td>Digital polarimeter (JASCO P-4200) — JASCO P-4200 数字旋光仪<br>尺寸：0.550 × 0.358 × 0.210 m<br>控件：sample_lid、analyzer</td>
    </tr>
    <tr>
      <td width="260" align="center"><img src="asset_previews/chemlab_jena_contraa800.png" width="240" alt="chemlab_jena_contraa800"></td>
      <td width="240"><b><code>chemlab_<wbr>jena_<wbr>contraa800</code></b><br>MBZUAI/ChemLab-Assets</td>
      <td>Atomic absorption spectrometer (Analytik Jena contrAA 800 D) — Analytik Jena contrAA 800 D 原子吸收光谱仪<br>尺寸：1.116 × 0.983 × 0.625 m<br>控件：lamp_door、sample_door、atomizer_swivel、furnace_jaw、burner_lift 等 9 项</td>
    </tr>
    <tr>
      <td width="260" align="center"><img src="asset_previews/chemlab_jena_multix.png" width="240" alt="chemlab_jena_multix"></td>
      <td width="240"><b><code>chemlab_<wbr>jena_<wbr>multix</code></b><br>MBZUAI/ChemLab-Assets</td>
      <td>Total organic halogen (AOX/TOX) analyzer (Analytik Jena multi X 2500) — Analytik Jena multi X 2500 总有机卤素分析仪<br>尺寸：1.400 × 0.550 × 0.671 m<br>控件：base_door_left、base_door_right、cl_door、furnace_tilt、abd_carriage 等 6 项</td>
    </tr>
    <tr>
      <td width="260" align="center"><img src="asset_previews/chemlab_jeol_jem1400flash.png" width="240" alt="chemlab_jeol_jem1400flash"></td>
      <td width="240"><b><code>chemlab_<wbr>jeol_<wbr>jem1400flash</code></b><br>MBZUAI/ChemLab-Assets</td>
      <td>Transmission electron microscope (JEOL JEM-1400Flash) — JEOL JEM-1400Flash HR 透射电子显微镜（120kV钨灯丝、HR极靴、Matataki Flash sCMOS相机，含电源柜、后控制台与机械泵）<br>尺寸：2.625 × 2.264 × 2.492 m<br>控件：viewing_screen、specimen_holder、holder_tilt、airlock_lever、cl_aperture_lever 等 36 项</td>
    </tr>
    <tr>
      <td width="260" align="center"><img src="asset_previews/chemlab_jeol_jsmit200.png" width="240" alt="chemlab_jeol_jsmit200"></td>
      <td width="240"><b><code>chemlab_<wbr>jeol_<wbr>jsmit200</code></b><br>MBZUAI/ChemLab-Assets</td>
      <td>Scanning electron microscope (JEOL JSM-IT200 LA) — JEOL JSM-IT200 LA 扫描电子显微镜（InTouchScope，集成JED-2300 EDS，含机械泵与选配操作台）<br>尺寸：1.537 × 1.163 × 1.480 m<br>控件：button_vent、button_evac、button_lv、key_main_power、chamber_door 等 12 项</td>
    </tr>
    <tr>
      <td width="260" align="center"><img src="asset_previews/chemlab_julabo_corio_cd200f.png" width="240" alt="chemlab_julabo_corio_cd200f"></td>
      <td width="240"><b><code>chemlab_<wbr>julabo_<wbr>corio_<wbr>cd200f</code></b><br>MBZUAI/ChemLab-Assets</td>
      <td>Heating/refrigerated circulator (JULABO CORIO CD-200F) — JULABO CORIO CD-200F 9012701.N1.03 加热制冷循环浴<br>尺寸：0.230 × 0.390 × 0.650 m<br>控件：bath_lid</td>
    </tr>
    <tr>
      <td width="260" align="center"><img src="asset_previews/chemlab_keyence_vkx3000.png" width="240" alt="chemlab_keyence_vkx3000"></td>
      <td width="240"><b><code>chemlab_<wbr>keyence_<wbr>vkx3000</code></b><br>MBZUAI/ChemLab-Assets</td>
      <td>3D laser-scanning profilometer microscope (KEYENCE VK-X3000 / VK-X3100) — KEYENCE VK-X3000三维光学表面轮廓显微镜（VK-X3000控制器、VK-X3100测量头、VK-D3电动底座，含显示器与电脑工作站）<br>尺寸：1.386 × 0.538 × 0.471 m<br>控件：focus_knob、stage_lift、stage_y、stage_x、z_stage 等 7 项</td>
    </tr>
    <tr>
      <td width="260" align="center"><img src="asset_previews/chemlab_knauer_k7400s.png" width="240" alt="chemlab_knauer_k7400s"></td>
      <td width="240"><b><code>chemlab_<wbr>knauer_<wbr>k7400s</code></b><br>MBZUAI/ChemLab-Assets</td>
      <td>Freezing-point osmometer (KNAUER K-7400S) — KNAUER K-7400S 冰点渗透压仪<br>尺寸：0.161 × 0.343 × 0.228 m<br>控件：head_slide、measuring_head</td>
    </tr>
    <tr>
      <td width="260" align="center"><img src="asset_previews/chemlab_kratos_axissupra.png" width="240" alt="chemlab_kratos_axissupra"></td>
      <td width="240"><b><code>chemlab_<wbr>kratos_<wbr>axissupra</code></b><br>MBZUAI/ChemLab-Assets</td>
      <td>X-ray photoelectron spectrometer (Kratos / Shimadzu AXIS Supra+) — Kratos / Shimadzu AXIS Supra+ 成像X射线光电子能谱仪（单色Al Kα、半球+球面镜分析器、DLD、电子中和器、Minibeam 4离子枪、Flexi-lock 3架仓、五轴样品台，含冷水机与ESCApe工作站）<br>尺寸：2.770 × 2.064 × 1.970 m<br>控件：stage_x、stage_y、stage_z、stage_tilt、stage_azimuth 等 10 项</td>
    </tr>
    <tr>
      <td width="260" align="center"><img src="asset_previews/chemlab_laboao_cvdltf12p50.png" width="240" alt="chemlab_laboao_cvdltf12p50"></td>
      <td width="240"><b><code>chemlab_<wbr>laboao_<wbr>cvdltf12p50</code></b><br>MBZUAI/ChemLab-Assets</td>
      <td>Chemical vapour deposition system (LABOAO CVD-LTF12P50) — LABOAO CVD-LTF12P50单温区化学气相沉积系统<br>尺寸：1.907 × 0.620 × 1.378 m<br>控件：gas_valve_0、gas_valve_1、gas_valve_2、mains_switch、furnace_lid 等 10 项</td>
    </tr>
    <tr>
      <td width="260" align="center"><img src="asset_previews/chemlab_lakeshore_8604vsm.png" width="240" alt="chemlab_lakeshore_8604vsm"></td>
      <td width="240"><b><code>chemlab_<wbr>lakeshore_<wbr>8604vsm</code></b><br>MBZUAI/ChemLab-Assets</td>
      <td>Vibrating sample magnetometer (Lake Shore Cryotronics 8604 VSM) — Lake Shore 8604 振动样品磁强计<br>尺寸：2.175 × 1.040 × 1.600 m<br>控件：storage_drawer、power_switch、head_lift、sample_rotor、vibration_carriage</td>
    </tr>
    <tr>
      <td width="260" align="center"><img src="asset_previews/chemlab_lakeshore_measurereadym91.png" width="240" alt="chemlab_lakeshore_measurereadym91"></td>
      <td width="240"><b><code>chemlab_<wbr>lakeshore_<wbr>measurereadym91</code></b><br>MBZUAI/ChemLab-Assets</td>
      <td>Hall-effect measurement system (Lake Shore Cryotronics MeasureReady M91 FastHall) — Lake Shore MeasureReady M91 FastHall 霍尔测量控制器<br>尺寸：0.343 × 0.369 × 0.087 m<br>控件：controller、power_button、contact_carriage</td>
    </tr>
    <tr>
      <td width="260" align="center"><img src="asset_previews/chemlab_leco_onh836.png" width="240" alt="chemlab_leco_onh836"></td>
      <td width="240"><b><code>chemlab_<wbr>leco_<wbr>onh836</code></b><br>MBZUAI/ChemLab-Assets</td>
      <td>Inert-gas fusion O/N/H analyzer (LECO ONH836) — LECO ONH836 惰气熔融氧氮氢分析仪<br>尺寸：0.710 × 0.760 × 0.915 m<br>控件：lower_electrode、loading_slide、drop_gate、load_head_cover</td>
    </tr>
    <tr>
      <td width="260" align="center"><img src="asset_previews/chemlab_linari_rtadvanced.png" width="240" alt="chemlab_linari_rtadvanced"></td>
      <td width="240"><b><code>chemlab_<wbr>linari_<wbr>rtadvanced</code></b><br>MBZUAI/ChemLab-Assets</td>
      <td>Electrospinning system (Linari Nanotech RT Advanced) — Linari Nanotech RT Advanced静电纺丝系统<br>尺寸：1.050 × 1.035 × 2.200 m<br>控件：front_door、collector、needle_group_0、plunger_0、plunger_1 等 12 项</td>
    </tr>
    <tr>
      <td width="260" align="center"><img src="asset_previews/chemlab_linseis_lsr3.png" width="240" alt="chemlab_linseis_lsr3"></td>
      <td width="240"><b><code>chemlab_<wbr>linseis_<wbr>lsr3</code></b><br>MBZUAI/ChemLab-Assets</td>
      <td>Thermoelectric (Seebeck) tester (Linseis LSR-3) — Linseis LSR-3 红外炉800°C热电性能测试仪<br>尺寸：0.720 × 0.428 × 0.530 m<br>控件：furnace、sample_electrode_cold、power_switch</td>
    </tr>
    <tr>
      <td width="260" align="center"><img src="asset_previews/chemlab_magritek_spinsolve80.png" width="240" alt="chemlab_magritek_spinsolve80"></td>
      <td width="240"><b><code>chemlab_<wbr>magritek_<wbr>spinsolve80</code></b><br>MBZUAI/ChemLab-Assets</td>
      <td>Benchtop NMR spectrometer (Magritek Spinsolve 80 Carbon) — 核磁共振结构光谱仪 — Magritek Spinsolve 80 Carbon<br>尺寸：0.581 × 0.401 × 0.675 m<br>控件：sample_tube</td>
    </tr>
    <tr>
      <td width="260" align="center"><img src="asset_previews/chemlab_malvern_leneo.png" width="240" alt="chemlab_malvern_leneo"></td>
      <td width="240"><b><code>chemlab_<wbr>malvern_<wbr>leneo</code></b><br>MBZUAI/ChemLab-Assets</td>
      <td>Automated fusion bead maker (Malvern Panalytical / Claisse LeNeo) — Malvern Panalytical Claisse LeNeo自动熔融制样仪<br>尺寸：0.556 × 0.574 × 0.520 m<br>控件：pour_axis、rocker、door</td>
    </tr>
    <tr>
      <td width="260" align="center"><img src="asset_previews/chemlab_malvern_microcalpeaq.png" width="240" alt="chemlab_malvern_microcalpeaq"></td>
      <td width="240"><b><code>chemlab_<wbr>malvern_<wbr>microcalpeaq</code></b><br>MBZUAI/ChemLab-Assets</td>
      <td>Isothermal titration calorimeter (Malvern Panalytical MicroCal PEAQ-ITC) — MicroCal PEAQ-ITC等温滴定量热仪（标准型，含洗涤模块）<br>尺寸：0.430 × 0.377 × 0.369 m<br>控件：wash_power_switch、pipette_carriage、pipette_arm、plunger_rod、power_switch</td>
    </tr>
    <tr>
      <td width="260" align="center"><img src="asset_previews/chemlab_markes_unityxr.png" width="240" alt="chemlab_markes_unityxr"></td>
      <td width="240"><b><code>chemlab_<wbr>markes_<wbr>unityxr</code></b><br>MBZUAI/ChemLab-Assets</td>
      <td>Thermal desorber (Markes International UNITY-xr) — Markes UNITY-xr 热脱附进样器<br>尺寸：0.160 × 0.540 × 0.460 m<br>控件：top_lid、rear_cover、valve_guard、sample_lever、recollect_lever 等 6 项</td>
    </tr>
    <tr>
      <td width="260" align="center"><img src="asset_previews/chemlab_metrohm_899.png" width="240" alt="chemlab_metrohm_899"></td>
      <td width="240"><b><code>chemlab_<wbr>metrohm_<wbr>899</code></b><br>MBZUAI/ChemLab-Assets</td>
      <td>Karl Fischer coulometer (Metrohm 899 Coulometer) — CHEM-102 卡尔费休水分滴定仪 · Metrohm 899 Coulometer<br>尺寸：0.144 × 0.289 × 0.337 m<br>控件：cell、generator、indicator</td>
    </tr>
    <tr>
      <td width="260" align="center"><img src="asset_previews/chemlab_metrohm_909uv.png" width="240" alt="chemlab_metrohm_909uv"></td>
      <td width="240"><b><code>chemlab_<wbr>metrohm_<wbr>909uv</code></b><br>MBZUAI/ChemLab-Assets</td>
      <td>UV digester (Metrohm 909 UV Digester) — Metrohm909UV紫外消解仪<br>尺寸：0.330 × 0.316 × 0.500 m<br>控件：shield</td>
    </tr>
    <tr>
      <td width="260" align="center"><img src="asset_previews/chemlab_metrohm_914.png" width="240" alt="chemlab_metrohm_914"></td>
      <td width="240"><b><code>chemlab_<wbr>metrohm_<wbr>914</code></b><br>MBZUAI/ChemLab-Assets</td>
      <td>pH / DO / conductivity meter (Metrohm 914 pH/DO/Conductometer) — CHEM-005 多参数电化学水质测定仪 — Metrohm 914 pH/DO/Conductometer<br>尺寸：0.206 × 0.208 × 0.055 m<br>控件：key_onoff、key_cal、key_back</td>
    </tr>
    <tr>
      <td width="260" align="center"><img src="asset_previews/chemlab_metrohm_omnis.png" width="240" alt="chemlab_metrohm_omnis"></td>
      <td width="240"><b><code>chemlab_<wbr>metrohm_<wbr>omnis</code></b><br>MBZUAI/ChemLab-Assets</td>
      <td>Automatic potentiometric titrator (Metrohm OMNIS Professional Titrator) — Metrohm OMNIS Professional Titrator 2.1001.0320 自动电位滴定仪<br>尺寸：0.142 × 0.400 × 0.358 m<br>控件：stir_bar、piston_proxy</td>
    </tr>
    <tr>
      <td width="260" align="center"><img src="asset_previews/chemlab_micromeritics_autochemiii.png" width="240" alt="chemlab_micromeritics_autochemiii"></td>
      <td width="240"><b><code>chemlab_<wbr>micromeritics_<wbr>autochemiii</code></b><br>MBZUAI/ChemLab-Assets</td>
      <td>Temperature-programmed chemisorption analyzer (Micromeritics AutoChem III) — Micromeritics AutoChem III 程序升温化学吸附仪<br>尺寸：0.610 × 0.640 × 0.640 m<br>控件：service_cover、front_cover、power_switch、furnace_door、sample_tube 等 6 项</td>
    </tr>
    <tr>
      <td width="260" align="center"><img src="asset_previews/chemlab_microtrac_turbiscanlab.png" width="240" alt="chemlab_microtrac_turbiscanlab"></td>
      <td width="240"><b><code>chemlab_<wbr>microtrac_<wbr>turbiscanlab</code></b><br>MBZUAI/ChemLab-Assets</td>
      <td>Dispersion stability analyzer (Microtrac TURBISCAN LAB) — Microtrac TURBISCAN LAB 分散体系稳定性分析仪<br>尺寸：0.260 × 0.280 × 0.250 m<br>控件：sample_cell、lid、scan_head、service_cover、power_switch</td>
    </tr>
    <tr>
      <td width="260" align="center"><img src="asset_previews/chemlab_miele_plw6111.png" width="240" alt="chemlab_miele_plw6111"></td>
      <td width="240"><b><code>chemlab_<wbr>miele_<wbr>plw6111</code></b><br>MBZUAI/ChemLab-Assets</td>
      <td>Laboratory glassware washer (Miele PLW 6111) — Miele PLW 6111 DP SC CL H14 10958380 实验室玻璃器皿清洗机<br>尺寸：0.650 × 0.744 × 1.870 m<br>控件：door、basket_lower、basket_middle、basket_upper、power_switch</td>
    </tr>
    <tr>
      <td width="260" align="center"><img src="asset_previews/chemlab_milestone_dma80.png" width="240" alt="chemlab_milestone_dma80"></td>
      <td width="240"><b><code>chemlab_<wbr>milestone_<wbr>dma80</code></b><br>MBZUAI/ChemLab-Assets</td>
      <td>Direct mercury analyzer (Milestone DMA-80 evo) — Milestone DMA-80 evo DoubleBeam 直接测汞仪<br>尺寸：1.100 × 0.420 × 0.300 m<br>控件：main_cover、power_rocker、dust_cover、carousel、transfer_lift 等 6 项</td>
    </tr>
    <tr>
      <td width="260" align="center"><img src="asset_previews/chemlab_mt_hx204.png" width="240" alt="chemlab_mt_hx204"></td>
      <td width="240"><b><code>chemlab_<wbr>mt_<wbr>hx204</code></b><br>MBZUAI/ChemLab-Assets</td>
      <td>Halogen moisture analyzer (METTLER TOLEDO HX204) — METTLER TOLEDO HX204 卤素水分测定仪<br>尺寸：0.231 × 0.597 × 0.144 m<br>控件：lid</td>
    </tr>
    <tr>
      <td width="260" align="center"><img src="asset_previews/chemlab_mt_mp70.png" width="240" alt="chemlab_mt_mp70"></td>
      <td width="240"><b><code>chemlab_<wbr>mt_<wbr>mp70</code></b><br>MBZUAI/ChemLab-Assets</td>
      <td>Automatic melting-point system (METTLER TOLEDO MP70) — METTLER TOLEDO MP70自动熔点仪<br>尺寸：0.181 × 0.352 × 0.190 m</td>
    </tr>
    <tr>
      <td width="260" align="center"><img src="asset_previews/chemlab_mt_quantos_q2_xpe206dr.png" width="240" alt="chemlab_mt_quantos_q2_xpe206dr"></td>
      <td width="240"><b><code>chemlab_<wbr>mt_<wbr>quantos_<wbr>q2_<wbr>xpe206dr</code></b><br>MBZUAI/ChemLab-Assets</td>
      <td>Automated powder dosing system (METTLER TOLEDO Quantos Q2 + XPE206DR) — 自动粉末定量分配仪 — METTLER TOLEDO Quantos Q2 + XPE206DR<br>尺寸：0.263 × 0.542 × 0.495 m<br>控件：front_door、front_door_lever、side_door_left、side_door_right</td>
    </tr>
    <tr>
      <td width="260" align="center"><img src="asset_previews/chemlab_mt_rc1mxhfcal.png" width="240" alt="chemlab_mt_rc1mxhfcal"></td>
      <td width="240"><b><code>chemlab_<wbr>mt_<wbr>rc1mxhfcal</code></b><br>MBZUAI/ChemLab-Assets</td>
      <td>Heat-flow reaction calorimeter (METTLER TOLEDO RC1mx + HFCal) — METTLER TOLEDO RC1mx + HFCal 热流式反应量热系统（标准转矩搅拌器）<br>尺寸：0.951 × 0.705 × 1.181 m<br>控件：button_power、button_stirrer、drain_valve_handle、stirrer_shaft、button_emergency</td>
    </tr>
    <tr>
      <td width="260" align="center"><img src="asset_previews/chemlab_mt_xpr204e.png" width="240" alt="chemlab_mt_xpr204e"></td>
      <td width="240"><b><code>chemlab_<wbr>mt_<wbr>xpr204e</code></b><br>MBZUAI/ChemLab-Assets</td>
      <td>Analytical balance (METTLER TOLEDO XPR204E) — CHEM-001 分析天平（METTLER TOLEDO XPR204E）<br>尺寸：0.209 × 0.460 × 0.339 m<br>控件：door_left、door_right、door_top</td>
    </tr>
    <tr>
      <td width="260" align="center"><img src="asset_previews/chemlab_multiwave_7101.png" width="240" alt="chemlab_multiwave_7101"></td>
      <td width="240"><b><code>chemlab_<wbr>multiwave_<wbr>7101</code></b><br>MBZUAI/ChemLab-Assets</td>
      <td>Microwave acid digestion system (Anton Paar Multiwave 7101) — 微波酸消解仪 Anton Paar Multiwave 7101（24×8 mL架）<br>尺寸：0.497 × 0.742 × 0.470 m<br>控件：door</td>
    </tr>
    <tr>
      <td width="260" align="center"><img src="asset_previews/chemlab_nabertherm_l9.png" width="240" alt="chemlab_nabertherm_l9"></td>
      <td width="240"><b><code>chemlab_<wbr>nabertherm_<wbr>l9</code></b><br>MBZUAI/ChemLab-Assets</td>
      <td>Muffle furnace (Nabertherm L 9/11/SKM) — Nabertherm L 9/11/SKM 马弗炉（目录版 3.4 kW）<br>尺寸：0.490 × 0.505 × 0.580 m<br>控件：door、power_switch</td>
    </tr>
    <tr>
      <td width="260" align="center"><img src="asset_previews/chemlab_nanosurf_naiostm.png" width="240" alt="chemlab_nanosurf_naiostm"></td>
      <td width="240"><b><code>chemlab_<wbr>nanosurf_<wbr>naiostm</code></b><br>MBZUAI/ChemLab-Assets</td>
      <td>Scanning tunneling microscope (Nanosurf NaioSTM) — Nanosurf NaioSTM扫描隧道显微镜（花岗岩隔振台上的扫描头、500×500×200 nm扫描器、stick-slip自动进针、0.1–100 nA电流放大器、±10 V针尖电压、恒流/恒高成像、I-V与I-z谱、10×放大罩；含台下控制器）<br>尺寸：0.204 × 0.204 × 0.104 m<br>控件：button_power、sample_holder、magnifying_cover</td>
    </tr>
    <tr>
      <td width="260" align="center"><img src="asset_previews/chemlab_netzsch_lfa467.png" width="240" alt="chemlab_netzsch_lfa467"></td>
      <td width="240"><b><code>chemlab_<wbr>netzsch_<wbr>lfa467</code></b><br>MBZUAI/ChemLab-Assets</td>
      <td>Laser/light flash thermal diffusivity analyzer (NETZSCH LFA 467 HyperFlash) — NETZSCH LFA467 HyperFlash 闪光法热扩散仪<br>尺寸：0.540 × 0.520 × 0.610 m<br>控件：furnace、sampler_x、sample_holder、power_switch</td>
    </tr>
    <tr>
      <td width="260" align="center"><img src="asset_previews/chemlab_netzsch_mmc315.png" width="240" alt="chemlab_netzsch_mmc315"></td>
      <td width="240"><b><code>chemlab_<wbr>netzsch_<wbr>mmc315</code></b><br>MBZUAI/ChemLab-Assets</td>
      <td>Adiabatic (ARC) reaction calorimeter (NETZSCH MMC 315 Nexus) — NETZSCH MMC 315 Nexus 多模块量热仪（ARC模块）<br>尺寸：0.620 × 0.594 × 0.550 m<br>控件：power_switch、tray、lid</td>
    </tr>
    <tr>
      <td width="260" align="center"><img src="asset_previews/chemlab_newera_ne1000.png" width="240" alt="chemlab_newera_ne1000"></td>
      <td width="240"><b><code>chemlab_<wbr>newera_<wbr>ne1000</code></b><br>MBZUAI/ChemLab-Assets</td>
      <td>Programmable syringe pump (New Era Pump Systems NE-1000 Multi-Phaser) — 可编程注射泵New Era NE-1000 Multi-Phaser（单通道，12 V DC）<br>尺寸：0.296 × 0.153 × 0.115 m<br>控件：key_up_1、key_up_2、key_up_3、key_up_4、key_rate 等 12 项</td>
    </tr>
    <tr>
      <td width="260" align="center"><img src="asset_previews/chemlab_novocontrol_alphat.png" width="240" alt="chemlab_novocontrol_alphat"></td>
      <td width="240"><b><code>chemlab_<wbr>novocontrol_<wbr>alphat</code></b><br>MBZUAI/ChemLab-Assets</td>
      <td>Broadband dielectric spectrometer (Novocontrol Technologies Alpha-T) — Novocontrol Alpha-T Rev C 宽频介电谱仪（含电流转换接口）<br>尺寸：0.681 × 0.364 × 0.205 m<br>控件：power_switch、electrode_upper</td>
    </tr>
    <tr>
      <td width="260" align="center"><img src="asset_previews/chemlab_ohaus_px224e.png" width="240" alt="chemlab_ohaus_px224e"></td>
      <td width="240"><b><code>chemlab_<wbr>ohaus_<wbr>px224e</code></b><br>MBZUAI/ChemLab-Assets</td>
      <td>Analytical balance (OHAUS Pioneer PX224/E) — OHAUS Pioneer PX224/E 分析天平（外校型，220 g × 0.1 mg）<br>尺寸：0.209 × 0.329 × 0.309 m<br>控件：button_zero、button_print、button_function、button_tare、door_left 等 7 项</td>
    </tr>
    <tr>
      <td width="260" align="center"><img src="asset_previews/chemlab_ohaus_spx2201.png" width="240" alt="chemlab_ohaus_spx2201"></td>
      <td width="240"><b><code>chemlab_<wbr>ohaus_<wbr>spx2201</code></b><br>MBZUAI/ChemLab-Assets</td>
      <td>Portable precision balance (OHAUS Scout SPX2201) — OHAUS Scout SPX2201 电子天平（2200 g × 0.1 g）<br>尺寸：0.202 × 0.226 × 0.054 m<br>控件：button_zero、button_print、button_function、button_tare、transport_lock 等 6 项</td>
    </tr>
    <tr>
      <td width="260" align="center"><img src="asset_previews/chemlab_opentrons_flex_single_5_1000ul.png" width="240" alt="chemlab_opentrons_flex_single_5_1000ul"></td>
      <td width="240"><b><code>chemlab_<wbr>opentrons_<wbr>flex_<wbr>single_<wbr>5_<wbr>1000ul</code></b><br>MBZUAI/ChemLab-Assets</td>
      <td>Automated liquid-handling robot (Opentrons Flex (1-channel 5–1000 µL)) — 自动移液工作站 — Opentrons Flex 单通道5–1000 µL<br>尺寸：0.870 × 0.691 × 0.840 m<br>控件：gantry_y、carriage_x、carriage_z、rear_power_rocker</td>
    </tr>
    <tr>
      <td width="260" align="center"><img src="asset_previews/chemlab_ossila_dipcoater.png" width="240" alt="chemlab_ossila_dipcoater"></td>
      <td width="240"><b><code>chemlab_<wbr>ossila_<wbr>dipcoater</code></b><br>MBZUAI/ChemLab-Assets</td>
      <td>Dip coater (Ossila Dip Coater V2) — Ossila Dip Coater V2 L2006A2（手册2.0.A）<br>尺寸：0.200 × 0.300 × 0.350 m<br>控件：carriage、clamp_jaw</td>
    </tr>
    <tr>
      <td width="260" align="center"><img src="asset_previews/chemlab_ossila_doctorblade.png" width="240" alt="chemlab_ossila_doctorblade"></td>
      <td width="240"><b><code>chemlab_<wbr>ossila_<wbr>doctorblade</code></b><br>MBZUAI/ChemLab-Assets</td>
      <td>Automated doctor-blade coater (Ossila Doctor Blade Coater) — Ossila Doctor Blade Coater（100mm数字刮刀＋8mm玻璃台）<br>尺寸：0.280 × 0.386 × 0.190 m<br>控件：carriage、blade_lift、blade</td>
    </tr>
    <tr>
      <td width="260" align="center"><img src="asset_previews/chemlab_ossila_slotdie.png" width="240" alt="chemlab_ossila_slotdie"></td>
      <td width="240"><b><code>chemlab_<wbr>ossila_<wbr>slotdie</code></b><br>MBZUAI/ChemLab-Assets</td>
      <td>Slot-die coater (Ossila Slot-Die Coater V2) — Ossila Slot-Die Coater V2 L2005A2（100mm标准模头/5mL注射器）<br>尺寸：0.280 × 0.365 × 0.223 m<br>控件：carriage、head_lift、head、plunger</td>
    </tr>
    <tr>
      <td width="260" align="center"><img src="asset_previews/chemlab_ossila_spincoater.png" width="240" alt="chemlab_ossila_spincoater"></td>
      <td width="240"><b><code>chemlab_<wbr>ossila_<wbr>spincoater</code></b><br>MBZUAI/ChemLab-Assets</td>
      <td>Spin coater (Ossila Spin Coater V3) — Ossila Spin Coater Standard V3 L2001A3旋涂机<br>尺寸：0.171 × 0.234 × 0.140 m<br>控件：chuck、lid</td>
    </tr>
    <tr>
      <td width="260" align="center"><img src="asset_previews/chemlab_park_nx10.png" width="240" alt="chemlab_park_nx10"></td>
      <td width="240"><b><code>chemlab_<wbr>park_<wbr>nx10</code></b><br>MBZUAI/ChemLab-Assets</td>
      <td>Atomic force microscope (Park Systems NX10) — Park Systems NX10原子力显微镜（2024宣传册配置：50×50 µm闭环XY扫描器、15 µm Z扫描器、20×20 mm XY台、25 mm Z台、15 mm聚焦台、10×同轴光学、SLD光束检测；接触/True Non-Contact/轻敲、相位成像、力-距离谱、热调谐；含控制电子单元）<br>尺寸：0.776 × 0.511 × 0.443 m<br>控件：stage_y_carriage、stage_x_carriage、z_stage_carriage、focus_stage、knob_beam_x 等 12 项</td>
    </tr>
    <tr>
      <td width="260" align="center"><img src="asset_previews/chemlab_parr_4591.png" width="240" alt="chemlab_parr_4591"></td>
      <td width="240"><b><code>chemlab_<wbr>parr_<wbr>4591</code></b><br>MBZUAI/ChemLab-Assets</td>
      <td>Micro high-pressure stirred reactor (Parr Instrument 4591) — 微型高压搅拌反应釜 Parr Instrument 4591（标准FKM密封）<br>尺寸：0.639 × 0.457 × 0.686 m<br>控件：vessel、lid、split_ring_left、split_ring_right、drop_band 等 14 项</td>
    </tr>
    <tr>
      <td width="260" align="center"><img src="asset_previews/chemlab_pccell_ed64002.png" width="240" alt="chemlab_pccell_ed64002"></td>
      <td width="240"><b><code>chemlab_<wbr>pccell_<wbr>ed64002</code></b><br>MBZUAI/ChemLab-Assets</td>
      <td>Lab electrodialysis stack (PCCell ED 64002 + BED1-2 Basic) — PCCell ED64002 / BED1-2 Basic实验室电渗析组件<br>尺寸：0.640 × 0.364 × 0.578 m<br>控件：knob_voltage、knob_current、knob_flow</td>
    </tr>
    <tr>
      <td width="260" align="center"><img src="asset_previews/chemlab_peak_precisionhydrogen.png" width="240" alt="chemlab_peak_precisionhydrogen"></td>
      <td width="240"><b><code>chemlab_<wbr>peak_<wbr>precisionhydrogen</code></b><br>MBZUAI/ChemLab-Assets</td>
      <td>Laboratory hydrogen generator (PEAK Scientific Precision Hydrogen Trace 500) — 实验室氢气发生器PEAK Precision Hydrogen Trace 500（存档型号）<br>尺寸：0.381 × 0.566 × 0.407 m<br>控件：start_stop_key、mains_switch</td>
    </tr>
    <tr>
      <td width="260" align="center"><img src="asset_previews/chemlab_pilodist_pilodist104.png" width="240" alt="chemlab_pilodist_pilodist104"></td>
      <td width="240"><b><code>chemlab_<wbr>pilodist_<wbr>pilodist104</code></b><br>MBZUAI/ChemLab-Assets</td>
      <td>High-efficiency lab fractional distillation unit (PILODIST PILODIST 104) — PILODIST104高效实验室精馏装置6L90板规格<br>尺寸：1.600 × 0.500 × 2.700 m<br>控件：bath_lift、reflux_plunger、collector_selector</td>
    </tr>
    <tr>
      <td width="260" align="center"><img src="asset_previews/chemlab_pine_wavevortex10.png" width="240" alt="chemlab_pine_wavevortex10"></td>
      <td width="240"><b><code>chemlab_<wbr>pine_<wbr>wavevortex10</code></b><br>MBZUAI/ChemLab-Assets</td>
      <td>Rotating ring-disk electrode rotator (Pine Research WaveVortex 10) — Pine Research WaveVortex 10旋转环盘驱动<br>尺寸：0.380 × 0.280 × 0.380 m<br>控件：speed_knob、motor_head、rotor、window</td>
    </tr>
    <tr>
      <td width="260" align="center"><img src="asset_previews/chemlab_porometer_poroluxrevo.png" width="240" alt="chemlab_porometer_poroluxrevo"></td>
      <td width="240"><b><code>chemlab_<wbr>porometer_<wbr>poroluxrevo</code></b><br>MBZUAI/ChemLab-Assets</td>
      <td>Capillary flow porometer (POROMETER POROLUX Revo) — POROMETER POROLUX Revo 毛细流动孔径仪<br>尺寸：0.530 × 0.530 × 0.755 m<br>控件：sample_lid、service_cover、power_switch</td>
    </tr>
    <tr>
      <td width="260" align="center"><img src="asset_previews/chemlab_quorum_q150tes.png" width="240" alt="chemlab_quorum_q150tes"></td>
      <td width="240"><b><code>chemlab_<wbr>quorum_<wbr>q150tes</code></b><br>MBZUAI/ChemLab-Assets</td>
      <td>Sputter & carbon coater (Quorum Technologies Q150T ES Plus) — Quorum Q150T ES Plus显微样品镀膜机<br>尺寸：0.585 × 0.555 × 0.410 m<br>控件：stage_lift、sample_stage、lid、sputter_head、carbon_head 等 7 项</td>
    </tr>
    <tr>
      <td width="260" align="center"><img src="asset_previews/chemlab_radleys_mya4.png" width="240" alt="chemlab_radleys_mya4"></td>
      <td width="240"><b><code>chemlab_<wbr>radleys_<wbr>mya4</code></b><br>MBZUAI/ChemLab-Assets</td>
      <td>Parallel reaction station (4 independent zones) (Radleys Mya 4) — 独立温区并行反应工作站 Radleys Mya 4<br>尺寸：0.600 × 0.611 × 0.499 m<br>控件：zone_1_rotor、zone_2_rotor、zone_3_rotor、zone_4_rotor</td>
    </tr>
    <tr>
      <td width="260" align="center"><img src="asset_previews/chemlab_retsch_as200.png" width="240" alt="chemlab_retsch_as200"></td>
      <td width="240"><b><code>chemlab_<wbr>retsch_<wbr>as200</code></b><br>MBZUAI/ChemLab-Assets</td>
      <td>Vibratory sieve shaker (RETSCH AS 200 control) — RETSCH AS 200 control 振动筛分仪<br>尺寸：0.417 × 0.403 × 0.842 m<br>控件：shaker、platform、cover</td>
    </tr>
    <tr>
      <td width="260" align="center"><img src="asset_previews/chemlab_retsch_pm100.png" width="240" alt="chemlab_retsch_pm100"></td>
      <td width="240"><b><code>chemlab_<wbr>retsch_<wbr>pm100</code></b><br>MBZUAI/ChemLab-Assets</td>
      <td>Planetary ball mill (RETSCH PM 100) — RETSCH PM 100 单工位行星式球磨仪<br>尺寸：0.640 × 0.432 × 0.480 m<br>控件：sunwheel、jar_spindle、lid</td>
    </tr>
    <tr>
      <td width="260" align="center"><img src="asset_previews/chemlab_retsch_pt100.png" width="240" alt="chemlab_retsch_pt100"></td>
      <td width="240"><b><code>chemlab_<wbr>retsch_<wbr>pt100</code></b><br>MBZUAI/ChemLab-Assets</td>
      <td>Rotary sample divider (RETSCH PT 100) — RETSCH PT100旋转缩分仪与DR100<br>尺寸：0.587 × 0.423 × 0.905 m<br>控件：rotor、feeder_chute、feed_hopper</td>
    </tr>
    <tr>
      <td width="260" align="center"><img src="asset_previews/chemlab_rigaku_miniflex600_external_cooling.png" width="240" alt="chemlab_rigaku_miniflex600_external_cooling"></td>
      <td width="240"><b><code>chemlab_<wbr>rigaku_<wbr>miniflex600_<wbr>external_<wbr>cooling</code></b><br>MBZUAI/ChemLab-Assets</td>
      <td>Powder X-ray diffractometer (Rigaku MiniFlex600) — Rigaku MiniFlex600 粉末X射线衍射仪（外置循环水）<br>尺寸：0.621 × 0.456 × 0.722 m<br>控件：door、sample_holder、detector</td>
    </tr>
    <tr>
      <td width="260" align="center"><img src="asset_previews/chemlab_rigaku_xtalabsynergy.png" width="240" alt="chemlab_rigaku_xtalabsynergy"></td>
      <td width="240"><b><code>chemlab_<wbr>rigaku_<wbr>xtalabsynergy</code></b><br>MBZUAI/ChemLab-Assets</td>
      <td>Single-crystal X-ray diffractometer (Rigaku Oxford Diffraction XtaLAB Synergy-R) — Rigaku XtaLAB Synergy-R单晶X射线衍射仪（HyPix-6000HE配置：PhotonJet-R转靶光源、1–10 mrad电动狭缝、κ测角仪与伸缩2θ臂、HyPix-6000HE混合光子计数探测器、两扇铰链前门与电气安全回路、Oxford Cryostream 1000）<br>尺寸：1.301 × 0.914 × 1.875 m<br>控件：button_emergency_stop、button_doors_ok、button_power、knob_xray_enable、door_left 等 11 项</td>
    </tr>
    <tr>
      <td width="260" align="center"><img src="asset_previews/chemlab_sartorius_vivaflow200.png" width="240" alt="chemlab_sartorius_vivaflow200"></td>
      <td width="240"><b><code>chemlab_<wbr>sartorius_<wbr>vivaflow200</code></b><br>MBZUAI/ChemLab-Assets</td>
      <td>Tangential-flow ultrafiltration module (Sartorius Vivaflow 200) — Sartorius Vivaflow200单盒切向流超滤组件<br>尺寸：0.181 × 0.038 × 0.203 m<br>控件：pressure_plunger</td>
    </tr>
    <tr>
      <td width="260" align="center"><img src="asset_previews/chemlab_sciex_pa800.png" width="240" alt="chemlab_sciex_pa800"></td>
      <td width="240"><b><code>chemlab_<wbr>sciex_<wbr>pa800</code></b><br>MBZUAI/ChemLab-Assets</td>
      <td>Capillary electrophoresis system (SCIEX PA 800 Plus) — SCIEX PA 800 Plus 毛细管电泳仪<br>尺寸：0.635 × 0.723 × 0.742 m<br>控件：sample_cover、insertion_bar、cartridge_cover</td>
    </tr>
    <tr>
      <td width="260" align="center"><img src="asset_previews/chemlab_scp_digiprepms.png" width="240" alt="chemlab_scp_digiprepms"></td>
      <td width="240"><b><code>chemlab_<wbr>scp_<wbr>digiprepms</code></b><br>MBZUAI/ChemLab-Assets</td>
      <td>Graphite block digestion system (SCP SCIENCE DigiPREP MS) — SCP SCIENCE DigiPREP MS 010-500-205 石墨块消解仪<br>尺寸：0.490 × 0.401 × 0.180 m<br>控件：rack_left、rack_right</td>
    </tr>
    <tr>
      <td width="260" align="center"><img src="asset_previews/chemlab_seal_aa500.png" width="240" alt="chemlab_seal_aa500"></td>
      <td width="240"><b><code>chemlab_<wbr>seal_<wbr>aa500</code></b><br>MBZUAI/ChemLab-Assets</td>
      <td>Segmented continuous-flow analyzer (SEAL Analytical AA500) — 分段连续流动分析仪SEAL AA500（4通道营养盐：NOx、氨、磷酸盐、硅酸盐；带AS2 XY进样器）<br>尺寸：1.405 × 0.479 × 0.409 m<br>控件：pump_rotor、pump_platen、pump_lid、detector_cover_ch1、detector_cover_ch2 等 11 项</td>
    </tr>
    <tr>
      <td width="260" align="center"><img src="asset_previews/chemlab_sft_sft110.png" width="240" alt="chemlab_sft_sft110"></td>
      <td width="240"><b><code>chemlab_<wbr>sft_<wbr>sft110</code></b><br>MBZUAI/ChemLab-Assets</td>
      <td>Supercritical fluid extractor (Supercritical Fluid Technologies SFT-110) — SFT110超临界流体萃取仪100mL配置<br>尺寸：0.290 × 0.570 × 0.760 m<br>控件：door、vessel_cap、static_dynamic_valve</td>
    </tr>
    <tr>
      <td width="260" align="center"><img src="asset_previews/chemlab_shimadzu_ags10knxd.png" width="240" alt="chemlab_shimadzu_ags10knxd"></td>
      <td width="240"><b><code>chemlab_<wbr>shimadzu_<wbr>ags10knxd</code></b><br>MBZUAI/ChemLab-Assets</td>
      <td>Universal testing machine (Shimadzu AGS-10kNXD) — Shimadzu AGS-10kNXD 万能材料试验机<br>尺寸：0.653 × 0.520 × 1.603 m<br>控件：crosshead、compliance_carriage、lower_jaw、upper_jaw、emergency_stop 等 6 项</td>
    </tr>
    <tr>
      <td width="260" align="center"><img src="asset_previews/chemlab_shimadzu_edx7200.png" width="240" alt="chemlab_shimadzu_edx7200"></td>
      <td width="240"><b><code>chemlab_<wbr>shimadzu_<wbr>edx7200</code></b><br>MBZUAI/ChemLab-Assets</td>
      <td>Energy-dispersive XRF spectrometer (Shimadzu EDX-7200) — Shimadzu EDX-7200 能量色散X射线荧光分析仪<br>尺寸：0.785 × 0.590 × 0.360 m<br>控件：sample_lid、filter_slide、collimator_slide</td>
    </tr>
    <tr>
      <td width="260" align="center"><img src="asset_previews/chemlab_shimadzu_icpe9800.png" width="240" alt="chemlab_shimadzu_icpe9800"></td>
      <td width="240"><b><code>chemlab_<wbr>shimadzu_<wbr>icpe9800</code></b><br>MBZUAI/ChemLab-Assets</td>
      <td>ICP optical emission spectrometer (Shimadzu ICPE-9800) — Shimadzu ICPE-9820 电感耦合等离子体发射光谱仪（9800系列）<br>尺寸：1.300 × 0.720 × 0.910 m<br>控件：plasma_door、view_mirror、vacuum_isolation_valve</td>
    </tr>
    <tr>
      <td width="260" align="center"><img src="asset_previews/chemlab_shimadzu_icpms2030.png" width="240" alt="chemlab_shimadzu_icpms2030"></td>
      <td width="240"><b><code>chemlab_<wbr>shimadzu_<wbr>icpms2030</code></b><br>MBZUAI/ChemLab-Assets</td>
      <td>ICP mass spectrometer (Shimadzu ICPMS-2030) — Shimadzu ICPMS-2030 电感耦合等离子体质谱仪<br>尺寸：1.013 × 0.646 × 0.857 m<br>控件：plasma_cover、torch_x、torch_y、torch_z、pump_rotor</td>
    </tr>
    <tr>
      <td width="260" align="center"><img src="asset_previews/chemlab_shimadzu_tocl.png" width="240" alt="chemlab_shimadzu_tocl"></td>
      <td width="240"><b><code>chemlab_<wbr>shimadzu_<wbr>tocl</code></b><br>MBZUAI/ChemLab-Assets</td>
      <td>Total organic carbon analyzer (Shimadzu TOC-L CSH) — Shimadzu TOC-L CSH 总有机碳分析仪<br>尺寸：0.353 × 0.675 × 0.480 m<br>控件：top_cover、front_door、syringe_plunger、selector_valve、ic_pump_rotor</td>
    </tr>
    <tr>
      <td width="260" align="center"><img src="asset_previews/chemlab_signatone_quadpro2.png" width="240" alt="chemlab_signatone_quadpro2"></td>
      <td width="240"><b><code>chemlab_<wbr>signatone_<wbr>quadpro2</code></b><br>MBZUAI/ChemLab-Assets</td>
      <td>Automated four-point-probe sheet-resistance mapper (Signatone QuadPro2) — Signatone QuadPro2-DAC0 自动四探针面电阻测绘系统<br>尺寸：0.572 × 0.978 × 1.676 m<br>控件：power_switch、hood、stage_x、sample_stage、probe_head</td>
    </tr>
    <tr>
      <td width="260" align="center"><img src="asset_previews/chemlab_sonics_vcx750.png" width="240" alt="chemlab_sonics_vcx750"></td>
      <td width="240"><b><code>chemlab_<wbr>sonics_<wbr>vcx750</code></b><br>MBZUAI/ChemLab-Assets</td>
      <td>Probe ultrasonic processor (Sonics VCX 750) — Sonics VCX750探头式超声处理器<br>尺寸：0.520 × 0.408 × 0.490 m<br>控件：converter</td>
    </tr>
    <tr>
      <td width="260" align="center"><img src="asset_previews/chemlab_specac_atlasmanual.png" width="240" alt="chemlab_specac_atlasmanual"></td>
      <td width="240"><b><code>chemlab_<wbr>specac_<wbr>atlasmanual</code></b><br>MBZUAI/ChemLab-Assets</td>
      <td>Hydraulic pellet press (Specac Atlas Manual 15T) — Specac Atlas Manual15T液压粉末压片机<br>尺寸：0.310 × 0.190 × 0.610 m<br>控件：ram、lead_screw、handwheel、guard_front、guard_rear 等 9 项</td>
    </tr>
    <tr>
      <td width="260" align="center"><img src="asset_previews/chemlab_stanford_rga100.png" width="240" alt="chemlab_stanford_rga100"></td>
      <td width="240"><b><code>chemlab_<wbr>stanford_<wbr>rga100</code></b><br>MBZUAI/ChemLab-Assets</td>
      <td>Residual gas analyzer (Stanford Research Systems RGA100) — Stanford Research Systems RGA100 残余气体质谱分析仪<br>尺寸：0.215 × 0.581 × 0.264 m<br>控件：ecu_carriage、host_gate</td>
    </tr>
    <tr>
      <td width="260" align="center"><img src="asset_previews/chemlab_surface_dvsresolution.png" width="240" alt="chemlab_surface_dvsresolution"></td>
      <td width="240"><b><code>chemlab_<wbr>surface_<wbr>dvsresolution</code></b><br>MBZUAI/ChemLab-Assets</td>
      <td>Dynamic vapour sorption analyzer (Surface Measurement Systems DVS Resolution) — Surface Measurement Systems DVS Resolution 动态蒸气吸附仪（低质量天平）<br>尺寸：0.520 × 0.610 × 0.980 m<br>控件：power_switch、door、service_cover、reservoir_cap、chamber 等 6 项</td>
    </tr>
    <tr>
      <td width="260" align="center"><img src="asset_previews/chemlab_syrris_asiadiscovery.png" width="240" alt="chemlab_syrris_asiadiscovery"></td>
      <td width="240"><b><code>chemlab_<wbr>syrris_<wbr>asiadiscovery</code></b><br>MBZUAI/ChemLab-Assets</td>
      <td>Continuous-flow chemistry system (Syrris Asia Discovery) — Syrris Asia Discovery Regular 连续流化学合成系统<br>尺寸：1.230 × 0.309 × 0.512 m<br>控件：chip_clamp、collector_x、collector_y</td>
    </tr>
    <tr>
      <td width="260" align="center"><img src="asset_previews/chemlab_syrris_asiafllex.png" width="240" alt="chemlab_syrris_asiafllex"></td>
      <td width="240"><b><code>chemlab_<wbr>syrris_<wbr>asiafllex</code></b><br>MBZUAI/ChemLab-Assets</td>
      <td>Flow liquid–liquid extraction module (Syrris Asia FLLEX) — Asia FLLEX连续流液液萃取模块<br>尺寸：0.160 × 0.303 × 0.130 m<br>控件：tray、separator_cover</td>
    </tr>
    <tr>
      <td width="260" align="center"><img src="asset_previews/chemlab_ta_dma850.png" width="240" alt="chemlab_ta_dma850"></td>
      <td width="240"><b><code>chemlab_<wbr>ta_<wbr>dma850</code></b><br>MBZUAI/ChemLab-Assets</td>
      <td>Dynamic mechanical analyzer (TA Instruments DMA 850) — TA Instruments DMA 850 动态机械分析仪<br>尺寸：0.640 × 0.470 × 0.535 m<br>控件：drive_shaft、clamp_jaw、lower_clamp_jaw、furnace、power_switch</td>
    </tr>
    <tr>
      <td width="260" align="center"><img src="asset_previews/chemlab_ta_dsc2500.png" width="240" alt="chemlab_ta_dsc2500"></td>
      <td width="240"><b><code>chemlab_<wbr>ta_<wbr>dsc2500</code></b><br>MBZUAI/ChemLab-Assets</td>
      <td>Differential scanning calorimeter (TA Instruments DSC 2500) — TA Instruments DSC 2500 差示扫描量热仪<br>尺寸：0.530 × 0.510 × 0.610 m<br>控件：sampler_x、sampler_y、sampler_z、lid、power_switch</td>
    </tr>
    <tr>
      <td width="260" align="center"><img src="asset_previews/chemlab_ta_tamiv.png" width="240" alt="chemlab_ta_tamiv"></td>
      <td width="240"><b><code>chemlab_<wbr>ta_<wbr>tamiv</code></b><br>MBZUAI/ChemLab-Assets</td>
      <td>Isothermal microcalorimeter (TA Instruments TAM IV) — TA Instruments TAM IV 20 mL 等温微量热仪<br>尺寸：0.580 × 0.760 × 1.000 m<br>控件：sample_lift、power_switch</td>
    </tr>
    <tr>
      <td width="260" align="center"><img src="asset_previews/chemlab_ta_tga5500.png" width="240" alt="chemlab_ta_tga5500"></td>
      <td width="240"><b><code>chemlab_<wbr>ta_<wbr>tga5500</code></b><br>MBZUAI/ChemLab-Assets</td>
      <td>Thermogravimetric analyzer (TA Instruments TGA 5500) — TA Instruments TGA 5500 热重分析仪<br>尺寸：0.560 × 0.560 × 0.610 m<br>控件：furnace、carousel、pan_punch、power_switch</td>
    </tr>
    <tr>
      <td width="260" align="center"><img src="asset_previews/chemlab_ta_tma450.png" width="240" alt="chemlab_ta_tma450"></td>
      <td width="240"><b><code>chemlab_<wbr>ta_<wbr>tma450</code></b><br>MBZUAI/ChemLab-Assets</td>
      <td>Thermomechanical analyzer (TA Instruments TMA 450) — TA Instruments TMA 450 热机械分析仪<br>尺寸：0.560 × 0.560 × 0.630 m<br>控件：probe、furnace、power_switch</td>
    </tr>
    <tr>
      <td width="260" align="center"><img src="asset_previews/chemlab_teledyne_analyteexcite.png" width="240" alt="chemlab_teledyne_analyteexcite"></td>
      <td width="240"><b><code>chemlab_<wbr>teledyne_<wbr>analyteexcite</code></b><br>MBZUAI/ChemLab-Assets</td>
      <td>Laser ablation sampling system (Teledyne CETAC Analyte Excite+) — Teledyne CETAC Analyte Excite+ 激光剥蚀系统<br>尺寸：0.760 × 0.870 × 1.500 m<br>控件：gas_door、guard、drawer、stage_x、stage_y 等 6 项</td>
    </tr>
    <tr>
      <td width="260" align="center"><img src="asset_previews/chemlab_teledyne_atomxxyz.png" width="240" alt="chemlab_teledyne_atomxxyz"></td>
      <td width="240"><b><code>chemlab_<wbr>teledyne_<wbr>atomxxyz</code></b><br>MBZUAI/ChemLab-Assets</td>
      <td>Purge-and-trap autosampler (Teledyne Tekmar Atomx XYZ) — Teledyne Tekmar Atomx XYZ 吹扫捕集自动进样系统<br>尺寸：0.701 × 0.584 × 0.495 m<br>控件：gantry_x、gantry_y、gantry_z、sample_elevator、syringe_plunger 等 7 项</td>
    </tr>
    <tr>
      <td width="260" align="center"><img src="asset_previews/chemlab_thalesnano_hcube.png" width="240" alt="chemlab_thalesnano_hcube"></td>
      <td width="240"><b><code>chemlab_<wbr>thalesnano_<wbr>hcube</code></b><br>MBZUAI/ChemLab-Assets</td>
      <td>Continuous-flow hydrogenation reactor (ThalesNano H-Cube Pro) — ThalesNano H-Cube Pro 连续流催化加氢仪<br>尺寸：0.496 × 0.509 × 0.275 m<br>控件：heater_door、cartridge_clamp、outlet_valve、inlet_valve、water_lid</td>
    </tr>
    <tr>
      <td width="260" align="center"><img src="asset_previews/chemlab_thermo_dionexintegrion.png" width="240" alt="chemlab_thermo_dionexintegrion"></td>
      <td width="240"><b><code>chemlab_<wbr>thermo_<wbr>dionexintegrion</code></b><br>MBZUAI/ChemLab-Assets</td>
      <td>Ion chromatograph (Thermo Fisher Scientific Dionex Integrion HPIC) — Thermo Scientific Dionex Integrion HPIC 离子色谱仪<br>尺寸：0.300 × 0.577 × 0.625 m<br>控件：main_door、display_door</td>
    </tr>
    <tr>
      <td width="260" align="center"><img src="asset_previews/chemlab_thermo_ibrightfl1500.png" width="240" alt="chemlab_thermo_ibrightfl1500"></td>
      <td width="240"><b><code>chemlab_<wbr>thermo_<wbr>ibrightfl1500</code></b><br>MBZUAI/ChemLab-Assets</td>
      <td>Gel & blot imager (Thermo Fisher Scientific iBright FL1500) — Thermo Fisher Invitrogen iBright FL1500凝胶与印迹成像系统（产品册配置）<br>尺寸：0.380 × 0.680 × 0.600 m<br>控件：sample_drawer、sample_stage、switch_power</td>
    </tr>
    <tr>
      <td width="260" align="center"><img src="asset_previews/chemlab_thermo_orbitrapexploris.png" width="240" alt="chemlab_thermo_orbitrapexploris"></td>
      <td width="240"><b><code>chemlab_<wbr>thermo_<wbr>orbitrapexploris</code></b><br>MBZUAI/ChemLab-Assets</td>
      <td>High-resolution Orbitrap mass spectrometer (Thermo Fisher Scientific Orbitrap Exploris 120) — Thermo Fisher Scientific Orbitrap Exploris120 高分辨分子质谱仪<br>尺寸：0.534 × 0.939 × 0.703 m<br>控件：accessory_lid、source_housing、source_latch_left、source_latch_right</td>
    </tr>
    <tr>
      <td width="260" align="center"><img src="asset_previews/chemlab_thermo_process11.png" width="240" alt="chemlab_thermo_process11"></td>
      <td width="240"><b><code>chemlab_<wbr>thermo_<wbr>process11</code></b><br>MBZUAI/ChemLab-Assets</td>
      <td>Lab twin-screw extruder (Thermo Fisher Scientific Process 11) — Thermo Scientific Process11（标准350℃双螺杆）<br>尺寸：0.829 × 0.479 × 0.537 m<br>控件：barrel_upper、screw_a、screw_b</td>
    </tr>
    <tr>
      <td width="260" align="center"><img src="asset_previews/chemlab_thinky_are310s.png" width="240" alt="chemlab_thinky_are310s"></td>
      <td width="240"><b><code>chemlab_<wbr>thinky_<wbr>are310s</code></b><br>MBZUAI/ChemLab-Assets</td>
      <td>Planetary centrifugal mixer (THINKY ARE-310) — THINKY ARE-310S-UL行星离心混合脱泡机<br>尺寸：0.428 × 0.336 × 0.381 m<br>控件：rotor、cup_holder、lid</td>
    </tr>
    <tr>
      <td width="260" align="center"><img src="asset_previews/chemlab_tousimis_autosamdri815.png" width="240" alt="chemlab_tousimis_autosamdri815"></td>
      <td width="240"><b><code>chemlab_<wbr>tousimis_<wbr>autosamdri815</code></b><br>MBZUAI/ChemLab-Assets</td>
      <td>Critical point dryer (Tousimis Autosamdri-815 Series B) — Tousimis Autosamdri-815 Series B 8779C 临界点干燥仪<br>尺寸：0.622 × 0.548 × 0.324 m<br>控件：chamber_lid、sample_holder</td>
    </tr>
    <tr>
      <td width="260" align="center"><img src="asset_previews/chemlab_tuttnauer_3870elvd.png" width="240" alt="chemlab_tuttnauer_3870elvd"></td>
      <td width="240"><b><code>chemlab_<wbr>tuttnauer_<wbr>3870elvd</code></b><br>MBZUAI/ChemLab-Assets</td>
      <td>Steam autoclave (Tuttnauer 3870ELV-D) — 立式高压蒸汽灭菌器Tuttnauer 3870ELV-D（85 L，冷却选件）<br>尺寸：0.731 × 0.555 × 1.000 m<br>控件：chamber_lid、button_start、button_select、gauge_pointer、main_switch</td>
    </tr>
    <tr>
      <td width="260" align="center"><img src="asset_previews/chemlab_uic_kdl1basic.png" width="240" alt="chemlab_uic_kdl1basic"></td>
      <td width="240"><b><code>chemlab_<wbr>uic_<wbr>kdl1basic</code></b><br>MBZUAI/ChemLab-Assets</td>
      <td>Short-path wiped-film molecular still (UIC KDL1 Basic) — UIC KDL1 Basic 刮膜短程分子蒸馏装置<br>尺寸：0.900 × 0.420 × 1.200 m<br>控件：wiper_rotor、distillate_valve、concentrate_valve</td>
    </tr>
    <tr>
      <td width="260" align="center"><img src="asset_previews/chemlab_ultrafast_helios.png" width="240" alt="chemlab_ultrafast_helios"></td>
      <td width="240"><b><code>chemlab_<wbr>ultrafast_<wbr>helios</code></b><br>MBZUAI/ChemLab-Assets</td>
      <td>Femtosecond transient absorption spectrometer (Ultrafast Systems HELIOS) — Ultrafast Systems HELIOS 飞秒瞬态吸收光谱仪<br>尺寸：1.500 × 0.850 × 0.660 m<br>控件：sample_cover、sample_x、sample_y、delay_carriage</td>
    </tr>
    <tr>
      <td width="260" align="center"><img src="asset_previews/chemlab_vacuubrand_pc3001_vario_select.png" width="240" alt="chemlab_vacuubrand_pc3001_vario_select"></td>
      <td width="240"><b><code>chemlab_<wbr>vacuubrand_<wbr>pc3001_<wbr>vario_<wbr>select</code></b><br>MBZUAI/ChemLab-Assets</td>
      <td>Chemistry vacuum pumping unit (VACUUBRAND PC 3001 VARIO select) — 化学耐腐蚀真空工作站<br>尺寸：0.306 × 0.303 × 0.400 m<br>控件：gas_ballast</td>
    </tr>
    <tr>
      <td width="260" align="center"><img src="asset_previews/chemlab_vaisala_dmt152.png" width="240" alt="chemlab_vaisala_dmt152"></td>
      <td width="240"><b><code>chemlab_<wbr>vaisala_<wbr>dmt152</code></b><br>MBZUAI/ChemLab-Assets</td>
      <td>Trace-moisture dew-point transmitter (Vaisala DMT152) — 微量水露点变送器Vaisala DRYCAP DMT152（ISO G1/2"）<br>尺寸：0.128 × 0.033 × 0.030 m<br>控件：transport_cap</td>
    </tr>
    <tr>
      <td width="260" align="center"><img src="asset_previews/chemlab_velp_udk159.png" width="240" alt="chemlab_velp_udk159"></td>
      <td width="240"><b><code>chemlab_<wbr>velp_<wbr>udk159</code></b><br>MBZUAI/ChemLab-Assets</td>
      <td>Automatic Kjeldahl distillation & titration unit (VELP UDK 159) — VELP UDK159自动蒸汽蒸馏滴定仪<br>尺寸：0.389 × 0.417 × 0.780 m<br>控件：tube_holder、door、lever</td>
    </tr>
    <tr>
      <td width="260" align="center"><img src="asset_previews/chemlab_vici_euta_2sd6mwe.png" width="240" alt="chemlab_vici_euta_2sd6mwe"></td>
      <td width="240"><b><code>chemlab_<wbr>vici_<wbr>euta_<wbr>2sd6mwe</code></b><br>MBZUAI/ChemLab-Assets</td>
      <td>Multi-position gas stream-selection valve (VICI Valco EUTA-2SD6MWE) — 多路气体自动切换阀 — VICI Valco EUTA-2SD6MWE（6位，2 inch隔热杆）<br>尺寸：0.234 × 0.175 × 0.105 m<br>控件：rotor_index、manual_remote_key_up、manual_remote_key_home、manual_remote_key_down</td>
    </tr>
    <tr>
      <td width="260" align="center"><img src="asset_previews/chemlab_wtw_oxitopi.png" width="240" alt="chemlab_wtw_oxitopi"></td>
      <td width="240"><b><code>chemlab_<wbr>wtw_<wbr>oxitopi</code></b><br>MBZUAI/ChemLab-Assets</td>
      <td>Respirometric BOD system (WTW (Xylem) OxiTop-i) — 生化需氧量呼吸测定系统WTW OxiTop-i IS 6（6测头、PF 600瓶、IS 6感应搅拌台）<br>尺寸：0.265 × 0.197 × 0.256 m<br>控件：magnet_rotor_1、head_1、head_1_key_m、head_1_key_enter、head_1_key_nav 等 30 项</td>
    </tr>
    <tr>
      <td width="260" align="center"><img src="asset_previews/chemlab_wyatt_eclipseaf4.png" width="240" alt="chemlab_wyatt_eclipseaf4"></td>
      <td width="240"><b><code>chemlab_<wbr>wyatt_<wbr>eclipseaf4</code></b><br>MBZUAI/ChemLab-Assets</td>
      <td>Asymmetric-flow field-flow fractionation (AF4) system (Wyatt Technology Eclipse AF4) — 非对称流场流分离仪 Wyatt Technology Eclipse AF4（控制单元+长分析通道）<br>尺寸：0.496 × 0.640 × 0.250 m<br>控件：channel_top</td>
    </tr>
    <tr>
      <td width="260" align="center"><img src="asset_previews/chemlab_ziath_dp5_mirage_2023.png" width="240" alt="chemlab_ziath_dp5_mirage_2023"></td>
      <td width="240"><b><code>chemlab_<wbr>ziath_<wbr>dp5_<wbr>mirage_<wbr>2023</code></b><br>MBZUAI/ChemLab-Assets</td>
      <td>2D-barcode rack reader (Azenta Ziath DP5 Mirage) — 样品管二维条码读架仪<br>尺寸：0.208 × 0.135 × 0.121 m<br>控件：rack_lift</td>
    </tr>
    <tr>
      <td width="260" align="center"><img src="asset_previews/chemlab_zwick_hit5p.png" width="240" alt="chemlab_zwick_hit5p"></td>
      <td width="240"><b><code>chemlab_<wbr>zwick_<wbr>hit5p</code></b><br>MBZUAI/ChemLab-Assets</td>
      <td>Pendulum impact tester (ZwickRoell HIT5P) — ZwickRoell HIT5P 摆锤冲击试验机<br>尺寸：0.680 × 0.429 × 0.684 m<br>控件：pendulum、latch、shield、power_switch</td>
    </tr>
    <tr>
      <td width="260" align="center"><img src="asset_previews/chemlab_zwick_mflow.png" width="240" alt="chemlab_zwick_mflow"></td>
      <td width="240"><b><code>chemlab_<wbr>zwick_<wbr>mflow</code></b><br>MBZUAI/ChemLab-Assets</td>
      <td>Melt flow indexer (ZwickRoell Mflow) — ZwickRoell Mflow 熔体流动速率仪<br>尺寸：0.479 × 0.524 × 0.548 m<br>控件：cutter、piston、sensor_arm、power_switch</td>
    </tr>
    <tr>
      <td width="260" align="center"><img src="asset_previews/crystalgen_pipette.png" width="240" alt="crystalgen_pipette"></td>
      <td width="240"><b><code>crystalgen_<wbr>pipette</code></b><br>battery-lab</td>
      <td>Crystalgen R3 10–100 microliter manual pipette 移液枪</td>
    </tr>
    <tr>
      <td width="260" align="center"><img src="asset_previews/hermle_z32hk.png" width="240" alt="hermle_z32hk"></td>
      <td width="240"><b><code>hermle_<wbr>z32hk</code></b><br>battery-lab</td>
      <td>HERMLE Z 32 HK centrifuge with two indexed simulation wells 离心机</td>
    </tr>
    <tr>
      <td width="260" align="center"><img src="asset_previews/msk110_crimper.png" width="240" alt="msk110_crimper"></td>
      <td width="240"><b><code>msk110_<wbr>crimper</code></b><br>battery-lab</td>
      <td>MSK-110 coin-cell crimper 封口机 压合机<br>控件：press_valve、press_handle<br>交互点：press_place、press_pickup</td>
    </tr>
    <tr>
      <td width="260" align="center"><img src="asset_previews/o6_msk110_press.png" width="240" alt="o6_msk110_press"></td>
      <td width="240"><b><code>o6_<wbr>msk110_<wbr>press</code></b><br>cell-cycle</td>
      <td>MSK-110 manual hydraulic coin-cell crimper with relief valve 扣式电池手动液压封口机</td>
    </tr>
    <tr>
      <td width="260" align="center"><img src="asset_previews/o6_pipette_r3.png" width="240" alt="o6_pipette_r3"></td>
      <td width="240"><b><code>o6_<wbr>pipette_<wbr>r3</code></b><br>cell-cycle</td>
      <td>Crystalgen R3 pipette with fitted tip for 100 uL electrolyte dosing 移液枪与吸头</td>
    </tr>
    <tr>
      <td width="260" align="center"><img src="asset_previews/scientz_cleaner.png" width="240" alt="scientz_cleaner"></td>
      <td width="240"><b><code>scientz_<wbr>cleaner</code></b><br>battery-lab</td>
      <td>SCIENTZ SB-5200DTD ultrasonic bath with physical dial and basket 超声清洗仪<br>控件：uc_cap_right、uc_cap_left<br>交互点：uc_basket、uc_loading_site</td>
    </tr>
    <tr>
      <td width="260" align="center"><img src="asset_previews/xs205_balance.png" width="240" alt="xs205_balance"></td>
      <td width="240"><b><code>xs205_<wbr>balance</code></b><br>battery-lab</td>
      <td>XS205 analytical balance with sliding right glass door 分析天平</td>
    </tr>
  </tbody>
</table>
