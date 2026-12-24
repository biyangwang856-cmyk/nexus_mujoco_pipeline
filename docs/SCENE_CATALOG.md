# Nexus V3 场景库手册（Scene Catalog）

> **维护约定**：本手册记录 `library/scenes/` 中全部已注册场景。每次通过 `nexus scene save` 或 `SceneRegistry.save()` 注册新场景时，系统会自动刷新本文件；也可随时运行 `.venv/bin/python -m nexus.cli scene catalog` 重新生成。

当前已注册场景总数：**15**

<table>
  <thead>
    <tr>
      <th width="300" align="center">场景全景图</th>
      <th width="240" align="left">场景代号</th>
      <th align="left">包含资产（机器人 / 仪器 / 物体）</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td width="300" align="center"><img src="scene_previews/battery_assemble_crimp_cell.png" width="280" alt="battery_assemble_crimp_cell"></td>
      <td width="240"><b><code>battery_assemble_crimp_cell</code></b><br>G2 workcell with a coin-cell shell, loose layers and an MSK-110 crimper.</td>
      <td>机器人：g2crsb90d<br>仪器：msk110_crimper<br>物体：case_shell、graphite_layer、separator、zinc_sheet、spring_washer</td>
    </tr>
    <tr>
      <td width="300" align="center"><img src="scene_previews/battery_centrifuge_tube.png" width="280" alt="battery_centrifuge_tube"></td>
      <td width="240"><b><code>battery_centrifuge_tube</code></b><br>G2 workcell with a HERMLE centrifuge and sample tube.</td>
      <td>机器人：g2crsb90d<br>仪器：hermle_z32hk<br>物体：sample_tube</td>
    </tr>
    <tr>
      <td width="300" align="center"><img src="scene_previews/battery_pipette_transfer.png" width="280" alt="battery_pipette_transfer"></td>
      <td width="240"><b><code>battery_pipette_transfer</code></b><br>G2 workcell with a Crystalgen pipette and detachable tip.</td>
      <td>机器人：g2crsb90d<br>仪器：crystalgen_pipette<br>物体：pipette_tip</td>
    </tr>
    <tr>
      <td width="300" align="center"><img src="scene_previews/battery_shared_bench.png" width="280" alt="battery_shared_bench"></td>
      <td width="240"><b><code>battery_shared_bench</code></b><br>Shared G2 bench with five stations for cleaning, weighing, pipetting, centrifugation and crimping.</td>
      <td>机器人：g2crsb90d<br>仪器：scientz_cleaner、xs205_balance、crystalgen_pipette、hermle_z32hk、msk110_crimper<br>物体：cleaning_part、weighing_part、pipette_tip、sample_tube、case_shell、graphite_layer、separator、zinc_sheet、spring_washer</td>
    </tr>
    <tr>
      <td width="300" align="center"><img src="scene_previews/battery_ultrasonic_clean.png" width="280" alt="battery_ultrasonic_clean"></td>
      <td width="240"><b><code>battery_ultrasonic_clean</code></b><br>G2 workcell with a SCIENTZ ultrasonic bath and practice block.</td>
      <td>机器人：g2crsb90d<br>仪器：scientz_cleaner<br>物体：cleaning_part</td>
    </tr>
    <tr>
      <td width="300" align="center"><img src="scene_previews/battery_xs205_weigh.png" width="280" alt="battery_xs205_weigh"></td>
      <td width="240"><b><code>battery_xs205_weigh</code></b><br>G2 workcell with an XS205 balance and weighing sample.</td>
      <td>机器人：g2crsb90d<br>仪器：xs205_balance<br>物体：weighing_part</td>
    </tr>
    <tr>
      <td width="300" align="center"><img src="scene_previews/franka_chemlab_bench.png" width="280" alt="franka_chemlab_bench"></td>
      <td width="240"><b><code>franka_chemlab_bench</code></b><br>Franka Panda 化学实验工作台，配有 MBZUAI ChemLab-Assets 分析天平（XPR204E）、磁力加热搅拌器（IKA Plate RCT）和样品方块</td>
      <td>机器人：franka_panda<br>仪器：chemlab_mt_xpr204e、chemlab_ika_plate_rctdigital<br>物体：red_cube</td>
    </tr>
    <tr>
      <td width="300" align="center"><img src="scene_previews/franka_cleaner_stage.png" width="280" alt="franka_cleaner_stage"></td>
      <td width="240"><b><code>franka_cleaner_stage</code></b><br>Franka Panda, SCIENTZ SB-5200DTD cleaner and a 25 g practice block.</td>
      <td>机器人：franka_panda<br>仪器：scientz_cleaner<br>物体：cleaning_block_36mm（实例 cleaning_part）</td>
    </tr>
    <tr>
      <td width="300" align="center"><img src="scene_previews/franka_tabletop_cubes.png" width="280" alt="franka_tabletop_cubes"></td>
      <td width="240"><b><code>franka_tabletop_cubes</code></b><br>Franka Panda workcell with two free cubes on a table.</td>
      <td>机器人：franka_panda<br>物体：red_cube、blue_cube</td>
    </tr>
    <tr>
      <td width="300" align="center"><img src="scene_previews/g2_o6_cell_cycle.png" width="280" alt="g2_o6_cell_cycle"></td>
      <td width="240"><b><code>g2_o6_cell_cycle</code></b><br>G2 双臂与双 Linker O6 灵巧手工作台，配有扣式电池零件、四槽夹具、移液器和压封机</td>
      <td>机器人：g2_o6<br>仪器：o6_msk110_press、o6_pipette_r3<br>物体：o6_tweezers、o6_coin_case、o6_separator、o6_metal_spacer、o6_cell_cap、o6_four_slot_jig</td>
    </tr>
    <tr>
      <td width="300" align="center"><img src="scene_previews/g2_o6_ultrasonic_clean.png" width="280" alt="g2_o6_ultrasonic_clean"></td>
      <td width="240"><b><code>g2_o6_ultrasonic_clean</code></b><br>G2 双臂与双 Linker Hand O6 灵巧手工作台，配有 SCIENTZ SB-5200DTD 超声清洗仪和清洗练习件</td>
      <td>机器人：g2_o6<br>仪器：scientz_cleaner<br>物体：cleaning_part</td>
    </tr>
    <tr>
      <td width="300" align="center"><img src="scene_previews/g2_o6_v2_centrifuge.png" width="280" alt="g2_o6_v2_centrifuge"></td>
      <td width="240"><b><code>g2_o6_v2_centrifuge</code></b><br>G2_crsB_o6_v2 双灵巧手工作台，配有 HERMLE Z 32 HK 离心机和样品管</td>
      <td>机器人：g2crsb_o6_v2<br>仪器：hermle_z32hk<br>物体：sample_tube</td>
    </tr>
    <tr>
      <td width="300" align="center"><img src="scene_previews/g2_o6_v2_crimp.png" width="280" alt="g2_o6_v2_crimp"></td>
      <td width="240"><b><code>g2_o6_v2_crimp</code></b><br>G2_crsB_o6_v2 双灵巧手工作台，配有扣式电池零件和 MSK-110 压封机</td>
      <td>机器人：g2crsb_o6_v2<br>仪器：msk110_crimper<br>物体：case_shell、graphite_layer、separator、zinc_sheet、spring_washer</td>
    </tr>
    <tr>
      <td width="300" align="center"><img src="scene_previews/o6_cleaner_stage.png" width="280" alt="o6_cleaner_stage"></td>
      <td width="240"><b><code>o6_cleaner_stage</code></b><br>Linker Hand O6 超声清洗工作台，配有 SCIENTZ SB-5200DTD、网篮、定时旋钮和清洗练习件</td>
      <td>机器人：linkerhand_o6_arm<br>仪器：scientz_cleaner<br>物体：cleaning_part</td>
    </tr>
    <tr>
      <td width="300" align="center"><img src="scene_previews/o6_coin_cell_stage.png" width="280" alt="o6_coin_cell_stage"></td>
      <td width="240"><b><code>o6_coin_cell_stage</code></b><br>Linker Hand O6 扣式电池工作台，配有底壳、隔膜、精密镊子、镊子支架和 MSK-110 压封机</td>
      <td>机器人：linkerhand_o6_arm<br>仪器：msk110_crimper、blab_tweezers<br>物体：case_shell、separator</td>
    </tr>
  </tbody>
</table>
