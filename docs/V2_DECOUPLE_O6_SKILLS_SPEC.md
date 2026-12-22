# Nexus V2 Decoupling Specification — Scene/Skill Separation & Executable Linker Hand O6 Skills

## 1. Goal

Eliminate the artificial coupling between **Scenes (`library/scenes/`)** and **Skills (`nexus/skills/`)** so that:

1. **A `scene.yaml` describes ONLY the physical stage** (`robot`, `objects`, `instruments`, `placement`, `cameras`, `description`) — `plugin`, `goal`, and `steps` are strictly optional.
2. **`EpisodeRunner` (`nexus/runtime/runner.py`) is completely robot-agnostic**: it looks up a `RobotAdapter` from a new **Robot Adapter Registry (`nexus/robots/registry.py`)** rather than hardcoding `if scene.robot != "franka_panda"`.
3. **Every Linker Hand O6 dexterous skill in `nexus/skills/dexterous_o6.py` has a real, scene-agnostic `execute(ctx, **params)` and `verify(evidence, **params)` implementation** built on `o6_hand.py` and the real official `assets/linkerhand_o6/linkerhand_o6_right.xml` meshes — NO `raise RuntimeError(...)` stubs, NO hardcoded world coordinates, NO `<weld>` cheats, NO object `qpos` teleportation!
4. **Two pure, decoupled, zero-plugin, zero-steps scenes** prove the SAME `dexterous_o6` skills run across completely different stages purely from natural language:
   - **`o6_coin_cell_stage`**: Built-in 6-DOF carrier + real official `assets/linkerhand_o6/linkerhand_o6_right.xml` + real coin-cell bottom case (`case_shell`) + real first wafer (`separator` / `white_disc`) + real `MSK-110` press.
     - Pure NL: `"请调用 o6_coin_cell_stage 场景，用灵巧手 O6 把第一片隔膜夹起来放进电池外壳里面"`
     - Dynamically plans & executes `o6_precision_pinch_place(object="separator", target="case_shell", hand="right")` in real MuJoCo 4.2 → passes independent physical acceptance → exports MP4 + verified LeRobot v3.0!
   - **`o6_cleaner_stage`**: Built-in 6-DOF carrier + real official `assets/linkerhand_o6/linkerhand_o6_right.xml` + real `SCIENTZ SB-5200DTD` ultrasonic cleaner (`assets/battery-lab/ultrasonic_cleaner.xml`) + `cleaning_part`.
     - Pure NL: `"请调用 o6_cleaner_stage 场景，用灵巧手 O6 把清洗练习件放进超声清洗仪网篮并拧动定时旋钮"`
     - Dynamically plans & executes `o6_precision_pinch_place(object="cleaning_part", target="uc_basket", hand="right")` + `o6_finger_twist_and_press(target="uc_cap_right", hand="right", action="twist_ccw", value=1)` in real MuJoCo 4.2 → passes independent physical acceptance → exports MP4 + verified LeRobot v3.0!

---

## 2. Architecture Changes Required

### 2.1 Robot Adapter Registry (`nexus/robots/registry.py` + `nexus/robots/g2_o6.py`)
- Create `nexus/robots/registry.py` with `register_robot_adapter(robot_ids)` and `get_robot_adapter(robot_id)`.
- Register `FrankaPandaAdapter` for `("franka_panda",)`.
- Create `nexus/robots/g2_o6.py` implementing `G2O6Adapter(RobotAdapter)` registered for `("linkerhand_o6_arm", "g2_o6", "g2crsb_o6_v2")`:
  - Uses `o6_hand.py` (`o6_grip_targets`, `o6_actuator_names`, `o6_thumb_and_opposing_contacts`, `O6_PROFILES`) for real 6-active-DOF Linker Hand O6 finger control (preserving official `1.86x` / `0.89x` `<equality>` mimic tendons!).
  - Supports BOTH:
    1. A self-contained **6-DOF wrist carrier + real official `assets/linkerhand_o6/linkerhand_o6_right.xml`** robot asset (`library/assets/robots/linkerhand_o6_arm/asset.yaml` + programmatic builder/XML referencing `assets/linkerhand_o6/linkerhand_o6_right.xml` & its real OBJ meshes) so full dexterous-hand physics runs anywhere without private G2 packs;
    2. Full 7-DOF G2 arm + Linker O6 (`g2_o6` / `g2crsb_o6_v2`) via `mj_jacSite` damped-LS IK when full G2 scenes are loaded.
  - Exposes clean robot-agnostic dexterous methods used by `dexterous_o6.py`:
    - `move_palm(pos, quat=None, hand="right", duration=0.7)`
    - `set_hand_profile(profile, closure, hand="right", duration=0.3)` (using `o6_hand.o6_grip_targets`)
    - `pinch_object(object_name, hand="right")` (pure frictional contact verified via thumb + opposing finger contact force > 0.05 N — NO `<weld>`!)
    - `release_hand(hand="right")`
    - `twist_target(target_name, direction="ccw", turns=1, hand="right")`
    - `press_target(target_name, hand="right")`
    - `wait(seconds)`

### 2.2 Decoupled `EpisodeRunner` (`nexus/runtime/runner.py`)
- Remove the hardcoded `if scene.robot != "franka_panda"` check.
- Look up the adapter via `get_robot_adapter(scene.robot)`.
- Record 50 Hz synchronized frames (including live `positions`, `contacts`, `qpos`, `ctrl`, `state`, `action`, `finger_bodies` / `thumb_bodies` / `opposing_bodies`) cleanly for ANY registered robot adapter.
- Keep `if scene.plugin:` working 100% unchanged for all legacy scenes (`battery_*`, `g2_o6_cell_cycle`, `phone_in_box`, etc.) so **ZERO existing tests break**.

### 2.3 Real Executable `nexus/skills/dexterous_o6.py`
- Replace all `raise RuntimeError(...)` stubs with real, scene-agnostic `execute(ctx, **params)` and `verify(evidence, **params)` methods that read live body/geom positions from `ctx.data` and `ctx.meta`:
  - `O6PrecisionPinchPlace` (`o6_precision_pinch_place`): works on ANY manipulable `object` and ANY `target` (e.g., `case_shell`, `uc_basket`, `table`, etc.). Verifies bilateral thumb + opposing finger pinch during transport, target placement contact/containment, release, and final stability.
  - `O6FingerTwistAndPress` (`o6_finger_twist_and_press`): works on ANY rotary dial/valve (`uc_cap_right`, `release_valve`, etc.). Verifies physical finger contact on the target and measurable joint rotation / axial travel.
  - `O6TweezerGraspPark`, `O6TweezerMicroManipulate`, `O6BimanualPipetteDose`, `O6PowerGraspLever`: real implementations delegating to `ctx.robot` using live poses from `ctx.data` (no hardcoded coordinates, no stub crashes).

### 2.4 Dynamic NL-to-Skill Planning for Pure Stages (`nexus/planning/nl_compiler.py`)
- When a `SceneSpec` has `plugin == ""` and `steps == []` (a pure decoupled stage!):
  - `NLCompiler._offline(scene, instruction, params)` dynamically selects and orders compatible skills from `SkillRegistry` based on the natural-language instruction, the scene's available `objects` / `instruments`, and the robot's `capabilities`!
  - Must handle at least:
    - Stacking / placing one object onto or into another (for both `franka_panda` and `linkerhand_o6_arm`/`g2_o6`)
    - Picking a coin-cell wafer (`separator`, `graphite_layer`, `zinc_sheet`, etc.) and placing it inside `case_shell` using `o6_precision_pinch_place`
    - Loading `cleaning_part` into `uc_basket` / `scientz_cleaner` and twisting/pressing the cleaner dial (`uc_cap_right`) using `o6_precision_pinch_place` + `o6_finger_twist_and_press`
    - Rejecting negated or impossible instructions cleanly.

### 2.5 Built-in Pure Decoupled Scenes & Catalog Update
- Create `library/assets/robots/linkerhand_o6_arm/asset.yaml` (capabilities: `["manipulation", "dexterous_o6"]`, cameras: `["workcell", "wrist"]`).
- Create two pure decoupled scenes (**NO `plugin`, NO `steps`, NO hardcoded task goal lock**):
  1. `library/scenes/o6_coin_cell_stage/scene.yaml` (robot: `linkerhand_o6_arm`, objects: `[case_shell, separator]`, instruments: `[msk110_crimper]`, tabletop placement)
  2. `library/scenes/o6_cleaner_stage/scene.yaml` (robot: `linkerhand_o6_arm`, objects: `[cleaning_part]`, instruments: `[scientz_cleaner]`, tabletop placement)
- Render crisp panoramic previews `docs/scene_previews/o6_coin_cell_stage.png` and `docs/scene_previews/o6_cleaner_stage.png` and regenerate `docs/SCENE_CATALOG.md`.
- Update `docs/USER_GUIDE.md` with a concise section documenting the Scene-Skill Decoupling design.

---

## 3. Hard Verification Criteria (Must All Pass)

1. `.venv/bin/pytest -q` passes with **0 failures** across ALL existing tests (125+) AND new `tests/test_decoupled_o6_skills.py`.
2. `tests/test_decoupled_o6_skills.py` proves:
   - Neither `o6_coin_cell_stage/scene.yaml` nor `o6_cleaner_stage/scene.yaml` specifies `plugin` or `steps`!
   - Pure NL (`--instruction` only, NO `--scene`) dynamically resolves the scene AND dynamically plans the `dexterous_o6` skill calls.
   - **Real MuJoCo 4.2 pure-friction Linker Hand O6 physics** (NO `<weld>`, NO object `qpos` teleportation; actuator-command-only replay reproduces the object motion!) succeeds on BOTH `o6_coin_cell_stage` (first wafer `separator` pinched by real Linker Hand O6 and placed into `case_shell`) AND `o6_cleaner_stage` (`cleaning_part` pinched by real Linker Hand O6 into `uc_basket` + dial twisted by real O6 finger contact!).
   - Both runs export valid MP4 videos and verified LeRobot v3.0 datasets.
3. Run both live CLI commands and save outputs to `results/o6-decoupled-cell` and `results/o6-decoupled-cleaner` so the user can immediately watch both MP4s!
