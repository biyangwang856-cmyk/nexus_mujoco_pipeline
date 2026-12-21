# Nexus MuJoCo Pipeline V2 — Three-Library Architecture Refactor Specification

## 1. Objective

Refactor `nexus_mujoco_pipeline` from tightly coupled root-level scripts into a clean, modular, plugin-driven Python package (`nexus/`) centered around **Three User-Facing Libraries** and a **Four-Layer Decoupled Pipeline**, so that:

1. Users and teammates have crystal-clear, self-service contracts for:
   - **Asset Library (`library/assets/`)**: How to format, register, validate, and query robots, objects (including primitive white-box geometry), and instruments.
   - **Skill Library (`nexus/skills/` + plugins)**: How to register new skills with `@register_skill` without touching core planner/runner code.
   - **Scene Library (`library/scenes/`)**: How to save, build (with deterministic or randomized non-overlapping layouts), validate, and run scenes.
2. **Built-in Franka Emika Panda + Red-on-Blue Cube Stacking** works completely end-to-end in real MuJoCo physics (pure frictional grasp, NO `<weld>` / `qpos` teleport cheats), including randomized tabletop placement, independent acceptance verification, RGB + Depth + Segmentation rendering, and LeRobot v3.0 export.
3. **Existing Battery Lab 5 Subtasks** (`ultrasonic_clean`, `xs205_weigh`, `pipette_transfer`, `centrifuge_tube`, `assemble_crimp_cell`) + `shared_bench` are cleanly migrated into the Three-Library + Plugin architecture (`nexus/plugins/battery_lab/`), reusing the real `assets/battery-lab/` assets imported from `battery-lab-mujoco` without losing any existing physical acceptance or legacy compatibility.
4. **Standard Extension Interfaces** are cleanly defined (with typed schemas, ABCs, and unit-tested contracts) for the 4-person team's upcoming modules:
   - External/real-robot trajectory ingestion → LeRobot v3.0 (`nexus/data/ingest_interface.py`)
   - Object-centric MimicGen-style trajectory augmentation (`nexus/data/augment_interface.py`)
   - Decoupled photorealistic / generative video rendering (`nexus/rendering/photoreal_interface.py`)

---

## 2. Target Directory Structure

```text
nexus_mujoco_pipeline/
├── pyproject.toml                        # Editable install & `nexus` console script
├── docs/
│   ├── V2_ARCHITECTURE_REFACTOR_SPEC.md
│   └── USER_GUIDE.md                     # Clear guide: register asset / register skill / save & run scene
├── library/                              # Three-Library declarative data & built-in assets
│   ├── assets/
│   │   ├── robots/
│   │   │   ├── franka_panda/             # Built-in self-contained 7-DOF Franka Panda MJCF + asset.yaml
│   │   │   └── g2crsb90d/                # Registered G2 robot metadata + asset.yaml
│   │   ├── objects/
│   │   │   ├── red_cube/asset.yaml       # Primitive white-box object (4cm red cube)
│   │   │   ├── blue_cube/asset.yaml      # Primitive white-box object (4cm blue cube)
│   │   │   └── battery_lab/              # cleaning_part, weighing_part, pipette_tip, sample_tube,
│   │   │                                 # case_shell, graphite_layer, separator, zinc_sheet, spring_washer
│   │   └── instruments/
│   │       └── battery_lab/              # scientz_cleaner, xs205_balance, crystalgen_pipette,
│   │                                     # hermle_z32hk, msk110_crimper (pointing to assets/battery-lab/)
│   └── scenes/
│       ├── franka_red_blue_stack/scene.yaml
│       ├── battery_ultrasonic_clean/scene.yaml
│       ├── battery_xs205_weigh/scene.yaml
│       ├── battery_pipette_transfer/scene.yaml
│       ├── battery_centrifuge_tube/scene.yaml
│       ├── battery_assemble_crimp_cell/scene.yaml
│       └── battery_shared_bench/scene.yaml
├── nexus/
│   ├── __init__.py
│   ├── cli.py                            # `nexus asset|skill|scene|run|platform`
│   ├── core/
│   │   ├── __init__.py
│   │   ├── contracts.py                  # AssetSpec, SkillSpec, SceneSpec, SkillPlan, EpisodeBundle, AcceptanceReport
│   │   ├── asset_registry.py             # AssetRegistry: discover, get, list, search, register, validate
│   │   ├── skill_registry.py             # BaseSkill, @register_skill, SkillRegistry, symbolic precondition validator
│   │   └── scene_registry.py             # SceneRegistry: discover, get, list, save, create_from_spec
│   ├── robots/
│   │   ├── __init__.py
│   │   ├── base.py                       # RobotAdapter ABC (IK, joint control, gripper, camera names, capabilities)
│   │   ├── franka_panda.py               # Working 7-DOF Franka Panda + parallel gripper MuJoCo controller (damped-LS IK)
│   │   └── g2_crsb90d.py                 # G2 adapter bridging existing vendor/antigravity & lab controllers
│   ├── scene_builder/
│   │   ├── __init__.py
│   │   ├── compiler.py                   # SceneSpec + AssetRegistry -> runnable MuJoCo scene.xml + scene_meta.json
│   │   └── gates.py                      # Anti-cheat & physical sanity gates (gravity, no weld, no interpenetration, settle stability)
│   ├── skills/
│   │   ├── __init__.py
│   │   ├── base.py                       # Re-export BaseSkill, ExecutionContext, EpisodeEvidence
│   │   └── atomic.py                     # Generic robot-agnostic skills: grasp, lift, move_held, place_on, place_in, release, retreat
│   ├── planning/
│   │   ├── __init__.py
│   │   └── nl_compiler.py                # Dynamic prompt from 3 registries -> Qwen API + deterministic offline parser fallback
│   ├── runtime/
│   │   ├── __init__.py
│   │   ├── runner.py                     # Unified EpisodeRunner executing SkillPlan via SkillRegistry + recording 50Hz trajectory/evidence
│   │   └── acceptance.py                 # Independent acceptance aggregator (sync check + skill verifiers + task verifiers)
│   ├── plugins/
│   │   ├── __init__.py
│   │   └── battery_lab/
│   │       ├── __init__.py               # Auto-registers battery lab skills & hooks on import
│   │       ├── assets_bridge.py          # Bridges real assets/battery-lab/ XMLs + verifies compilation & sha256
│   │       ├── contracts.py              # Clean wrapper over battery lab goals, work orders, params (timer_minutes, volume_ul, tube_slot, parts_order)
│   │       ├── skills.py                 # @register_skill wrappers for all 15 battery lab skills
│   │       └── acceptance.py             # Delegates to existing rigorous battery lab acceptance checks
│   ├── data/
│   │   ├── __init__.py
│   │   ├── lerobot_exporter.py           # Exports accepted episodes to LeRobot v3.0 (Parquet + MP4 + meta/info.json + control-spec.json + manifest)
│   │   ├── ingest_interface.py           # Standard ABC + schemas for external/real-robot data -> LeRobot v3.0
│   │   └── augment_interface.py          # Standard ABC + schemas for MimicGen-style trajectory augmentation + diversity hooks
│   └── rendering/
│       ├── __init__.py
│       ├── mujoco_renderer.py            # Offline RGB MP4 + synchronized Depth + Segmentation Mask exporter
│       └── photoreal_interface.py        # Standard ABC + schemas for PBR / Cosmos-Transfer photorealistic rendering
└── tests/
    ├── test_registries.py
    ├── test_franka_cube_stack.py
    ├── test_battery_lab_5stations.py
    └── test_interfaces_and_cli.py
```

**Important Backwards-Compatibility Rule:**
- Do NOT delete existing root-level legacy files (`lab_scene.py`, `advanced_lab_scene.py`, `lab_runner.py`, `advanced_lab_runner.py`, `lab_acceptance.py`, `lab_contracts.py`, `lab_vacuum.py`, `mujoco_runner.py`, `shared_bench*.py`, `vendor/`, etc.) that `battery_lab` plugin or `smoke.sh` still depend on. Instead, bridge and wrap them cleanly from `nexus/plugins/battery_lab/`, `nexus/robots/g2_crsb90d.py`, and `nexus/data/lerobot_exporter.py` so existing workflows never break while new code lives cleanly inside `nexus/` and `library/`.

---

## 3. Detailed Technical Requirements

### 3.1 Built-in Franka Emika Panda Robot & Real Contact Physics
- Build a clean, self-contained **Franka Emika Panda** MJCF inside `library/assets/robots/franka_panda/panda.xml` (7 revolute arm joints `panda_joint1..7` + 2 symmetric prismatic finger joints `panda_finger_joint1..2` with high-friction finger pads + `panda_tcp` site + `wrist` camera attached to hand + `workcell` overview camera).
- **Zero Cheating Rule**:
  - Gravity MUST be `[0, 0, -9.81]`.
  - Grasping `red_cube` MUST happen purely via MuJoCo frictional contact between the two closing Panda fingers and the cube (elliptic cone, `impratio>=10`, `condim=4`).
  - **NO `<weld>` equality constraints, NO `qpos` teleportation of objects during execution!**
- `FrankaPandaAdapter` (`nexus/robots/franka_panda.py`) implements:
  - Damped least-squares Jacobian IK (`mujoco.mj_jacSite`) with joint-limit clamping and smooth minimum-jerk / cosine joint-space interpolation;
  - Gripper open/close actuator control with contact-force verification;
  - Clean `move_ee(pos, quat_or_downward)` helper used by generic `atomic.py` skills.

### 3.2 Three-Library Contracts & Scene Anti-Cheat Gates
- **AssetRegistry (`nexus/core/asset_registry.py`)**:
  - Auto-discovers all `asset.yaml` files under `library/assets/`.
  - `register(source_dir, overwrite=False)` validates `asset.yaml`, compiles the asset in MuJoCo (generating primitive MJCF if `geometry.type == "primitive"`), runs a short gravity free-fall & settle check for `object` assets (rejecting zero-mass, exploding, or invalid assets), and copies/installs into `library/assets/<kind>s/<id>/`.
- **SkillRegistry (`nexus/core/skill_registry.py`)**:
  - `@register_skill` registers subclasses of `BaseSkill`.
  - `to_llm_catalog(robot_capabilities=None)` dynamically serializes registered skills, descriptions, parameter schemas, preconditions, and effects for LLM planning.
  - `validate_plan(plan, scene_spec, robot_capabilities)` performs symbolic precondition/effect checking and capability checking without task-specific `if/elif` spaghetti.
- **SceneRegistry (`nexus/core/scene_registry.py`) & SceneCompiler (`nexus/scene_builder/compiler.py`)**:
  - Compiles `scene.yaml` + `AssetRegistry` into a standalone runnable MuJoCo `scene.xml` + `scene_meta.json`.
  - Supports `placement.mode == "random_tabletop"` (seeded rejection sampling respecting `region_xy` and `min_clearance_m`) AND `placement.mode == "fixed"`.
  - `SceneGates.verify(scene_xml, scene_meta)` checks:
    1. Gravity is Earth downward (`~ -9.81` Z);
    2. No `<weld>` equality cheats on manipulable objects;
    3. Zero initial deep interpenetration between objects/table/robot;
    4. Short 0.4s gravity settle confirms every free object rests stably on its support surface without flying away or falling through the table.

### 3.3 Battery Lab 5-Station Plugin Migration (`nexus/plugins/battery_lab/`)
- All 5 battery lab subtasks MUST be registered through the new Three-Library + Plugin mechanism:
  1. `battery_ultrasonic_clean` (`ultrasonic_clean`) — `scientz_cleaner`, `cleaning_part` (`timer_minutes` 1–5)
  2. `battery_xs205_weigh` (`xs205_weigh`) — `xs205_balance`, `weighing_part`
  3. `battery_pipette_transfer` (`pipette_transfer`) — `crystalgen_pipette`, `pipette_tip` (`volume_ul` 10–100)
  4. `battery_centrifuge_tube` (`centrifuge_tube`) — `hermle_z32hk`, `sample_tube` (`tube_slot` 1–2, `cycle_program` `DEMO-01`)
  5. `battery_assemble_crimp_cell` (`assemble_crimp_cell`) — `msk110_crimper`, 5 coin-cell layers (`case_shell`, `graphite_layer`, `separator`, `zinc_sheet`, `spring_washer`, custom `parts_order`)
- `assets_bridge.py` MUST verify and compile the real `assets/battery-lab/` XML files imported from `battery-lab-mujoco` (`ultrasonic_cleaner.xml`, `balance.xml`, `pipette.xml`, `advanced/instruments/z32hk/scene.xml`, `advanced/instruments/press.xml`, `advanced/cell/*.xml`) in real MuJoCo (`mujoco.MjModel.from_xml_string`), verifying every instrument & part asset loads cleanly!

### 3.4 Data, Rendering & Extension Interfaces
- `nexus/data/lerobot_exporter.py`: Exports accepted Franka (and G2) episodes to standard **LeRobot v3.0** (`data/chunk-000/file-000.parquet`, `videos/observation.images.<cam>/chunk-000/file-000.mp4`, `meta/info.json`, `meta/tasks.parquet`, `meta/episodes/chunk-000/file-000.parquet`, `meta/stats.json`, `control-spec.json`, `files-manifest.json`), reusing `vendor/platform/lerobot_v3.py` & `lerobot_layout.py`, and verifies MP4 frame count + Parquet schema/row counts!
- `nexus/rendering/mujoco_renderer.py`: Renders RGB MP4s AND exports synchronized Depth (`.npy` float32 meters) and Segmentation Mask (`.npy` int32 geom/body IDs) for downstream photorealistic/Cosmos-Transfer rendering.
- `nexus/data/ingest_interface.py`, `nexus/data/augment_interface.py`, `nexus/rendering/photoreal_interface.py`: Define clean, typed ABCs + dataclasses + registry hooks so teammates can drop in implementations without modifying core code.

---

## 4. Verification Criteria (Must All Pass)

Use `.venv/bin/python` and `.venv/bin/pytest` (Python 3.12, `mujoco==4.2.0`, `numpy`, `scipy`, `pyyaml`, `pyarrow`, `av`, `pillow`, `pytest`).

1. `.venv/bin/pytest -q` passes with **0 failures**.
2. `tests/test_franka_cube_stack.py` proves end-to-end across **at least 3 different random seeds**:
   - NL/SceneSpec → compiled MuJoCo scene passes all `SceneGates`
   - Franka Panda executes `grasp -> lift -> place_on -> retreat` purely via frictional contact
   - Independent acceptance confirms `red_cube` is resting stably on top of `blue_cube` (`z_red > z_blue`, active contact, released, stable)
   - RGB + Depth + Segmentation buffers are produced
   - Valid LeRobot v3.0 dataset is exported and readable via `pyarrow` + `av` with exact frame-count alignment
3. `tests/test_battery_lab_5stations.py` proves all 5 battery lab subtasks:
   - All 5 scenes, 5 instruments, 9 objects, and 15 skills are discoverable via `SceneRegistry`, `AssetRegistry`, and `SkillRegistry`
   - Real `assets/battery-lab/` XML models compile cleanly in MuJoCo 4.2 via `assets_bridge`
   - Plan validation, parameter checks (`timer_minutes`, `volume_ul`, `tube_slot`, `parts_order`), and acceptance wiring pass
4. CLI smoke checks pass:
   - `.venv/bin/python -m nexus.cli asset list`
   - `.venv/bin/python -m nexus.cli skill list`
   - `.venv/bin/python -m nexus.cli scene list`
   - `.venv/bin/python -m nexus.cli run --scene franka_red_blue_stack --instruction "使用franka机械臂，将桌面上的红色方块放在蓝色方块上" --seed 42 --output /tmp/nexus_v2_smoke`
