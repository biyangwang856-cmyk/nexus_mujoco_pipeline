"""Real Franka Emika Panda + real SCIENTZ SB-5200DTD ultrasonic cleaner plugin."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict
import json
from pathlib import Path
import shutil
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np

from nexus import ROOT
from nexus.core.asset_registry import AssetRegistry
from nexus.core.contracts import AcceptanceReport, EpisodeBundle, SceneSpec, SkillPlan
from nexus.core.skill_registry import ExecutionContext, SkillRegistry
from nexus.robots.franka_panda import FrankaPandaAdapter
from nexus.runtime.runner import _observe

CLEANER_XML = (ROOT / "assets/battery-lab/ultrasonic_cleaner.xml").resolve()
PANDA_XML = (ROOT / "library/assets/robots/franka_panda/panda.xml").resolve()


def make_plan(scene: SceneSpec, instruction: str = "", **params) -> SkillPlan:
    values = {**deepcopy(scene.params), **params}
    return SkillPlan(scene.goal, deepcopy(scene.steps), values, instruction)


def validate_plan(plan: SkillPlan, scene: SceneSpec) -> bool:
    if scene.robot != "franka_panda":
        raise ValueError("franka_cleaner requires franka_panda")
    return True


def _section(root: ET.Element, tag: str) -> ET.Element:
    node = root.find(tag)
    return node if node is not None else ET.SubElement(root, tag)


def build_scene(scene: SceneSpec, output: Path, seed: int, plan: SkillPlan) -> tuple[Path, dict]:
    """Merge official Menagerie Franka Panda with the real SCIENTZ ultrasonic cleaner."""
    if not CLEANER_XML.is_file():
        raise FileNotFoundError(f"Missing ultrasonic cleaner asset at {CLEANER_XML}")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    res_dir = output / "resources"
    res_dir.mkdir(exist_ok=True)

    root = ET.parse(PANDA_XML).getroot()
    compiler = root.find("compiler")
    panda_assets = (PANDA_XML.parent / compiler.attrib.pop("meshdir", "assets")).resolve()
    for i, node in enumerate(root.findall("./asset/*[@file]")):
        orig = node.get("file")
        if node.tag == "mesh" and not node.get("name"):
            node.set("name", Path(orig).stem)
        src = panda_assets / orig
        dest = res_dir / f"panda_{i}_{src.name}"
        shutil.copyfile(src, dest)
        node.set("file", dest.relative_to(output).as_posix())

    # Place tabletop and better overview lighting/camera for the cleaner workstation.
    world = root.find("worldbody")
    cam = world.find("camera[@name='workcell']")
    if cam is not None:
        cam.set("pos", "1.35 -0.95 0.92")
        cam.set("xyaxes", "0.62 0.78 0 -0.35 0.28 0.89")
        cam.set("fovy", "44")
    ET.SubElement(world, "light", pos="0.4 -0.6 1.8", dir="0 0.2 -1", diffuse="0.85 0.85 0.85")
    ET.SubElement(world, "light", pos="0.8 0.8 1.5", dir="-0.2 -0.3 -1", diffuse="0.45 0.45 0.45")
    ET.SubElement(
        world, "geom", name="table", type="box", pos="0.45 0.0 -0.025",
        size="0.65 0.55 0.025", rgba="0.56 0.57 0.53 1", friction="1.0 0.005 0.0001",
    )

    # Merge real SCIENTZ ultrasonic cleaner from assets/battery-lab/ultrasonic_cleaner.xml
    cleaner_tree = ET.parse(CLEANER_XML).getroot()
    cleaner_dir = CLEANER_XML.parent
    for tag in ("asset", "default"):
        block = cleaner_tree.find(tag)
        if block is None:
            continue
        for child in block:
            item = deepcopy(child)
            for node in item.iter():
                if "file" in node.attrib:
                    src = (cleaner_dir / node.attrib["file"]).resolve()
                    dest = res_dir / f"uc_{src.name}"
                    if not dest.exists():
                        shutil.copyfile(src, dest)
                    node.set("file", dest.relative_to(output).as_posix())
            _section(root, tag).append(item)

    uc_pos = scene.placement.get("positions", {}).get("scientz_cleaner", [0.50, 0.18])
    uc_body = deepcopy(cleaner_tree.find("./worldbody/body[@name='uc_station']"))
    uc_body.set("name", "scientz_cleaner")
    uc_body.set("pos", f"{uc_pos[0]} {uc_pos[1]} 0.0")
    world.append(uc_body)

    # Place 25 g orange cleaning practice part on tabletop (slight seeded offset if seed != 0)
    rng = np.random.default_rng(seed)
    base_xy = np.asarray(scene.placement.get("positions", {}).get("cleaning_part", [0.42, -0.18]), dtype=float)
    if seed != 0:
        base_xy = base_xy + rng.uniform([-0.03, -0.03], [0.03, 0.03])
    part = ET.SubElement(world, "body", name="cleaning_part", pos=f"{base_xy[0]:.6f} {base_xy[1]:.6f} 0.022")
    ET.SubElement(part, "freejoint", name="cleaning_part_free")
    ET.SubElement(
        part, "geom", name="cleaning_part_geom", type="box", size="0.018 0.018 0.022",
        mass="0.025", rgba="0.95 0.52 0.10 1", condim="4", friction="1.6 0.008 0.0002",
    )

    xml_path = output / "scene.xml"
    ET.indent(root)
    ET.ElementTree(root).write(xml_path, encoding="utf-8")

    # Verify clean compilation & gravity settle
    model = mj.MjModel.from_xml_path(str(xml_path))
    data = mj.MjData(model)
    mj.mj_forward(model, data)
    basket_center = data.geom("uc_rack_support").xpos.copy()
    meta = {
        "id": scene.id,
        "robot": scene.robot,
        "goal": scene.goal,
        "plugin": scene.plugin,
        "seed": seed,
        "cameras": ["workcell", "wrist"],
        "objects": {
            "cleaning_part": {"pos": [float(base_xy[0]), float(base_xy[1]), 0.022], "half_size": [0.018, 0.018, 0.022]},
            "scientz_cleaner": {
                "pos": [float(basket_center[0]), float(basket_center[1]), float(basket_center[2])],
                "half_size": [0.12, 0.09, 0.229],
            },
        },
        "instruments": ["scientz_cleaner"],
        "params": dict(plan.params),
    }
    (output / "scene_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n")
    return xml_path, meta


def run_episode(scene: SceneSpec, plan: SkillPlan, output: Path, seed: int) -> EpisodeBundle:
    output = Path(output)
    xml, meta = build_scene(scene, output, seed, plan)
    model = mj.MjModel.from_xml_path(str(xml))
    data = mj.MjData(model)
    stride = round(0.02 / model.opt.timestep)
    joint_ids = model.actuator_trnid[:, 0]
    indices = model.jnt_qposadr[joint_ids]
    state_names = tuple(model.joint(i).name for i in joint_ids)
    action_names = tuple(model.actuator(i).name for i in range(model.nu))

    frames, spans = [], []
    ticks = 0
    phase = "settle"

    def record():
        nonlocal ticks
        ticks += 1
        if ticks % stride == 0:
            if np.any(data.warning.number) or not np.isfinite(data.qpos).all():
                raise RuntimeError(f"Unstable simulation in {phase}")
            frames.append(_observe(model, data, robot, phase, indices))

    robot = FrankaPandaAdapter(model, data, record)
    ctx = ExecutionContext(robot, model, data, {**meta, "params": plan.params})
    skills = SkillRegistry()
    robot.wait(0.2)
    for call in plan.steps:
        phase = call["skill"]
        start = len(frames)
        params = {k: v for k, v in call.items() if k != "skill"}
        skills.get(phase)().execute(ctx, **params)
        spans.append((start, len(frames)))
    phase = "settled"
    robot.wait(0.5)

    with (output / "physics.jsonl").open("w", encoding="utf-8") as log:
        for frame in frames:
            log.write(json.dumps(frame, allow_nan=False) + "\n")

    # Independent physical acceptance for ultrasonic cleaner loading
    final = frames[-15:]
    basket_pos = np.asarray(meta["objects"]["scientz_cleaner"]["pos"])
    final_part = np.asarray([f["positions"]["cleaning_part"] for f in final])
    in_basket_xy = bool(np.all(np.abs(final_part[:, 0] - basket_pos[0]) < 0.10)
                        and np.all(np.abs(final_part[:, 1] - basket_pos[1]) < 0.07))
    in_basket_z = bool(np.all((final_part[:, 2] > 0.165) & (final_part[:, 2] < 0.23)))
    touching_basket = bool(all(
        any(("cleaning_part" in (a, b) and "uc_basket" in (a, b) and force > 0.01) for a, b, force in f["contacts"])
        for f in final
    ))
    released = bool(all(
        not any(("cleaning_part" in (a, b) and (a in robot.finger_bodies or b in robot.finger_bodies) and force > 0.01)
                for a, b, force in f["contacts"])
        for f in final
    ))
    stable = bool(np.max(np.linalg.norm(final_part - final_part[-1], axis=1)) < 0.003)
    bilateral = bool(any(
        sum(1 for finger in robot.finger_bodies
            if any("cleaning_part" in (a, b) and finger in (a, b) and force > 0.1 for a, b, force in f["contacts"])) == 2
        for f in frames
    ))
    lifted = bool(max(f["positions"]["cleaning_part"][2] for f in frames) > 0.28)
    checks = {
        "bilateral_grasp": bilateral,
        "lifted_over_rim": lifted,
        "in_basket_xy": in_basket_xy,
        "in_basket_z": in_basket_z,
        "supported_by_basket": touching_basket,
        "released": released,
        "stable": stable,
    }
    report = AcceptanceReport(
        accepted=all(checks.values()),
        checks=checks,
        details={"frames": len(frames), "final_part_xyz": final_part[-1].tolist(), "basket_xyz": basket_pos.tolist()},
    )
    return EpisodeBundle(
        xml, scene.robot, plan.instruction or scene.description,
        frames, robot.camera_names, report, 50, state_names, action_names,
    )
