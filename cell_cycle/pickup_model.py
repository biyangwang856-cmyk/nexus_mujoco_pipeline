"""Shared station variant for the continuous assembly and hydraulic sequence."""

from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco as mj

from .loadcell_slot import channel, liner


def load_assets(root: ET.Element, folder: Path) -> dict[str, bytes]:
    """Read only XML-declared dependencies, including nested robot meshes.

    Supplying virtual files also supports non-ASCII Windows paths without
    changing the working directory shared by other workers.
    """
    assets: dict[str, bytes] = {}
    pending = [(root, Path())]
    while pending:
        document, parent = pending.pop()
        for item in document.iter():
            if "file" not in item.attrib:
                continue
            relative = parent / item.attrib["file"]
            if relative.is_absolute() or ".." in relative.parts:
                raise ValueError(f"Expected a station-relative asset path: {relative}")
            name = relative.as_posix()
            if name in assets:
                continue
            assets[name] = (folder / relative).read_bytes()
            if item.tag in ("include", "model"):
                pending.append((ET.fromstring(assets[name]), relative.parent))
    return assets


def build_model(source: Path, *, retainer: bool = False) -> mj.MjModel:
    """Compile an independent station from a source folder or its scene.xml."""
    source = Path(source).resolve()
    if source.is_dir():
        source = source / "scene.xml"
    root = ET.parse(source).getroot()
    channel(root)
    if retainer:
        liner(root)
    m = mj.MjModel.from_xml_string(
        ET.tostring(root, encoding="unicode"), assets=load_assets(root, source.parent)
    )
    spacer = m.geom("metal_spacer_body")
    spacer.priority[0] = 2
    spacer.solref[:] = [0.0007, 1.0]
    spacer.solimp[:3] = [0.995, 0.999, 0.00004]
    # Disable motorized press control before the first physics step.
    ram = m.joint("press_ram_slide")
    m.jnt_solref[ram.id] = [0.00075, 1.0]
    m.jnt_solimp[ram.id] = [0.96, 0.999, 0.00005, 0.5, 2.0]
    for name in ("press_ram_target", "press_handle_target", "press_valve_target"):
        motor = m.actuator(name).id
        m.actuator_gainprm[motor] = 0.0
        m.actuator_biasprm[motor] = 0.0
        m.key_ctrl[:, motor] = 0.0
    for joint, angle in (("press_valve_hinge", 1.452), ("press_pump_hinge", -0.23894)):
        m.key_qpos[:, m.joint(joint).qposadr[0]] = angle
    return m
