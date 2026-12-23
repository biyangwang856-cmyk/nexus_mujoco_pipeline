"""Convert and register MBZUAI/ChemLab-Assets URDF instruments for MuJoCo."""
from __future__ import annotations

import csv
import json
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory
from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np
import yaml

from nexus import ROOT
from nexus.core.contracts import AssetSpec
from nexus.core.errors import ValidationError

CHEMLAB_ROOT = (ROOT / "assets/chemlab").resolve()
HF_REPO = "MBZUAI/ChemLab-Assets"
_SKIP_CONTROL_PREFIXES = ("foot_", "level_", "caster_", "wheel_", "security_")


def parse_mtl_colors(mtl_path: Path) -> dict[str, tuple[float, float, float, float]]:
    """Parse diffuse RGBA colors from a Wavefront MTL file."""
    if not mtl_path.is_file():
        return {}
    colors: dict[str, list[float]] = {}
    current: str | None = None
    for raw in mtl_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        parts = raw.strip().split()
        if not parts or parts[0].startswith("#"):
            continue
        if parts[0] == "newmtl" and len(parts) >= 2:
            current = parts[1]
            colors[current] = [0.75, 0.75, 0.75, 1.0]
        elif current and parts[0] == "Kd" and len(parts) >= 4:
            colors[current][:3] = [float(parts[1]), float(parts[2]), float(parts[3])]
        elif current and parts[0] == "d" and len(parts) >= 2:
            colors[current][3] = max(0.25, min(1.0, float(parts[1])))
    return {name: tuple(rgba) for name, rgba in colors.items()}


def _obj_material(obj_path: Path) -> str | None:
    if not obj_path.is_file():
        return None
    for raw in obj_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = raw.strip()
        if line.startswith("usemtl "):
            return line.split(None, 1)[1].strip()
    return None


def _obj_has_valid_mesh(obj_path: Path) -> bool:
    if not obj_path.is_file():
        return False
    vertices = 0
    for raw in obj_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        if raw.startswith("v "):
            vertices += 1
            if vertices >= 4:
                return True
    return False


def _flatten_multi_object_obj(obj_path: Path) -> Path:
    """Ensure MuJoCo loads every face of multi-object ChemLab OBJ files."""
    if not obj_path.is_file():
        return obj_path
    lines = obj_path.read_text(encoding="utf-8", errors="ignore").splitlines()
    obj_markers = sum(1 for l in lines if l.startswith(("o ", "g ", "usemtl ")))
    if obj_markers <= 1:
        return obj_path
    flat = obj_path.with_suffix(".mj.obj")
    if flat.is_file() and flat.stat().st_mtime >= obj_path.stat().st_mtime:
        return flat
    kept = [l for l in lines if not l.startswith(("o ", "g ", "mtllib ", "usemtl "))]
    flat.write_text("\n".join(kept) + "\n", encoding="utf-8")
    return flat


def _patch_urdf(urdf_path: Path) -> tuple[str, dict[str, tuple[float, float, float, float]], list[str]]:
    """Patch a ChemLab URDF so MuJoCo compiles all visual meshes, joints, and valid inertias."""
    tree = ET.parse(urdf_path)
    robot = tree.getroot()
    mesh_dir = urdf_path.parent / "meshes"
    mtl_colors: dict[str, tuple[float, float, float, float]] = {}
    if mesh_dir.is_dir():
        for mtl_file in sorted(mesh_dir.glob("*.mtl")):
            mtl_colors.update(parse_mtl_colors(mtl_file))

    mj_elem = robot.find("mujoco")
    if mj_elem is None:
        mj_elem = ET.SubElement(robot, "mujoco")
    compiler = mj_elem.find("compiler")
    if compiler is None:
        compiler = ET.SubElement(mj_elem, "compiler")
    compiler.attrib.update(
        meshdir="meshes", strippath="true", discardvisual="false",
        fusestatic="false", balanceinertia="true",
    )

    link_colors: dict[str, tuple[float, float, float, float]] = {}
    link_names: list[str] = []
    for link in robot.findall("link"):
        name = link.attrib["name"]
        link_names.append(name)
        inertial = link.find("inertial")
        if inertial is None:
            inertial = ET.SubElement(link, "inertial")
            ET.SubElement(inertial, "mass", value="0.01")
            ET.SubElement(inertial, "inertia", ixx="1e-5", iyy="1e-5", izz="1e-5", ixy="0", ixz="0", iyz="0")
        else:
            mass = inertial.find("mass")
            if mass is None or float(mass.attrib.get("value", "0")) < 1e-4:
                mass = ET.SubElement(inertial, "mass") if mass is None else mass
                mass.set("value", "0.01")
            iner = inertial.find("inertia")
            if iner is None:
                ET.SubElement(inertial, "inertia", ixx="1e-5", iyy="1e-5", izz="1e-5", ixy="0", ixz="0", iyz="0")
            else:
                for axis in ("ixx", "iyy", "izz"):
                    if float(iner.attrib.get(axis, "0")) < 1e-6:
                        iner.set(axis, "1e-5")

        for visual in list(link.findall("visual")):
            mesh = visual.find("geometry/mesh")
            if mesh is not None and "filename" in mesh.attrib:
                obj_file = urdf_path.parent / mesh.attrib["filename"]
                if not _obj_has_valid_mesh(obj_file):
                    link.remove(visual)
                    continue
                mat_name = _obj_material(obj_file)
                if mat_name and mat_name in mtl_colors:
                    link_colors[name] = mtl_colors[mat_name]
                flat = _flatten_multi_object_obj(obj_file)
                if flat != obj_file:
                    mesh.set("filename", flat.relative_to(urdf_path.parent).as_posix())

    return ET.tostring(robot, encoding="unicode"), link_colors, link_names


def _resolve_urdf(asset: AssetSpec) -> Path:
    rel = asset.metadata.get("urdf")
    if not rel:
        raise ValidationError(f"{asset.id}: missing metadata.urdf for chemlab asset")
    path = (ROOT / rel).resolve()
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing ChemLab asset {path}. Run `nexus asset import-chemlab --fetch --ids "
            f"{asset.metadata.get('slug', asset.id)}` or place MBZUAI/ChemLab-Assets under assets/chemlab/."
        )
    return path


def chemlab_spec(asset: AssetSpec) -> mj.MjSpec:
    """Compile a ChemLab-Assets URDF into a portable, tabletop-grounded MuJoCo MjSpec."""
    urdf_path = _resolve_urdf(asset)
    patched_xml, link_colors, _ = _patch_urdf(urdf_path)
    temp_urdf = urdf_path.parent / f"._{urdf_path.stem}_mj.urdf"
    try:
        temp_urdf.write_text(patched_xml, encoding="utf-8")
        raw_spec = mj.MjSpec.from_file(str(temp_urdf))
    finally:
        temp_urdf.unlink(missing_ok=True)

    # Resolve mesh paths to absolute files so SceneCompiler bundles them cleanly
    mesh_dir = urdf_path.parent / "meshes"
    for entry in raw_spec.meshes:
        entry.inertia = mj.mjtMeshInertia.mjMESH_INERTIA_SHELL
        if entry.file:
            candidate = (mesh_dir / Path(entry.file).name).resolve()
            if not candidate.is_file():
                candidate = (urdf_path.parent / entry.file).resolve()
            if not candidate.is_file():
                raise FileNotFoundError(f"Missing ChemLab mesh {candidate}")
            entry.file = str(candidate)

    # Apply MTL diffuse colors, keep collision boxes in hidden group 3 when visual meshes exist
    for body in raw_spec.bodies:
        rgba = link_colors.get(body.name)
        has_visual = any(g.contype == 0 and g.conaffinity == 0 for g in body.geoms)
        for geom in body.geoms:
            if geom.type == mj.mjtGeom.mjGEOM_MESH:
                if rgba is not None:
                    geom.rgba = rgba
                geom.contype = 0
                geom.conaffinity = 0
            elif has_visual and (geom.contype != 0 or geom.conaffinity != 0):
                geom.group = 3
    for joint in raw_spec.joints:
        if np.all(np.asarray(joint.damping) <= 0):
            joint.damping = [0.5, 0.5, 0.5]

    # Measure vertical bounds on compiled model so instrument sits flush at z = 0
    compiled = raw_spec.compile()
    data = mj.MjData(compiled)
    mj.mj_forward(compiled, data)
    geoms = np.arange(compiled.ngeom)
    rot = data.geom_xmat[geoms].reshape(-1, 3, 3)
    aabb = compiled.geom_aabb[geoms]
    centers = data.geom_xpos[geoms] + (rot @ aabb[:, :3, None])[:, :, 0]
    extents = (np.abs(rot) @ aabb[:, 3:, None])[:, :, 0]
    min_z = float((centers[:, 2] - extents[:, 2]).min()) if len(geoms) else 0.0

    # Wrap all top-level bodies under a single named root body for assembly.attach()
    mjcf = ET.fromstring(raw_spec.to_xml())
    compiler = mjcf.find("compiler")
    if compiler is None:
        compiler = ET.SubElement(mjcf, "compiler")
    compiler.attrib.pop("meshdir", None)
    compiler.attrib.pop("strippath", None)
    compiler.set("balanceinertia", "true")
    for mesh_node in mjcf.findall("./asset/mesh[@file]"):
        fname = mesh_node.attrib["file"]
        candidate = Path(fname) if Path(fname).is_absolute() else (mesh_dir / Path(fname).name).resolve()
        if not candidate.is_file():
            candidate = (urdf_path.parent / fname).resolve()
        mesh_node.set("file", str(candidate))
    worldbody = mjcf.find("worldbody")
    children = list(worldbody)
    worldbody.clear()
    wrapper = ET.SubElement(worldbody, "body", name=asset.id)
    offset = ET.SubElement(wrapper, "body", name=f"{asset.id}_frame", pos=f"0 0 {-min_z:.6f}")
    for child in children:
        offset.append(child)

    # Disable intra-instrument self-collision between sibling/child links while keeping full robot/object contact
    body_names = [b.attrib["name"] for b in offset.iter("body") if "name" in b.attrib]
    contact = mjcf.find("contact")
    if contact is None:
        contact = ET.SubElement(mjcf, "contact")
    for i, b1 in enumerate(body_names):
        for b2 in body_names[i + 1:]:
            ET.SubElement(contact, "exclude", body1=b1, body2=b2)

    spec = mj.MjSpec.from_string(ET.tostring(mjcf, encoding="unicode"))
    spec.meshdir = ""
    return spec


def _extract_controls(urdf_path: Path) -> dict[str, dict]:
    """Extract user-facing articulated joints from a ChemLab URDF as AssetSpec controls."""
    robot = ET.parse(urdf_path).getroot()
    controls: dict[str, dict] = {}
    for joint in robot.findall("joint"):
        jtype = joint.attrib.get("type", "fixed")
        if jtype not in ("prismatic", "revolute", "continuous"):
            continue
        name = joint.attrib["name"]
        if name.startswith(_SKIP_CONTROL_PREFIXES):
            continue
        child = joint.find("child")
        if child is None:
            continue
        limit = joint.find("limit")
        lower = float(limit.attrib.get("lower", "0")) if limit is not None else -3.14159
        upper = float(limit.attrib.get("upper", "0")) if limit is not None else 3.14159
        key = re.sub(r"_joint$", "", name)
        controls[key] = {
            "body": child.attrib["link"],
            "joint": name,
            "joints": [name],
            "type": "slide" if jtype == "prismatic" else "hinge",
            "range": [round(lower, 5), round(upper, 5)],
        }
    return controls


def _extract_tags(row: dict) -> list[str]:
    tokens = set()
    for field in ("name", "maker", "domain_name", "panel_ui", "chem_id"):
        for word in re.findall(r"[a-zA-Z0-9_-]+", row.get(field, "").lower()):
            if len(word) >= 2 and word not in ("and", "for", "the", "with", "none"):
                tokens.add(word)
    tokens.add("chemlab")
    return sorted(tokens)


def build_chemlab_asset_yaml(row: dict, chemlab_root: Path) -> dict:
    """Build a V3 AssetSpec mapping for one ChemLab-Assets catalog entry."""
    slug = row["id"].split(".", 1)[1]
    asset_id = f"chemlab_{slug}"
    urdf_rel = Path("assets/chemlab") / row["urdf"]
    urdf_abs = chemlab_root / row["urdf"]
    if not urdf_abs.is_file():
        raise FileNotFoundError(f"Missing ChemLab URDF: {urdf_abs}")
    sx, sy, sz = float(row["size_x_m"]), float(row["size_y_m"]), float(row["size_z_m"])
    controls = _extract_controls(urdf_abs)
    desc = f"{row['name']} ({row['maker']} {row['model']})"
    if row.get("name_zh"):
        desc = f"{desc} — {row['name_zh']}"
    return {
        "id": asset_id,
        "kind": "instrument",
        "description": desc,
        "geometry": {"type": "chemlab"},
        "tags": _extract_tags(row),
        "attributes": {
            "chem_id": row["chem_id"],
            "maker": row["maker"],
            "model": row["model"],
            "domain_name": row["domain_name"],
            "panel_ui": row["panel_ui"],
            "n_joints": int(row["n_joints"]),
            "size_m": [round(sx, 4), round(sy, 4), round(sz, 4)],
        },
        "footprint": {"half_size": [round(sx / 2, 4), round(sy / 2, 4)]},
        "placement": {"support": "table"},
        "controls": controls,
        "metadata": {
            "source": HF_REPO,
            "license": "CC-BY-NC-4.0",
            "slug": slug,
            "chem_id": row["chem_id"],
            "urdf": urdf_rel.as_posix(),
            "contract": (Path("assets/chemlab") / row["contract"]).as_posix(),
        },
    }


def fetch_chemlab_from_hf(slugs: list[str], dest: Path = CHEMLAB_ROOT) -> list[dict]:
    """Download selected ChemLab-Assets instruments (URDF, meshes, contract) from Hugging Face."""
    dest = Path(dest).resolve()
    catalog_path = dest / "catalog/catalog.csv"
    if not catalog_path.is_file():
        raise FileNotFoundError(
            f"Missing {catalog_path}. Copy catalog/catalog.csv from MBZUAI/ChemLab-Assets first."
        )
    rows = list(csv.DictReader(catalog_path.open(encoding="utf-8")))
    by_slug = {r["id"].split(".", 1)[1]: r for r in rows}
    by_chem = {r["chem_id"]: r for r in rows}
    selected = []
    for key in slugs:
        row = by_slug.get(key) or by_chem.get(key)
        if row is None:
            raise ValidationError(f"Unknown ChemLab instrument: {key}")
        selected.append(row)

    for row in selected:
        rel = row["path"]
        api_url = f"https://huggingface.co/api/datasets/{HF_REPO}/tree/main/{rel}?recursive=true"
        tree = json.loads(subprocess.check_output(["curl", "-sL", api_url]))
        for entry in tree:
            if entry.get("type") != "file":
                continue
            repo_path = entry["path"]
            if not repo_path.endswith((".urdf", ".json", ".obj", ".mtl")):
                continue
            target = dest / repo_path
            if target.is_file() and target.stat().st_size > 0:
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            file_url = f"https://huggingface.co/datasets/{HF_REPO}/resolve/main/{repo_path}"
            subprocess.check_call(["curl", "-sL", "-o", str(target), file_url])
    return selected


def import_chemlab_assets(
    source_dir: Path = CHEMLAB_ROOT,
    library_assets_dir: Path = ROOT / "library/assets",
    *,
    ids: list[str] | None = None,
    fetch: bool = False,
    overwrite: bool = False,
) -> list[dict]:
    """Register downloaded ChemLab-Assets instruments into library/assets/instruments/chemlab/."""
    source = Path(source_dir).resolve()
    catalog_path = source / "catalog/catalog.csv"
    if not catalog_path.is_file():
        raise FileNotFoundError(f"Missing ChemLab catalog at {catalog_path}")
    if fetch:
        if not ids:
            raise ValidationError("Specify --ids when using --fetch")
        fetch_chemlab_from_hf(ids, source)

    rows = list(csv.DictReader(catalog_path.open(encoding="utf-8")))
    if ids:
        want = set(ids)
        rows = [r for r in rows if r["id"].split(".", 1)[1] in want or r["chem_id"] in want]
        found = {r["id"].split(".", 1)[1] for r in rows} | {r["chem_id"] for r in rows}
        missing = sorted(want - found)
        if missing:
            raise ValidationError(f"Unknown ChemLab instruments: {', '.join(missing)}")
    else:
        rows = [r for r in rows if (source / r["urdf"]).is_file()]
        if not rows:
            raise FileNotFoundError(f"No downloaded ChemLab URDFs found under {source}")

    results = []
    out_root = Path(library_assets_dir) / "instruments/chemlab"
    for row in rows:
        doc = build_chemlab_asset_yaml(row, source)
        asset_id = doc["id"]
        target_dir = out_root / asset_id
        target_yaml = target_dir / "asset.yaml"
        if target_yaml.exists() and not overwrite:
            raise FileExistsError(f"Asset already registered: {target_yaml} (pass --overwrite to replace)")
        target_dir.mkdir(parents=True, exist_ok=True)
        target_yaml.write_text(yaml.safe_dump(doc, sort_keys=False, allow_unicode=True), encoding="utf-8")
        spec = AssetSpec.load(target_yaml)
        compiled = chemlab_spec(spec).compile()
        results.append({
            "id": spec.id,
            "chem_id": row["chem_id"],
            "bodies": compiled.nbody,
            "joints": compiled.njnt,
            "controls": len(spec.controls),
            "path": str(target_yaml),
        })
    return results
