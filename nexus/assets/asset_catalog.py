"""Generate and maintain docs/ASSET_CATALOG.md with MuJoCo previews and asset metadata."""
from __future__ import annotations

from pathlib import Path

import mujoco as mj
import numpy as np
from PIL import Image

from nexus import ROOT
from nexus.core.contracts import AssetSpec

CATALOG_PATH = ROOT / "docs/ASSET_CATALOG.md"
PREVIEW_DIR = ROOT / "docs/asset_previews"


def _source_label(asset: AssetSpec) -> str:
    source = asset.metadata.get("source")
    if source:
        return f"`{source}`"
    if asset.geometry.get("type") == "primitive":
        return "内置基本几何体"
    if asset.mjcf and "battery-lab" in asset.mjcf:
        return "`battery-lab`"
    if asset.mjcf and "linkerhand_o6" in asset.mjcf:
        return "`linkerhand_o6`"
    if asset.metadata.get("manifest"):
        return "`cell-cycle`"
    return "仓库内置"


def _details_cell(asset: AssetSpec) -> str:
    parts = [asset.description.replace("|", "\\|")]
    if size := asset.attributes.get("size_m"):
        parts.append(f"**尺寸**：{size[0]:.3f} × {size[1]:.3f} × {size[2]:.3f} m")
    if asset.controls:
        ctrl_names = list(asset.controls.keys())
        shown = "、".join(f"`{k}`" for k in ctrl_names[:5])
        extra = f" 等 {len(ctrl_names)} 项" if len(ctrl_names) > 5 else ""
        parts.append(f"**控件**：{shown}{extra}")
    if asset.sites:
        site_names = list(asset.sites.keys())
        parts.append("**交互点**：" + "、".join(f"`{k}`" for k in site_names[:4]))
    if asset.capabilities:
        parts.append("**能力**：" + "、".join(f"`{c}`" for c in asset.capabilities))
    return "<br>".join(parts)


def _preview_cell(asset: AssetSpec, preview_dir: Path, catalog_path: Path) -> str:
    for ext in ("png", "jpg"):
        img = preview_dir / f"{asset.id}.{ext}"
        if img.is_file():
            rel = img.relative_to(catalog_path.parent).as_posix()
            return f'<img src="{rel}" width="240" alt="{asset.id}">'
    return "*(待生成预览图：运行 `nexus asset catalog --render`)*"


def _preview_spec(asset: AssetSpec) -> mj.MjSpec:
    from .asset_registry import load_model_spec

    try:
        return load_model_spec(asset)
    except (ValueError, FileNotFoundError):
        if asset.mjcf:
            path = (ROOT / asset.mjcf).resolve()
            if path.is_file():
                return mj.MjSpec.from_file(str(path))
        raise


def _subtree_geoms(model: mj.MjModel, body_name: str | None) -> np.ndarray:
    if not body_name:
        return np.arange(model.ngeom)
    try:
        root_id = model.body(body_name).id
    except KeyError:
        return np.arange(model.ngeom)
    # Collect all bodies in the subtree of root_id
    in_tree = {root_id}
    for bid in range(1, model.nbody):
        cur = bid
        while cur > 0:
            if cur in in_tree:
                in_tree.add(bid)
                break
            cur = int(model.body_parentid[cur])
    selected = np.array([g for g in range(model.ngeom) if int(model.geom_bodyid[g]) in in_tree], dtype=int)
    return selected if len(selected) else np.arange(model.ngeom)


def render_asset_preview(asset: AssetSpec, out_path: Path, width: int = 480, height: int = 360) -> Path:
    """Render a compact isometric MuJoCo preview PNG for a registered asset."""
    spec = _preview_spec(asset)
    if not any(t.type == mj.mjtTexture.mjTEXTURE_SKYBOX for t in spec.textures):
        spec.add_texture(
            name="studio_skybox", type=mj.mjtTexture.mjTEXTURE_SKYBOX,
            builtin=mj.mjtBuiltin.mjBUILTIN_GRADIENT,
            rgb1=[0.93, 0.95, 0.97], rgb2=[0.82, 0.86, 0.90],
            width=64, height=64,
        )
    if not spec.lights:
        spec.worldbody.add_light(pos=[1.5, -1.5, 2.5], dir=[-0.4, 0.4, -1.0], diffuse=[0.85, 0.85, 0.85], ambient=[0.25, 0.25, 0.25])
        spec.worldbody.add_light(pos=[-1.5, 1.0, 1.8], dir=[0.5, -0.3, -0.8], diffuse=[0.45, 0.45, 0.48])
    model = spec.compile()
    data = mj.MjData(model)
    mj.mj_forward(model, data)

    geoms = _subtree_geoms(model, asset.metadata.get("body"))
    if len(geoms):
        rot = data.geom_xmat[geoms].reshape(-1, 3, 3)
        aabb = model.geom_aabb[geoms]
        centers = data.geom_xpos[geoms] + (rot @ aabb[:, :3, None])[:, :, 0]
        extents = (np.abs(rot) @ aabb[:, 3:, None])[:, :, 0]
        low = (centers - extents).min(axis=0)
        high = (centers + extents).max(axis=0)
        center = (low + high) / 2.0
        radius = float(np.linalg.norm(high - low) / 2.0)
    else:
        center = np.zeros(3)
        radius = 0.25
    radius = max(radius, 0.025)

    cam = mj.MjvCamera()
    cam.type = mj.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = center
    cam.distance = radius * 2.05
    cam.azimuth = 135.0
    cam.elevation = -24.0

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with mj.Renderer(model, height=height, width=width) as renderer:
        renderer.update_scene(data, camera=cam)
        rgb = renderer.render()
    Image.fromarray(rgb).save(out_path, optimize=True)
    return out_path


def render_asset_catalog_markdown(
    assets: list[AssetSpec],
    *,
    preview_dir: Path = PREVIEW_DIR,
    catalog_path: Path = CATALOG_PATH,
) -> str:
    by_kind = {
        "robot": [a for a in assets if a.kind == "robot"],
        "object": [a for a in assets if a.kind == "object"],
        "instrument": [a for a in assets if a.kind == "instrument"],
    }
    lines = [
        "# Nexus V3 资产库手册（Asset Catalog）",
        "",
        "> **维护约定**：本手册记录 `library/assets/` 中全部已注册资产。随时运行 `.venv/bin/python -m nexus.cli asset catalog` 刷新表格，加 `--render` 可在 MuJoCo 中批量生成缺失的预览图。",
        "",
        f"当前已注册资产总数：**{len(assets)}**（机器人 **{len(by_kind['robot'])}** · 物体 **{len(by_kind['object'])}** · 仪器 **{len(by_kind['instrument'])}**）",
        "",
    ]
    sections = (
        ("机器人（Robots）", "robot"),
        ("物体（Objects）", "object"),
        ("仪器（Instruments）", "instrument"),
    )
    for title, kind in sections:
        group = sorted(by_kind[kind], key=lambda a: a.id)
        lines.extend([
            f"## {title}（{len(group)}）",
            "",
            "<table>",
            "  <thead>",
            "    <tr>",
            '      <th width="260" align="center">预览图</th>',
            '      <th width="240" align="left">资产 ID / 来源</th>',
            '      <th align="left">说明 / 尺寸 / 控件</th>',
            "    </tr>",
            "  </thead>",
            "  <tbody>",
        ])
        for asset in group:
            preview = _preview_cell(asset, preview_dir, catalog_path)
            wrapped_id = asset.id.replace("_", "_<wbr>")
            id_col = f"<b><code>{wrapped_id}</code></b><br>{_source_label(asset).replace('`', '')}"
            detail = _details_cell(asset).replace("**", "").replace("`", "")
            lines.extend([
                "    <tr>",
                f'      <td width="260" align="center">{preview}</td>',
                f'      <td width="240">{id_col}</td>',
                f"      <td>{detail}</td>",
                "    </tr>",
            ])
        lines.extend(["  </tbody>", "</table>", ""])
    return "\n".join(lines)


def update_asset_catalog(
    assets: list[AssetSpec],
    *,
    catalog_path: Path = CATALOG_PATH,
    preview_dir: Path = PREVIEW_DIR,
    render_missing: bool = False,
    overwrite_previews: bool = False,
) -> dict:
    rendered, skipped = [], []
    if render_missing or overwrite_previews:
        for asset in sorted(assets, key=lambda a: a.id):
            target = preview_dir / f"{asset.id}.png"
            if target.is_file() and not overwrite_previews:
                continue
            try:
                render_asset_preview(asset, target)
                rendered.append(asset.id)
            except (FileNotFoundError, ValueError, RuntimeError):
                skipped.append(asset.id)
    catalog_path.parent.mkdir(parents=True, exist_ok=True)
    catalog_path.write_text(
        render_asset_catalog_markdown(assets, preview_dir=preview_dir, catalog_path=catalog_path),
        encoding="utf-8",
    )
    return {
        "catalog": str(catalog_path),
        "count": len(assets),
        "rendered": len(rendered),
        "skipped": skipped,
    }
