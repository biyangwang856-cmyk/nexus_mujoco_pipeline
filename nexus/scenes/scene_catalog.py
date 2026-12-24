"""Generate and maintain docs/SCENE_CATALOG.md with panoramic previews and asset inventories."""
from __future__ import annotations

from pathlib import Path

from nexus import ROOT
from nexus.core.contracts import SceneEntity, SceneSpec

CATALOG_PATH = ROOT / "docs/SCENE_CATALOG.md"
PREVIEW_DIR = ROOT / "docs/scene_previews"


def _entity_label(entity: SceneEntity) -> str:
    if entity.asset == entity.name:
        return f"`{entity.asset}`"
    return f"`{entity.asset}`（实例 `{entity.name}`）"


def _asset_summary(scene: SceneSpec) -> str:
    parts = [f"**机器人**：`{scene.robot}`"]
    if scene.instruments:
        parts.append("**仪器**：" + "、".join(_entity_label(x) for x in scene.instruments))
    if scene.objects:
        parts.append("**物体**：" + "、".join(_entity_label(x) for x in scene.objects))
    return "<br>".join(parts)


def _preview_cell(scene: SceneSpec, preview_dir: Path, catalog_path: Path) -> str:
    for ext in ("png", "jpg"):
        img = preview_dir / f"{scene.id}.{ext}"
        if img.is_file():
            rel = img.relative_to(catalog_path.parent).as_posix()
            return f'<img src="{rel}" width="280" alt="{scene.id}">'
    return "*(待生成全景图：运行 `nexus scene catalog` 或补充授权资产包)*"


def render_catalog_markdown(
    scenes: list[SceneSpec],
    *,
    preview_dir: Path = PREVIEW_DIR,
    catalog_path: Path = CATALOG_PATH,
) -> str:
    lines = [
        "# Nexus V3 场景库手册（Scene Catalog）",
        "",
        "> **维护约定**：本手册记录 `library/scenes/` 中全部已注册场景。每次通过 `nexus scene save` 或 `SceneRegistry.save()` 注册新场景时，系统会自动刷新本文件；也可随时运行 `.venv/bin/python -m nexus.cli scene catalog` 重新生成。",
        "",
        f"当前已注册场景总数：**{len(scenes)}**",
        "",
        "<table>",
        "  <thead>",
        "    <tr>",
        '      <th width="300" align="center">场景全景图</th>',
        '      <th width="240" align="left">场景代号</th>',
        '      <th align="left">包含资产（机器人 / 仪器 / 物体）</th>',
        "    </tr>",
        "  </thead>",
        "  <tbody>",
    ]
    for scene in sorted(scenes, key=lambda s: s.id):
        preview = _preview_cell(scene, preview_dir, catalog_path)
        code_col = f"<b><code>{scene.id}</code></b><br>{scene.description}"
        assets_col = _asset_summary(scene).replace("**", "").replace("`", "")
        lines.extend([
            "    <tr>",
            f'      <td width="300" align="center">{preview}</td>',
            f'      <td width="240">{code_col}</td>',
            f"      <td>{assets_col}</td>",
            "    </tr>",
        ])
    lines.extend(["  </tbody>", "</table>", ""])
    return "\n".join(lines)


def update_scene_catalog(
    scenes: list[SceneSpec],
    *,
    catalog_path: Path = CATALOG_PATH,
    preview_dir: Path = PREVIEW_DIR,
) -> Path:
    catalog_path.parent.mkdir(parents=True, exist_ok=True)
    catalog_path.write_text(
        render_catalog_markdown(scenes, preview_dir=preview_dir, catalog_path=catalog_path),
        encoding="utf-8",
    )
    return catalog_path
