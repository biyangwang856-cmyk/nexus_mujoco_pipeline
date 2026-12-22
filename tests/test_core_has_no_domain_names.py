"""Keep implementation-specific names out of every generic module."""
import re

from nexus import ROOT


def test_core_has_no_domain_names():
    from nexus.assets.asset_registry import AssetRegistry
    from nexus.core.registry import CHECKS, DEVICES, ROBOTS, SKILLS
    from nexus.scenes.scene_registry import SceneRegistry
    from nexus.tasks.task_registry import TaskRegistry

    names = {a.id for a in AssetRegistry().list()} | {t.id for t in TaskRegistry().list()}
    names.update(scene.id for scene in SceneRegistry().list())
    for registry in (ROBOTS, SKILLS, CHECKS, DEVICES):
        names.update(registry)
    names.update({"battery_lab", "cell_cycle", "franka_cleaner", "legacy_tabletop",
                  "franka", "o6", "g2", "linkerhand_o6", "o6_pinch_wafer", "press_button",
                  "plugins", "plugin"})
    # Match complete IDs including in comments and strings. E.g. "cap" is an ID, "capabilities" isn't.
    ids = "|".join(map(re.escape, sorted(names)))
    forbidden = re.compile(rf"(?<![a-z0-9])(?:{ids})(?![a-z0-9])", re.IGNORECASE)
    hits = []
    for package in ("core", "runtime", "scenes", "planning", "batch", "data", "rendering"):
        for path in (ROOT / "nexus" / package).rglob("*.py"):
            for number, line in enumerate(path.read_text().splitlines(), 1):
                for match in forbidden.finditer(line):
                    hits.append(f"{path.relative_to(ROOT)}:{number} {match[0]}")
    assert not hits, "\n".join(hits)
