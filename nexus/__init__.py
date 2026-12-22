"""Nexus workcells, manipulation providers and episode collection."""
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent


def enable_legacy_imports() -> None:
    """Support flat imports used by the original scripts, only on legacy paths."""
    os.environ.setdefault("GENIE_PROJECT_ROOT", str(ROOT))
    for relative in ("", "vendor/platform", "vendor/antigravity", "vendor/deepmind"):
        path = str(ROOT / relative)
        if path not in sys.path:
            sys.path.append(path)


from nexus.core.registry import discover

discover()
