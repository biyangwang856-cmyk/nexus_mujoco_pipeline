"""Pin the external, data-only input. Never import code from the delivery folder."""

import hashlib
import json
from pathlib import Path

MANIFEST = Path(__file__).with_name("source.sha256")


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def dump(path, value):
    path.write_text(
        json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8"
    )


def entries():
    for line in MANIFEST.read_text(encoding="utf-8").splitlines():
        expected, relative = line.split("  ", 1)
        yield relative, expected


def verify(source, *, scene_only=False):
    """Check the repository manifest before opening MJCF, records or trajectory."""
    checked = {}
    for relative, expected in entries():
        if scene_only and not (
            relative.startswith("assets/") or relative in ("scene.xml", "foam.png")
        ):
            continue
        path = source / relative
        if not path.is_file():
            raise FileNotFoundError(f"Missing cell-cycle input: {path}")
        if digest(path) != expected:
            raise ValueError(f"SHA-256 mismatch for {relative}")
        checked[relative] = expected
    return {"scene_sha256": checked["scene.xml"], "files": checked}
