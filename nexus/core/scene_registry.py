from dataclasses import asdict
from pathlib import Path

import yaml

from nexus import ROOT
from .contracts import SceneSpec, read_spec


class SceneRegistry:
    def __init__(self, root: Path = ROOT / "library/scenes"):
        self.root = Path(root)
        self.discover()

    def discover(self) -> list[SceneSpec]:
        scenes = {}
        for path in sorted(self.root.rglob("scene.yaml")):
            scene = SceneSpec(**read_spec(path))
            if scene.id in scenes:
                raise ValueError(f"Duplicate scene ID: {scene.id}")
            scenes[scene.id] = scene
        self._scenes = scenes
        return self.list()

    def list(self) -> list[SceneSpec]:
        return list(self._scenes.values())

    def get(self, scene_id: str) -> SceneSpec:
        return self._scenes[scene_id]

    @staticmethod
    def create_from_spec(spec: dict | str | Path | SceneSpec) -> SceneSpec:
        if isinstance(spec, SceneSpec):
            return spec
        return SceneSpec(**(spec if isinstance(spec, dict) else read_spec(Path(spec))))

    def save(self, spec: SceneSpec | dict, overwrite: bool = False) -> SceneSpec:
        scene = self.create_from_spec(spec)
        path = self.root / scene.id / "scene.yaml"
        if scene.id in self._scenes and not overwrite:
            raise FileExistsError(scene.id)
        path.parent.mkdir(parents=True, exist_ok=True)
        doc = asdict(scene)
        for key in ("plugin", "goal", "steps", "params", "cameras"):
            if not doc[key]:
                del doc[key]
        with path.open("w" if overwrite else "x", encoding="utf-8") as stream:
            yaml.safe_dump(doc, stream, allow_unicode=True, sort_keys=False)
        self._scenes[scene.id] = scene
        if self.root.resolve() == (ROOT / "library/scenes").resolve():
            from .scene_catalog import update_scene_catalog

            update_scene_catalog(self.list())
        return scene
