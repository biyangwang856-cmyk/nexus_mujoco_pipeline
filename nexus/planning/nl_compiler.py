"""Offline scene recipes with optional, explicitly enabled Qwen planning."""
from dataclasses import asdict
import json
import re

from nexus import enable_legacy_imports
from nexus.plugins import load_plugin
from nexus.core.asset_registry import AssetRegistry
from nexus.core.contracts import SceneSpec, SkillPlan
from nexus.core.scene_registry import SceneRegistry
from nexus.core.skill_registry import SkillRegistry


class NLCompiler:
    def __init__(self, assets=None, skills=None, scenes=None, *, api=None):
        self.assets = assets or AssetRegistry()
        self.skills = skills or SkillRegistry()
        self.scenes = scenes or SceneRegistry()
        self.api = api

    def prompt(self, scene: SceneSpec) -> str:
        catalog = {
            "scene": asdict(scene),
            "default_plan": asdict(self._offline(scene, "", {})),
            "scenes": [s.id for s in self.scenes.list()],
            "assets": [{"id": a.id, "description": a.description, "kind": a.kind}
                       for a in self.assets.list()],
            "skills": self.skills.to_llm_catalog(self.assets.get(scene.robot).capabilities),
        }
        return ("Return JSON with goal, params and steps for this exact scene. Each step is a flat "
                "object with skill and its declared arguments. Preserve the requested object roles, "
                "quantities and scene goal. Use only the registered capabilities. Return supported=false "
                "for unsupported instructions.\n" + json.dumps(catalog, ensure_ascii=False))

    def _offline(self, scene, instruction, params):
        if scene.plugin:
            plugin = load_plugin(scene.plugin)
            return plugin.make_plan(scene, instruction, **params)
        if scene.goal == "stack" and instruction:
            # Explicit roles protect the offline recipe from reversed or unrelated requests.
            names = re.findall(r"red(?:_cube)?|blue(?:_cube)?|红|蓝", instruction.lower())
            colors = ["red_cube" if word.startswith(("red", "红")) else "blue_cube" for word in names]
            if (tuple(colors) != scene.stack_target()
                    or not re.search(r"叠|堆|摞|上|\bon(?:to)?\b|\bstack\b", instruction, re.I)
                    or re.search(r"不要|禁止|别把|\bnot\b|don't", instruction, re.I)):
                raise ValueError("Instruction does not match the saved stacking goal")
        return SkillPlan(scene.goal, scene.steps, {**scene.params, **params}, instruction)

    def compile(self, scene: SceneSpec | str, instruction: str = "", *, qwen=False, **params) -> SkillPlan:
        if isinstance(scene, str):
            scene = self.scenes.get(scene)
        if qwen or self.api is not None:
            try:
                api = self.api
                if api is None:
                    enable_legacy_imports()
                    from qwen_backend import QwenAPI
                    api = QwenAPI()
                reply, _ = api.request("chat/completions", {
                    "model": "qwen-plus", "temperature": 0, "enable_thinking": False,
                    "response_format": {"type": "json_object"},
                    "messages": [{"role": "system", "content": self.prompt(scene)},
                                 {"role": "user", "content": instruction}],
                })
            except (OSError, RuntimeError):
                plan = self._offline(scene, instruction, params)
            else:
                result = json.loads(reply["choices"][0]["message"]["content"])
                if result.get("supported") is False:
                    raise ValueError("Planner rejected unsupported instruction")
                plan = SkillPlan(result["goal"], result["steps"],
                                 {**scene.params, **result.get("params", {}), **params}, instruction)
        else:
            plan = self._offline(scene, instruction, params)
        self.skills.validate_plan(plan, scene, self.assets.get(scene.robot).capabilities)
        return plan
