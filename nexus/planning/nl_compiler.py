"""Offline stage planning and scene recipes, with optional Qwen planning."""
from dataclasses import asdict
import json
import re

from nexus import enable_legacy_imports
from nexus.plugins import load_plugin
from nexus.core.asset_registry import AssetRegistry
from nexus.core.contracts import SceneSpec, SkillPlan
from nexus.core.scene_registry import SceneRegistry
from nexus.core.skill_registry import SkillRegistry
from .stage import identifier, plan_stage, stage_instruction


class NLCompiler:
    def __init__(self, assets=None, skills=None, scenes=None, *, api=None):
        self.assets = assets or AssetRegistry()
        self.skills = skills or SkillRegistry()
        self.scenes = scenes or SceneRegistry()
        self.api = api

    def resolve_scene(self, instruction: str) -> SceneSpec:
        """Resolve a registered scene referenced directly in a natural-language instruction."""
        if not instruction or not instruction.strip():
            raise ValueError("Provide --scene or a non-empty --instruction referencing a scene")
        lower = instruction.lower()
        matches = [scene for scene in self.scenes.list() if re.search(identifier(scene.id), lower, re.I)]
        if len(matches) == 1:
            return matches[0]
        if len(matches) > 1:
            raise ValueError(f"Instruction matched multiple scenes: {[s.id for s in matches]}")
        # Fall back to unambiguous robot + stacking intent for built-in tabletop scenes.
        if re.search(r"franka|panda", lower) and re.search(r"红|red", lower) and re.search(r"蓝|blue", lower):
            return self.scenes.get("franka_red_blue_stack")
        raise ValueError(
            "Could not resolve a registered scene from instruction. "
            f"Specify --scene or mention one of: {[s.id for s in self.scenes.list()]}"
        )

    def prompt(self, scene: SceneSpec) -> str:
        catalog = {
            "scene": asdict(scene),
            "default_plan": None if scene.is_pure else asdict(self._offline(scene, "", {})),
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
        if scene.is_pure:
            return plan_stage(scene, instruction, params, self.assets.get(scene.robot).capabilities, self.skills)
        if scene.goal == "stack" and instruction:
            # Ignore the scene identifier itself when extracting ordered object role mentions.
            cleaned = re.sub(re.escape(scene.id), " ", instruction, flags=re.I)
            names = re.findall(r"red(?:_cube)?|blue(?:_cube)?|红|蓝", cleaned.lower())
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
            if scene.is_pure:
                stage_instruction(scene, instruction)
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
