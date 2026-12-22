"""Resolve stage instructions against the current scene and provider catalog."""
from dataclasses import asdict
import json
import re

from nexus import enable_legacy_imports
from nexus.assets.asset_registry import AssetRegistry
from nexus.core.contracts import SceneSpec, SkillPlan
from nexus.core.errors import PlanningError
from nexus.core.skill_registry import SkillRegistry
from nexus.scenes.scene_registry import SceneRegistry
from nexus.skills.instructions import identifier, plan_stage, stage_instruction


class NLCompiler:
    def __init__(self, assets=None, skills=None, scenes=None, *, api=None):
        self.assets = assets or AssetRegistry()
        self.skills = skills or SkillRegistry()
        self.scenes = scenes or SceneRegistry()
        self.api = api

    def resolve_scene(self, instruction: str) -> SceneSpec:
        matches = [s for s in self.scenes.list() if re.search(identifier(s.id), instruction, re.I)]
        if len(matches) != 1:
            raise PlanningError("Mention exactly one registered scene in the instruction or supply --scene")
        return matches[0]

    def prompt(self, scene: SceneSpec) -> str:
        entries = [self.assets.get(e.asset) for e in scene.entities]
        catalog = {
            "scene": asdict(scene),
            "assets": [{"id": a.id, "description": a.description, "kind": a.kind,
                        "sites": a.sites, "controls": a.controls} for a in entries],
            "skills": self.skills.to_llm_catalog(self.assets.get(scene.robot).capabilities),
        }
        return ("Return JSON with goal (a list of effect facts), params and steps. "
                "Use only names from this scene and flat calls to the listed skills. "
                "Return supported=false for unsupported instructions.\n" + json.dumps(catalog, ensure_ascii=False))

    def compile(self, scene: SceneSpec | str, instruction: str = "", *, qwen=False, **params) -> SkillPlan:
        if isinstance(scene, str):
            scene = self.scenes.get(scene)
        capabilities = self.assets.get(scene.robot).capabilities
        if qwen or self.api is not None:
            stage_instruction(scene, instruction)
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
            result = json.loads(reply["choices"][0]["message"]["content"])
            if result.get("supported") is False:
                raise PlanningError("Planner rejected unsupported instruction")
            plan = SkillPlan(scene.id, result["steps"], "llm", params={**result.get("params", {}), **params},
                             instruction=instruction, goal=result["goal"])
        else:
            plan = plan_stage(scene, instruction, params, capabilities, self.assets)
        self.skills.validate_plan(plan, scene, self.assets, capabilities)
        return plan
