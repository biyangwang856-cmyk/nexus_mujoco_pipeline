"""Registered V2 skill descriptors for the 15-stage G2/O6 coin-cell workflow."""
from nexus.core.contracts import SkillSpec
from nexus.core.skill_registry import BaseSkill, register_skill
from .contracts import STAGE_SPECS


def _make_stage_skill(index: int, name: str, description: str, defaults: dict):
    pre = ("empty",) if index == 1 else (f"o6_stage_{index - 1}_done",)
    eff = (f"o6_stage_{index}_done",)
    params = {}
    if "dose_ul" in defaults:
        params["dose_ul"] = {"type": "number", "minimum": 100, "maximum": 100}

    class _StageSkill(BaseSkill):
        spec = SkillSpec(
            name=name,
            description=description,
            parameters=params,
            preconditions=pre,
            effects=eff,
            capabilities=("cell_cycle",),
        )

        def execute(self, ctx, **kwargs):
            # Executed as part of the synchronized 15-stage cell_cycle replay/import runtime.
            raise RuntimeError(f"{name} runs through the synchronized cell_cycle plugin runtime")

    _StageSkill.__name__ = "".join(part.capitalize() for part in name.split("_"))
    _StageSkill.__qualname__ = _StageSkill.__name__
    return register_skill(_StageSkill)


STAGE_SKILL_CLASSES = {
    name: _make_stage_skill(idx, name, desc, defaults)
    for idx, (name, desc, defaults) in enumerate(STAGE_SPECS, start=1)
}
