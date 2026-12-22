"""Reusable Linker Hand O6 dexterous manipulation skill primitives (6 active DOFs/hand).

Distilled from the 15-stage G2/O6 coin-cell workflow and shared across G2/O6 laboratory
workstations (including ultrasonic cleaning, balance operation, pipetting, and crimping).
"""
from nexus.core.contracts import SkillSpec
from nexus.core.skill_registry import BaseSkill, register_skill

_DEX = ("dexterous_o6",)
_HAND = {"type": "string", "enum": ["left", "right"]}
_OBJ = {"type": "string", "role": "object"}


@register_skill
class O6PrecisionPinchPlace(BaseSkill):
    """Thumb-index fingertip precision pinch and placement (Stages 15 & ultrasonic cleaner part loading)."""

    spec = SkillSpec(
        name="o6_precision_pinch_place",
        description="使用 Linker O6 拇指与食指指尖精密捏取目标物体并平稳放置到指定目标位（适用于扣式电池成品取放、超声清洗练习件入篮/取回）",
        parameters={"object": _OBJ, "target": {"type": "string"}, "hand": _HAND},
        preconditions=("empty",),
        effects=("at:{object}:{target}",),
        capabilities=_DEX,
    )

    def execute(self, ctx, **params):
        raise RuntimeError("o6_precision_pinch_place runs via a G2/O6 dexterous-hand plugin runtime")


@register_skill
class O6FingerTwistAndPress(BaseSkill):
    """Thumb-index rotary twist and axial press (Stage 14 relief valve & SCIENTZ ultrasonic cleaner dial)."""

    spec = SkillSpec(
        name="o6_finger_twist_and_press",
        description="使用 Linker O6 拇指与食指捏合旋转旋钮/阀门或轴向按压确认启动（适用于 MSK-110 卸压阀、SCIENTZ 超声清洗仪定时旋钮）",
        parameters={
            "target": {"type": "string"},
            "hand": _HAND,
            "action": {"type": "string", "enum": ["twist_cw", "twist_ccw", "press_confirm", "press_start"]},
            "value": {"type": "number", "required": False},
        },
        preconditions=(),
        effects=("actuated:{target}:{action}",),
        capabilities=_DEX,
    )

    def execute(self, ctx, **params):
        raise RuntimeError("o6_finger_twist_and_press runs via a G2/O6 dexterous-hand plugin runtime")


@register_skill
class O6TweezerGraspPark(BaseSkill):
    """Five-finger wrap grasp and return of precision tweezers (Stages 1, 2, 12)."""

    spec = SkillSpec(
        name="o6_tweezer_grasp_park",
        description="使用 Linker O6 五指包握精密镊子、旋腕对槽或归位至蓝/红盖支架",
        parameters={"hand": _HAND, "mode": {"type": "string", "enum": ["pickup", "align_slot", "park"]}},
        preconditions=(),
        effects=("tweezer_state:{mode}",),
        capabilities=_DEX,
    )

    def execute(self, ctx, **params):
        raise RuntimeError("o6_tweezer_grasp_park runs via a G2/O6 dexterous-hand plugin runtime")


@register_skill
class O6TweezerMicroManipulate(BaseSkill):
    """Thumb-index driven tweezer micro-pick, placement, and sub-mm leveling (Stages 3–6, 9–11)."""

    spec = SkillSpec(
        name="o6_tweezer_micro_manipulate",
        description="通过 O6 拇指/食指捏合驱动镊尖闭合，完成薄片/底壳/隔膜/垫片/顶盖的夹取、微调对齐与入模",
        parameters={
            "object": _OBJ,
            "target": {"type": "string"},
            "hand": _HAND,
            "operation": {"type": "string", "enum": ["seat", "place", "nudge_align", "level", "load_die"]},
        },
        preconditions=(),
        effects=("micro_placed:{object}:{target}",),
        capabilities=_DEX,
    )

    def execute(self, ctx, **params):
        raise RuntimeError("o6_tweezer_micro_manipulate runs via a G2/O6 dexterous-hand plugin runtime")


@register_skill
class O6BimanualPipetteDose(BaseSkill):
    """Left O6 tripod hold + right O6 pinky plunger actuation for 100 uL dosing (Stages 7–8)."""

    spec = SkillSpec(
        name="o6_bimanual_pipette_dose",
        description="双灵巧手协同移液：左手拇/食/中三指稳持移液枪，右手小指精准按压与释放活塞完成吸液/滴加",
        parameters={
            "phase": {"type": "string", "enum": ["aspirate", "dispense"]},
            "dose_ul": {"type": "number", "minimum": 10, "maximum": 100},
        },
        preconditions=(),
        effects=("pipette_phase:{phase}",),
        capabilities=_DEX,
    )

    def execute(self, ctx, **params):
        raise RuntimeError("o6_bimanual_pipette_dose runs via a G2/O6 dexterous-hand plugin runtime")


@register_skill
class O6PowerGraspLever(BaseSkill):
    """Full-palm five-finger power grasp for hydraulic press lever actuation (Stage 13)."""

    spec = SkillSpec(
        name="o6_power_grasp_lever",
        description="使用 Linker O6 全掌五指力握（Power Grasp）驱动 MSK-110 手动液压压杆完成往复压封",
        parameters={"target": {"type": "string"}, "hand": _HAND},
        preconditions=(),
        effects=("lever_cycled:{target}",),
        capabilities=_DEX,
    )

    def execute(self, ctx, **params):
        raise RuntimeError("o6_power_grasp_lever runs via a G2/O6 dexterous-hand plugin runtime")
