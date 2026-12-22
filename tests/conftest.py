"""Physical metadata shared by tool execution and evidence tests."""
import pytest


@pytest.fixture
def tweezer_meta():
    from nexus.assets.asset_registry import AssetRegistry

    asset = AssetRegistry().get("blab_tweezers")
    return {"instruments": {asset.id: {"body": asset.metadata["body"],
                                       "sites": asset.sites, "controls": asset.controls}}}


@pytest.fixture
def red_stack_plan():
    """Keep the separate approach and lift steps visible to evidence and replay tests."""
    from nexus.core.contracts import SkillPlan

    return SkillPlan("stack_red_on_blue", [
        {"skill": "grasp", "object": "red_cube"},
        {"skill": "lift", "object": "red_cube"},
        {"skill": "place_on", "object": "red_cube", "target": "blue_cube"},
        {"skill": "retreat"},
    ], "task", instruction="将桌面上的红色方块放在蓝色方块上", goal=["on:red_cube:blue_cube"])
