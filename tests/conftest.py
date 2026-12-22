"""Physical metadata shared by tool execution and evidence tests."""
import os

import pytest

from nexus import ROOT


def pytest_configure(config):
    config.addinivalue_line("markers", "assets(*bundles): requires external bundles under assets/")


@pytest.hookimpl(tryfirst=True)
def pytest_runtest_setup(item):
    """Skip tests whose external bundles are absent. NEXUS_REQUIRE_ASSETS=1 turns this into a failure."""
    missing = sorted({bundle for marker in item.iter_markers("assets") for bundle in marker.args
                      if not (ROOT / "assets" / bundle).is_dir()})
    if not missing:
        return
    message = "Missing external asset bundles: " + ", ".join(f"assets/{b}" for b in missing) + \
        " (see README section 3)"
    if os.environ.get("NEXUS_REQUIRE_ASSETS") == "1":
        pytest.fail(message, pytrace=False)
    pytest.skip(message)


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
