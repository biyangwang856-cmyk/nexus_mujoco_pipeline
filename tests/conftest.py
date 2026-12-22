"""Physical metadata shared by tool execution and evidence tests."""
import pytest


@pytest.fixture
def tweezer_meta():
    from nexus.assets.asset_registry import AssetRegistry

    asset = AssetRegistry().get("blab_tweezers")
    return {"instruments": {asset.id: {"body": asset.metadata["body"],
                                       "sites": asset.sites, "controls": asset.controls}}}
