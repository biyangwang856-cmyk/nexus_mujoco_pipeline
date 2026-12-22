from dataclasses import replace
import json

import mujoco
import pytest
import yaml

from nexus.assets.asset_registry import AssetRegistry
from nexus.core.contracts import SceneSpec, SkillPlan, SkillSpec
from nexus.scenes.scene_registry import SceneRegistry
from nexus.core.skill_registry import BaseSkill, SkillRegistry
from nexus.core.registry import register_skill
from nexus.planning.nl_compiler import NLCompiler
from nexus.scenes.compiler import SceneCompiler
from nexus.scenes.gates import SceneGates


def submission(path, **geometry):
    path.mkdir(exist_ok=True)
    spec = dict(id="sample", kind="object", description="小球",
                geometry=dict(type="primitive", shape="sphere", size=[0.02], mass=0.03) | geometry)
    (path / "asset.yaml").write_text(yaml.safe_dump(spec))
    return path


def test_registration_validates_before_overwrite(tmp_path):
    assets = AssetRegistry(tmp_path / "lib")
    source = submission(tmp_path / "source")
    result = assets.register(source)
    assert result.id == "sample"
    assert assets.get("sample") == assets.search("小球")[0]
    assert assets.validate("sample")["mass"] == pytest.approx(0.03)
    with pytest.raises(FileExistsError):
        assets.register(source)
    for bad in (0, -3, float("nan")):
        with pytest.raises(ValueError):
            assets.register(submission(source, mass=bad), overwrite=True)
    assert AssetRegistry(tmp_path / "lib").get("sample").geometry["mass"] == 0.03


def test_reject_invalid_id_and_static_object(tmp_path):
    source = tmp_path / "src"
    source.mkdir()
    reg = AssetRegistry(tmp_path / "lib")
    (source / "asset.yaml").write_text("id: ../escape\nkind: object\nmjcf: bad.xml")
    with pytest.raises(ValueError):
        reg.register(source)
    (source / "asset.yaml").write_text("id: sample\nkind: object\nmjcf: bad.xml")
    (source / "bad.xml").write_text('<mujoco><worldbody><body name="sample"><geom size=".1"/></body></worldbody></mujoco>')
    with pytest.raises(ValueError, match="free"):
        reg.register(source)


def test_scene_round_trip_and_layout(tmp_path):
    scene = SceneRegistry().get("franka_tabletop_cubes")
    reg = SceneRegistry(tmp_path / "scenes")
    reg.save(replace(scene, id="my_stack"))
    clone = SceneRegistry(reg.root).get("my_stack")
    assert clone.objects == scene.objects
    with pytest.raises(FileExistsError):
        reg.save(clone)
    compiler = SceneCompiler()
    xml, meta = compiler.compile(clone, tmp_path / "build", seed=1)
    assert json.loads((xml.parent / "scene_meta.json").read_text()) == meta
    assert compiler.compile(clone, tmp_path / "again", seed=1)[1]["objects"] == meta["objects"]
    assert compiler.compile(clone, tmp_path / "new", seed=2)[1]["objects"] != meta["objects"]
    with pytest.raises(ValueError, match="placement"):
        compiler.compile(replace(clone, layout=dict(mode="random_region", region_xy=[[.4,.401],[0,.001]])),
                         tmp_path / "bad")
    fixed = dict(mode="fixed", positions={"red_cube":[.45,.1], "blue_cube":[.45,-.1]})
    xml, meta = compiler.compile(replace(clone, layout=fixed), tmp_path / "fixed")
    assert meta["objects"]["red_cube"]["pos"][:2] == [.45, .1]
    assert mujoco.MjModel.from_xml_path(str(xml)).ncam == 2
    fixed["positions"]["blue_cube"] = [.45,.1]
    with pytest.raises(ValueError):
        compiler.compile(replace(clone, layout=fixed), tmp_path / "overlap")


@pytest.mark.parametrize("fault", ["gravity", "weld", "penetration", "unsupported"])
def test_gates_reject_bad_scene(tmp_path, fault):
    import xml.etree.ElementTree as ET
    xml, meta = SceneCompiler().compile(SceneRegistry().get("franka_tabletop_cubes"), tmp_path)
    tree = ET.parse(xml)
    if fault == "gravity":
        tree.find("option").set("gravity", "0 0 0")
    if fault == "weld":
        eq = ET.SubElement(tree.getroot(), "equality")
        ET.SubElement(eq, "weld", body1="red_cube", body2="blue_cube")
    if fault == "penetration":
        tree.find(".//body[@name='red_cube']").set("pos", ".4 0 0")
    if fault == "unsupported":
        tree.find(".//body[@name='red_cube']").set("pos", "5 0 .02")
    tree.write(xml)
    with pytest.raises(ValueError):
        SceneGates.verify(xml, meta)


def test_symbolic_plan_and_catalog():
    scene = SceneRegistry().get("franka_tabletop_cubes")
    skills = SkillRegistry()
    plan = NLCompiler().compile(scene, "stack the red cube on the blue cube")
    assert [s["skill"] for s in plan.steps] == ["grasp","lift","place_on","retreat"]
    assert skills.validate_plan(plan, scene, AssetRegistry(), ["manipulation"])
    assert not skills.to_llm_catalog([])
    assert "place_on" in json.dumps(skills.to_llm_catalog(["manipulation"]))
    for bad in [plan.steps[1:], plan.steps[:1]*2, [{"skill":"grasp","object":"absent"}],
                [{"skill":"grasp","object":"red_cube","bad":1}], [{"skill":"nonsense"}]]:
        with pytest.raises(ValueError):
            skills.validate_plan(replace(plan, steps=bad), scene, AssetRegistry(), ["manipulation"])
    with pytest.raises(ValueError):
        skills.validate_plan(plan, scene, AssetRegistry(), [])
    assert NLCompiler().compile(scene, "put the blue cube on the red cube").goal == ["on:blue_cube:red_cube"]


def test_custom_skill_invoked(tmp_path):
    from nexus.runtime.runner import EpisodeRunner

    @register_skill
    class Dwell(BaseSkill):
        spec = SkillSpec("test_dwell", "hold", {"seconds":{"type":"number","minimum":0.1}},
                         capabilities=("manipulation",))

        def execute(self, ctx, **params):
            ctx.robot.wait(params["seconds"])

        def verify(self, evidence, **params):
            return len(evidence.frames) >= 10

    scene = SceneRegistry().get("franka_tabletop_cubes")
    plan = SkillPlan("dwell", [dict(skill="test_dwell", seconds=.3)], "task")
    result = EpisodeRunner().run(scene, plan, tmp_path)
    assert result.acceptance.accepted
    with pytest.raises(ValueError):
        SkillRegistry().validate_plan(replace(plan, steps=[dict(skill="test_dwell", seconds=-1)]),
                                      scene, AssetRegistry(), ["manipulation"])


def test_mesh_submission_build_is_portable(tmp_path):
    """Attach a child MJCF with its own meshdir and move the compiled directory."""
    import shutil
    source = tmp_path / "demo"
    (source / "meshes").mkdir(parents=True)
    (source / "meshes/demo.obj").write_text(
        "v 0 0 0\nv .01 0 0\nv 0 .01 0\nv 0 0 .01\nf 1 3 2\nf 1 2 4\nf 2 3 4\nf 3 1 4\n")
    (source / "asset.yaml").write_text("id: demo\nkind: object\nmjcf: object.xml")
    (source / "object.xml").write_text("""
    <mujoco>
      <compiler meshdir="meshes"/>
      <asset><mesh name="demo" file="demo.obj"/></asset>
      <worldbody><body name="demo"><freejoint/>
        <geom size=".02 .02 .02" type="box" mass=".05"/>
        <geom type="mesh" mesh="demo" contype="0" conaffinity="0" mass="0"/>
      </body></worldbody>
    </mujoco>""")
    root = tmp_path / "lib"
    shutil.copytree("library/assets/robots/franka_panda", root / "robots/franka_panda")
    reg = AssetRegistry(root)
    reg.register(source)
    scene = SceneSpec("demo_scene", "franka_panda", objects=["demo"], layout={"positions":{"demo":[.45,0]}})
    xml, _ = SceneCompiler(reg).compile(scene, tmp_path / "compiled")
    shutil.rmtree(root)
    shutil.rmtree(source)
    moved = xml.parent.rename(tmp_path / "moved") / "scene.xml"
    assert str(tmp_path) not in moved.read_text()
    reloaded = mujoco.MjModel.from_xml_path(str(moved))
    assert reloaded.nmesh >= 1 and reloaded.mesh("demo_demo").id >= 0


def test_bad_include_cannot_replace_working_asset(tmp_path):
    registry = AssetRegistry(tmp_path / "assets")
    path = submission(tmp_path / "source")
    registry.register(path)
    (path / "asset.yaml").write_text("id: sample\nkind: object\nmjcf: obj.xml")
    (path / "obj.xml").write_text('<mujoco><worldbody><include file="../body.xml"/></worldbody></mujoco>')
    (path.parent / "body.xml").write_text(
        '<mujocoinclude><body name="sample"><freejoint/><geom size=".02"/></body></mujocoinclude>')
    with pytest.raises(ValueError):
        registry.register(path, overwrite=True)
    assert registry.validate("sample")["mass"] == pytest.approx(.03)


def test_duplicate_manifest_rejected(tmp_path):
    registry = AssetRegistry(tmp_path / "assets")
    path = submission(tmp_path / "source")
    submission(path / "nested")
    with pytest.raises(ValueError):
        registry.register(path)


def test_task_cannot_bypass_symbolic_preconditions():
    from nexus.tasks.task_registry import TaskRegistry
    from nexus.planning.task_plan import task_plan

    task = TaskRegistry().get("stack_red_on_blue")
    scene = SceneRegistry().get(task.scene)
    plan = replace(task_plan(task), steps=task.steps[1:])
    with pytest.raises(ValueError, match="preconditions"):
        SkillRegistry().validate_plan(plan, scene, AssetRegistry(), ["manipulation"], task=task)
