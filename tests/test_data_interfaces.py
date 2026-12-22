"""Small, real camera recordings exercise the rendering and export boundaries."""

import json
from dataclasses import replace

import av
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest


@pytest.fixture
def episode(tmp_path):
    from nexus.core.contracts import AcceptanceReport, EpisodeBundle

    xml = tmp_path / "scene.xml"
    xml.write_text("""
        <mujoco>
          <worldbody>
            <camera name="top" pos="0 0 1" fovy="60"/>
            <geom type="plane" size="1 1 .01" rgba=".2 .2 .2 1"/>
            <body pos="0 0 .05">
              <joint name="x" type="slide" axis="1 0 0"/>
              <geom type="box" size=".05 .05 .05" rgba="1 0 0 1"/>
            </body>
          </worldbody>
          <actuator><position joint="x"/></actuator>
        </mujoco>
    """)
    frames = [
        {"time": 5 + i / 50, "qpos": [x], "ctrl": [0.25], "state": [x], "action": [0.25]}
        for i, x in enumerate([0, 0.25, -0.25])
    ]
    return EpisodeBundle(scene_xml=xml, robot="g2crsb90d", instruction="移动红块", frames=frames,
                         cameras=("top",), acceptance=AcceptanceReport(True, {"sync": True}),
                         state_names=("x",), action_names=("target_x",))


@pytest.fixture
def rendered(tmp_path, episode):
    from nexus.rendering.mujoco_renderer import render_episode

    return render_episode(episode, tmp_path / "render", width=96, height=72)


def test_replay_tracks_the_moving_geom_in_all_modalities(rendered):
    depth = np.load(rendered["top"]["depth"])
    mask = np.load(rendered["top"]["segmentation"])
    assert depth.dtype == np.float32 and mask.dtype == np.int32
    assert depth.shape == mask.shape == (3, 72, 96)
    np.testing.assert_allclose(depth[:, 36, 48], [0.9, 1, 1], atol=1e-4)
    assert mask[:, 36, 48].tolist() == [1, 0, 0]
    with av.open(str(rendered["top"]["rgb"])) as recording:
        images = [frame.to_ndarray(format="rgb24") for frame in recording.decode(video=0)]
    assert len(images) == 3
    for i, x in enumerate([48, 64, 32]):
        assert mask[i, 36, x] == 1
        assert images[i][36, x, 0] > int(images[i][36, x, 1]) + 80


@pytest.mark.parametrize("field", ["qpos", "ctrl"])
def test_replay_rejects_broadcastable_scalars(tmp_path, episode, field):
    from nexus.rendering.mujoco_renderer import render_episode

    # Numpy would otherwise silently copy a single scalar into every DOF.
    episode.frames[0][field] = 0.7
    with pytest.raises(ValueError, match=field):
        render_episode(episode, tmp_path / "invalid")


def test_rejected_or_desynchronized_episodes_are_not_published(tmp_path, episode, rendered):
    from nexus.core.contracts import AcceptanceReport
    from nexus.data.exporter import export_episode

    root = tmp_path / "dataset"
    with pytest.raises(ValueError, match="accept"):
        export_episode(replace(episode, acceptance=AcceptanceReport(False, {})), rendered, root)
    with pytest.raises(ValueError, match="frames"):
        export_episode(replace(episode, frames=episode.frames[:2]), rendered, root)
    delayed = [*episode.frames[:2], dict(episode.frames[-1], time=5.2)]
    with pytest.raises(ValueError, match="time"):
        export_episode(replace(episode, frames=delayed), rendered, root)
    assert not root.exists()


def test_ingest_plugin_and_legacy_shards_round_trip(tmp_path, episode, rendered):
    from nexus.data.ingest_interface import (
        IngestRequest, IngestResult, TrajectoryIngester, get_ingester, register_ingester,
    )
    from nexus.data.reader import verify_dataset

    @register_ingester("single-camera")
    class CameraLog(TrajectoryIngester):
        def ingest(self, request):
            return IngestResult(episode, {"top": request.source})

    req = IngestRequest(source=rendered["top"]["rgb"], robot=episode.robot,
                        instruction=episode.instruction)
    root = get_ingester("single-camera")().export(req, tmp_path / "dataset")
    info = verify_dataset(root)
    assert info["features"]["observation.state"]["names"] == ["x"]
    assert info["features"]["action"]["names"] == ["target_x"]
    data = pq.read_table(root / "data/chunk-000/file-000.parquet")
    assert data["action"].type == pa.list_(pa.float32(), 1)
    assert data["observation.state"].to_pylist() == [[0], [0.25], [-0.25]]
    np.testing.assert_allclose(data["timestamp"].to_numpy(), [0, 0.02, 0.04])
    control = json.loads((root / "control-spec.json").read_text())
    assert control["recorded_time_origin_s"] == 5.0
    manifest = json.loads((root / "files-manifest.json").read_text())
    paths = {item["path"] for item in manifest["files"]}
    assert {"control-spec.json", "meta/info.json", "meta/stats.json", "meta/tasks.parquet",
            "meta/episodes/chunk-000/file-000.parquet", "meta/nexus_lineage.jsonl",
            "data/chunk-000/file-000.parquet",
            "videos/observation.images.top/chunk-000/file-000.mp4"} == paths


@pytest.mark.parametrize("damage", ["schema", "task schema", "episode schema", "rows", "manifest"])
def test_readback_rejects_corrupt_shards(tmp_path, episode, rendered, damage):
    from nexus.data.exporter import export_episode
    from nexus.data.reader import verify_dataset

    root = export_episode(episode, rendered, tmp_path / "dataset")
    path = root / "data/chunk-000/file-000.parquet"
    data = pq.read_table(path)
    if damage == "schema":
        pq.write_table(data.drop(["action"]), path)
    elif damage == "task schema":
        tasks = pa.table({"task_index": [0.0], "task": [episode.instruction]})
        pq.write_table(tasks, root / "meta/tasks.parquet")
    elif damage == "episode schema":
        path = root / "meta/episodes/chunk-000/file-000.parquet"
        episodes = pq.read_table(path)
        pq.write_table(episodes.drop(["data/file_index"]), path)
    elif damage == "rows":
        pq.write_table(data.slice(0, 1), path)
    else:
        (root / "control-spec.json").write_text("{}")
    with pytest.raises(ValueError, match=damage):
        verify_dataset(root)


def test_readback_decodes_published_clips(tmp_path, episode, rendered):
    from nexus.data.exporter import export_episode
    from nexus.data.reader import verify_dataset
    from nexus.rendering.mujoco_renderer import render_episode

    root = export_episode(episode, rendered, tmp_path / "dataset")
    shorter = render_episode(replace(episode, frames=episode.frames[:2]), tmp_path / "short", 96, 72)
    shorter["top"]["rgb"].replace(root / "videos/observation.images.top/chunk-000/file-000.mp4")
    with pytest.raises(ValueError, match="frames"):
        verify_dataset(root)


def test_extension_hooks_dispatch_and_reject_invalid_providers(tmp_path, episode, rendered):
    from nexus.data.augment_interface import (
        AugmentRequest, ObjectPose, TrajectoryAugmenter, get_augmenter, register_augmenter,
    )
    from nexus.rendering.photoreal_interface import (
        PhotorealRenderer, PhotorealRequest, get_renderer, register_renderer,
    )

    @register_augmenter("translate")
    class Translate(TrajectoryAugmenter):
        def augment(self, request):
            x = request.object_poses["cube"].position[0]
            return [replace(request.episode, frames=[dict(f, qpos=[f["qpos"][0] + x])
                                                     for f in request.episode.frames])]

        def diversity(self, episodes):
            return {"initial_x_range": np.ptp([ep.frames[0]["qpos"][0] for ep in episodes])}

    @register_renderer("preview")
    class Preview(PhotorealRenderer):
        def render(self, request):
            return {camera: files["rgb"] for camera, files in request.rendered.items()}

    augmenter = get_augmenter("translate")()
    request = AugmentRequest(episode, {"cube": ObjectPose(position=(0.15, 0, 0))})
    shifted, = augmenter.augment(request)
    assert augmenter.diversity([episode, shifted]) == {"initial_x_range": 0.15}
    preview = get_renderer("preview")().render(PhotorealRequest(episode, rendered, tmp_path))
    assert preview["top"].is_file()
    with pytest.raises(ValueError):
        register_augmenter("translate")(Translate)
    with pytest.raises(TypeError):
        register_renderer("bad")(Translate)
    with pytest.raises(TypeError):
        register_renderer("abstract")(PhotorealRenderer)
    with pytest.raises(KeyError):
        get_renderer("translate")


def test_export_records_action_alignment_and_requires_checks(tmp_path, episode, rendered):
    from nexus.core.contracts import AcceptanceReport
    from nexus.data.exporter import export_episode

    with pytest.raises(ValueError, match="accept"):
        export_episode(replace(episode, acceptance=AcceptanceReport(True, {})), rendered, tmp_path / "rejected")
    root = export_episode(replace(episode, action_timing="next_interval"), rendered, tmp_path / "accepted")
    assert json.loads((root / "control-spec.json").read_text())["action_timing"] == "next_interval"
