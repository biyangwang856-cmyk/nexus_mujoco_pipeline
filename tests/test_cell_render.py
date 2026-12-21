"""Camera tests use a small articulated rig and PyAV. No station assets or OpenGL required."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import av
import mujoco as mj
import numpy as np

from cell_cycle import render, lab_views


def rig():
    spec = mj.MjSpec.from_string("""
    <mujoco>
      <worldbody>
        <body name="head_link3"><joint type="slide" axis="1 0 0"/><geom size=".01"/></body>
        <body name="arm_l_end_link"><joint/><geom size=".01"/>
            <camera name="left_wrist"/></body>
        <body name="arm_r_end_link"><joint/><geom size=".01"/>
            <camera name="right_wrist"/></body>
        <camera name="rack"/>
      </worldbody>
    </mujoco>
    """)
    render._mount(spec)
    lab_views.mount(spec)
    return spec.compile()


class TestCellRender(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.model = rig()
        self.record = dict(
            t=np.arange(17) / 250,
            stage=np.ones(17, dtype=int),
            qpos=np.arange(51).reshape(17, 3) / 1000,
        )
        np.savez(self.root / "timeline.npz", **self.record)

    def test_rigid_camera_transforms(self):
        m = self.model
        d = mj.MjData(m)
        mj.mj_fwdPosition(m, d)
        old = d.cam_xpos.copy()
        d.qpos[:] = (0.123, 0.35, -0.7)
        mj.mj_fwdPosition(m, d)
        for name, link in zip(
            render.CAMERAS,
            ("head_link3", "arm_l_end_link", "arm_r_end_link"),
            strict=True,
        ):
            cam, body = m.camera(name), d.body(link)
            self.assertEqual(m.body(cam.bodyid[0]).name, link)
            self.assertFalse(np.allclose(old[cam.id], d.cam_xpos[cam.id]))
            np.testing.assert_allclose(
                d.cam_xpos[cam.id], body.xpos + body.xmat.reshape(3, 3) @ cam.pos
            )
        self.assertEqual(m.camera("lab_wide").bodyid[0], 0)

    def test_observation_grid_and_real_video_timestamps(self):
        seen = []
        with (
            patch.object(render, "build_model", return_value=self.model),
            patch.object(mj, "Renderer") as renderer,
        ):
            # Capture the scene inputs synchronously. Give the encoder a real RGB frame.
            fake = renderer.return_value.__enter__.return_value
            fake.update_scene.side_effect = lambda d, camera, scene_option: seen.append(
                (camera, d.time, d.qpos.copy())
            )
            fake.render.side_effect = lambda out: out.fill(len(seen) * 10)
            out = self.root / "raw"
            report = render.render_videos(self.root, out, frames=3, width=64, height=48)
            self.assertEqual(tuple(report), ("workcell", "left_wrist", "right_wrist"))
            self.assertEqual(len(seen), 9)
            for i, (camera, time, q) in enumerate(seen):
                self.assertEqual(camera, render.CAMERAS[i % 3])
                self.assertEqual(time, (i // 3) / 50)
                np.testing.assert_array_equal(q, self.record["qpos"][5 * (i // 3)])
            for j, name in enumerate(render.CAMERAS):
                info = report[name]
                self.assertEqual(info["decoded_frames"], 3)
                self.assertEqual(info["file"], f"{name}.mp4")
                self.assertEqual((info["codec"], info["pix_fmt"]), ("h264", "yuv420p"))
                with av.open(str(out / info["file"])) as video:
                    frames = list(video.decode(video=0))
                    self.assertEqual([f.time for f in frames], [0, 0.02, 0.04])
                    np.testing.assert_allclose(
                        [f.to_ndarray(format="rgb24").mean() for f in frames],
                        [10 * (j + 1 + 3 * i) for i in range(3)],
                        atol=3,
                    )
            showcase = render.render_showcase(
                self.root, out, frames=4, width=64, height=48
            )
            self.assertEqual(tuple(showcase), ("reference", "full", "details"))
            self.assertEqual(showcase["details"]["decoded_frames"], 4)
            self.assertEqual(
                [v[0] for v in seen[-3:]], ["lab_side2", "lab_wide", "lab_take"]
            )

    def test_incomplete_action_and_bad_geometry_rejected(self):
        for args in [(0, 64, 48), (4, 64, 48), (3, 63, 48), (3, 64, 0)]:
            frames, width, height = args
            with self.subTest(args=args), self.assertRaises(ValueError):
                render.render_videos(
                    self.root, self.root, frames=frames, width=width, height=height
                )
        self.record["t"][5] += 0.001
        np.savez(self.root / "timeline.npz", **self.record)
        with self.assertRaisesRegex(ValueError, "250 Hz"):
            render.render_videos(self.root, self.root, frames=3, width=64, height=48)

    def test_failed_readback_does_not_publish_partial_clips(self):
        out = self.root / "pending"
        with (
            patch.object(render, "build_model", return_value=self.model),
            patch.object(mj, "Renderer") as renderer,
            patch.object(render, "_readback", side_effect=ValueError("invalid stream")),
            self.assertRaisesRegex(ValueError, "invalid stream"),
        ):
            renderer.return_value.__enter__.return_value.render.side_effect = (
                lambda out: out.fill(42)
            )
            render.render_videos(self.root, out, frames=1, width=64, height=48)
        self.assertEqual(list(out.iterdir()), [])
