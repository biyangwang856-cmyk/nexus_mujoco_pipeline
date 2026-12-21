"""Render synchronized G2/O6 observations from the original 250 Hz station record."""

from contextlib import ExitStack
from fractions import Fraction
from pathlib import Path
from tempfile import TemporaryDirectory
import xml.etree.ElementTree as ET

import av
import mujoco as mj
import numpy as np

from . import lab_finish
from .loadcell_slot import channel
from .pickup_model import load_assets
from . import lab_views
from .trajectory import FPS, STRIDE

CAMERAS = ("workcell", "left_wrist", "right_wrist")


def _mount(spec):
    """G2/O6 mounts recalibrated for the close bench and transverse tool grasps."""
    pitch = np.deg2rad(66.0)
    spec.body("head_link3").add_camera(
        name="workcell",
        pos=(0.143, 0, 0.026),
        fovy=66.0,
        xyaxes=(0, -1, 0, np.sin(pitch), 0, np.cos(pitch)),
    )
    # The two hand bases are rotated 180 degrees relative to one another.
    for side, name, eye, aim in (
        ("l", "left_wrist", (0.078, -0.063, -0.032), (-0.03, -0.105, 0.090)),
        ("r", "right_wrist", (-0.024, -0.055, 0.038), (0.068, -0.035, 0.113)),
    ):
        spec.delete(spec.camera(name))
        back = np.subtract(eye, aim)
        back /= np.linalg.norm(back)
        right = np.cross([0, 1, 0], back)
        right /= np.linalg.norm(right)
        spec.body(f"arm_{side}_end_link").add_camera(
            name=name, pos=eye, fovy=70.0, xyaxes=(*right, *np.cross(back, right))
        )


def build_model(source: Path) -> mj.MjModel:
    """Compile a separate camera model, leaving both input files and simulation intact."""
    source = Path(source).resolve()
    if source.is_dir():
        source = source / "scene.xml"
    root = ET.parse(source).getroot()
    channel(root)
    lab_finish.prepare(root)
    assets = load_assets(root, source.parent)
    assets.update(lab_finish.blade_uv(root, assets))
    includes = {k: assets.pop(k) for k in list(assets) if k.endswith(".xml")}
    spec = mj.MjSpec.from_string(
        ET.tostring(root, encoding="unicode"), include=includes, assets=assets
    )
    lab_views.mount(spec)
    _mount(spec)
    spec.geom("press_unload_face").group = 1
    spec.body("press_unload_insert").add_geom(
        name="unload_stem_visual",
        type=mj.mjtGeom.mjGEOM_CYLINDER,
        pos=[0, 0, 0.0054],
        size=[0.0066, 0.0034, 0],
        material="press_chrome",
        contype=0,
        conaffinity=0,
        group=1,
        mass=0.0,
    )
    # Visual indicators for metered volume, excluded from contact and inertia.
    for body, name, kind in [
        ("pipette_tip", "outflow", mj.mjtGeom.mjGEOM_CAPSULE),
        ("metal_spacer", "wetting", mj.mjtGeom.mjGEOM_CYLINDER),
    ]:
        spec.body(body).add_geom(
            name=name,
            type=kind,
            pos=[0, 0, 0],
            size=[0.0001, 0.0001, 0.0],
            rgba=[0.38, 0.8, 0.98, 0.0],
            contype=0,
            conaffinity=0,
            group=2,
            mass=0.0,
        )
    return lab_finish.finish(spec.compile())


def display(opt):
    opt.geomgroup[3:] = 0
    opt.sitegroup[:] = 0
    opt.flags[mj.mjtVisFlag.mjVIS_CONTACTPOINT] = False
    opt.flags[mj.mjtVisFlag.mjVIS_CONTACTFORCE] = False


class VolumeDisplay:
    """Convert the scalar dose record to a meniscus, short stream and wet spot."""

    def __init__(self, m, path, t, stage):
        self.record = None
        if path.exists() and np.any(stage == 7):
            with np.load(path) as f:
                self.record = np.column_stack([f["aspirated_uL"], f["dispensed_uL"]])
            self.start = t[np.flatnonzero(stage == 7)[0]]
            self.dt = m.opt.timestep
            self.hide = (
                t[np.flatnonzero(stage == 9)[0]] + 5.7 if np.any(stage == 9) else np.inf
            )
            self.tip = m.site("pipette_tip_site").pos.copy()

    def update(self, m, at):
        if self.record is None:
            return
        idx = int(
            np.clip(round((at - self.start) / self.dt) - 1, 0, len(self.record) - 1)
        )
        taken, given = self.record[idx]
        well = m.geom("meniscus")
        delta = 1e-9 * taken / (np.pi * 0.01073**2)
        well.pos[2] = 0.00155 - 0.5 * delta
        well.size[1] = 0.00085 - 0.5 * delta
        jet = m.geom("outflow")
        rate = (given - self.record[max(0, idx - 40), 1]) / 0.01
        jet.rgba[3] = 0.84 if rate > 1e-6 else 0.0
        jet.size[:2] = [np.sqrt(max(0.01, rate) * 1.0e-9 / (np.pi * 0.34)), 0.0029]
        jet.pos[:] = self.tip + [0, 0, -0.0029]
        spot = m.geom("wetting")
        spot.rgba[3] = (
            0.68 * min(1.0, max(0.0, (self.hide - at) / 0.28)) if given > 0.0 else 0.0
        )
        spot.pos[2] = -0.000365
        spot.size[:2] = [
            np.sqrt(max(0.0001, given) * 1.0e-9 / (np.pi * 0.00055)),
            0.000275,
        ]


def _readback(path, frames, width, height):
    """Decode the MP4 and check every observation time against its integer frame index."""
    with av.open(str(path)) as video:
        stream = video.streams.video[0]
        if (
            len(video.streams) != 1
            or stream.average_rate != FPS
            or (stream.width, stream.height) != (width, height)
            or stream.codec_context.name != "h264"
            or stream.pix_fmt != "yuv420p"
        ):
            raise ValueError(f"Invalid camera stream in {path}")
        count = 0
        for frame in video.decode(stream):
            if frame.pts is None or frame.pts * stream.time_base != Fraction(
                count, FPS
            ):
                raise ValueError(f"Invalid timestamp in {path}, frame {count}")
            count += 1
        if count != frames:
            raise ValueError(f"Expected {frames} frames in {path}, decoded {count}")
        return dict(
            file=path.name,
            camera=path.stem,
            decoded_frames=count,
            fps=FPS,
            width=width,
            height=height,
            codec=stream.codec_context.name,
            pix_fmt=stream.pix_fmt,
        )


def _showcase_views(stage, frames):
    # Use full stage lengths even when rendering a short preview.
    boundaries = np.r_[0, np.flatnonzero(np.diff(stage)) + 1, len(stage) - 1]
    views = []
    for start, end in zip(boundaries[:-1], boundaries[1:]):
        lo, hi = (start + STRIDE - 1) // STRIDE, (end + STRIDE - 1) // STRIDE
        for i in range(lo, min(hi, frames)):
            detail = lab_views.detail_camera(
                int(stage[start]), (i - lo) / FPS, (hi - lo) / FPS
            )
            views.append(detail if detail == "rack" else "lab_" + detail)
    return views


def _render(source, output, frames, width, height, *, showcase):
    if min(width, height) < 2 or width % 2 or height % 2:
        raise ValueError("yuv420p requires positive even dimensions")
    source, output = Path(source), Path(output)
    with np.load(source / "timeline.npz", allow_pickle=False) as record:
        t, q, stage = record["t"], record["qpos"], record["stage"]
    # The demonstration can include the final 4 ms fragment. A dataset row
    # must always have STRIDE controls after its observation.
    n = len(t) - 1
    limit = (n + STRIDE - 1 if showcase else n) // STRIDE
    if not 1 <= frames <= limit:
        raise ValueError(f"Expected 1 to {limit} frames")
    if (
        len(q) != len(t)
        or stage.shape != t.shape
        or not np.allclose(t, np.arange(len(t)) / (FPS * STRIDE), rtol=0, atol=1e-10)
    ):
        raise ValueError("Timeline must be on the 250 Hz control grid")
    model = build_model(source)
    if (
        q.shape != (len(t), model.nq)
        or not np.isfinite(q[: frames * STRIDE : STRIDE]).all()
    ):
        raise ValueError("Invalid recorded positions")
    model.vis.global_.offwidth = width
    model.vis.global_.offheight = height
    data = mj.MjData(model)
    volume = VolumeDisplay(model, source / "meter.npz", t, stage)
    opt = mj.MjvOption()
    display(opt)
    names = ("reference", "full", "details") if showcase else CAMERAS
    cuts = _showcase_views(stage, frames) if showcase else None
    output.mkdir(parents=True, exist_ok=True)
    image = np.empty((height, width, 3), np.uint8)
    with TemporaryDirectory(dir=output) as directory:
        files = {name: Path(directory) / f"{name}.mp4" for name in names}
        with ExitStack() as stack:
            renderer = stack.enter_context(
                mj.Renderer(model, height=height, width=width, max_geom=4000)
            )
            streams = []
            for path in files.values():
                video = stack.enter_context(
                    av.open(str(path), "w", options={"movflags": "+faststart"})
                )
                stream = video.add_stream("libx264", rate=FPS)
                stream.width, stream.height, stream.pix_fmt = width, height, "yuv420p"
                stream.options = {
                    "crf": "17",
                    "preset": "veryfast",
                    "threads": "4",
                    "bf": "0",
                    "g": str(2 * FPS),
                }
                streams.append((video, stream))
            for i in range(frames):
                row = i * STRIDE
                data.time = t[row]
                data.qpos[:] = q[row]
                volume.update(model, data.time)
                mj.mj_fwdPosition(model, data)
                views = ("lab_side2", "lab_wide", cuts[i]) if showcase else CAMERAS
                for camera, (video, stream) in zip(views, streams, strict=True):
                    renderer.update_scene(data, camera=camera, scene_option=opt)
                    renderer.scene.flags[mj.mjtRndFlag.mjRND_SHADOW] = True
                    renderer.render(out=image)
                    frame = av.VideoFrame.from_ndarray(image, format="rgb24")
                    frame.pts = i
                    frame.time_base = Fraction(1, FPS)
                    video.mux(stream.encode(frame))
            for video, stream in streams:
                video.mux(stream.encode())
        report = {
            name: _readback(path, frames, width, height) for name, path in files.items()
        }
        if not showcase:
            for name in names:
                camera = model.camera(name)
                report[name].update(
                    body=model.body(int(camera.bodyid[0])).name,
                    local_pos_m=camera.pos.tolist(),
                    local_quat_wxyz=camera.quat.tolist(),
                    fovy_deg=float(camera.fovy[0]),
                )
        for path in files.values():
            path.replace(output / path.name)
    return report


def render_videos(
    source: Path, output: Path, *, frames: int, width: int, height: int
) -> dict:
    """Encode the synchronized workcell (head), left wrist and right wrist observations."""
    return _render(source, output, frames, width, height, showcase=False)


def render_showcase(
    source: Path, output: Path, *, frames: int, width: int, height: int
) -> dict:
    """Encode the external reference, wide and stage-specific detail tracks."""
    return _render(source, output, frames, width, height, showcase=True)
