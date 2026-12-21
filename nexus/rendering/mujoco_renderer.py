"""Replay recorded poses on a separate MuJoCo model with frame-aligned cameras."""

import json
import os
from pathlib import Path

import av
import mujoco
import numpy as np

from nexus.core.contracts import EpisodeBundle, check_id


class _RayCamera:
    """Headless perspective renderer using MuJoCo surface hits and material colors."""

    def __init__(self, model, camera, width, height):
        self.model = model
        self.camera = camera
        self.shape = (height, width)
        if model.cam_projection[camera] != mujoco.mjtProjection.mjPROJ_PERSPECTIVE:
            raise ValueError("The CPU renderer requires perspective cameras")
        # Rays have camera-space z = -1, so the hit parameter is axial depth in meters.
        scale = 2 * np.tan(np.deg2rad(model.cam_fovy[camera]) / 2) / height
        x, y = np.meshgrid(np.arange(width) + .5 - width / 2, height / 2 - .5 - np.arange(height))
        self.rays = np.column_stack((x.ravel() * scale, y.ravel() * scale, -np.ones(x.size)))
        self.colors = model.geom_rgba[:, :3].copy()
        use_material = (model.geom_matid >= 0) & np.all(model.geom_rgba[:, :3] == .5, axis=1)
        self.colors[use_material] = model.mat_rgba[model.geom_matid[use_material], :3]
        self.far = model.stat.extent * model.vis.map.zfar

    def render(self, data):
        n = len(self.rays)
        rays = self.rays @ data.cam_xmat[self.camera].reshape(3, 3).T
        ids = np.empty(n, dtype=np.int32)
        depth = np.empty(n)
        normals = np.zeros((n, 3))
        mujoco.mj_multiRay(self.model, data, data.cam_xpos[self.camera], rays.ravel(), None,
                           True, -1, ids, depth, normals.ravel(), n, self.far)
        background = (ids < 0) | (depth > self.far)
        ids[background] = -1
        depth[background] = self.far
        # One diffuse light and an ambient term keep the fingers visible from the wrist.
        light = .45 + .55 * np.clip(normals @ np.array([.3, -.4, .866]), 0, 1)
        rgb = np.full((n, 3), [31, 39, 50], dtype=np.uint8)
        visible = ~background
        rgb[visible] = self.colors[ids[visible]] * (255 * light[visible, None])
        return rgb.reshape(*self.shape, 3), depth.reshape(self.shape), ids.reshape(self.shape)


def _gl_frame(renderer, data, camera):
    renderer.update_scene(data, camera=camera)
    rgb = renderer.render()
    renderer.enable_depth_rendering()
    depth = renderer.render()
    renderer.enable_segmentation_rendering()
    segments = renderer.render()
    renderer.disable_segmentation_rendering()
    geom_ids = np.where(segments[..., 1] == mujoco.mjtObj.mjOBJ_GEOM, segments[..., 0], -1)
    return rgb, depth, geom_ids


def _open_renderer(model, width, height):
    if os.getenv("MUJOCO_GL", "").lower() in {"disable", "disabled", "off", "false", "0"}:
        return None
    model.vis.global_.offwidth = width
    model.vis.global_.offheight = height
    try:
        return mujoco.Renderer(model, height=height, width=width)
    except (RuntimeError, ImportError, mujoco.FatalError):
        # No window server / GPU context. mj_multiRay needs neither.
        return None


def render_episode(bundle: EpisodeBundle, output: Path, width: int = 160,
                   height: int = 120) -> dict[str, dict[str, Path]]:
    """Write H.264, metric depth and int32 geom IDs (-1 background) per camera."""
    if not bundle.scene_xml or not bundle.frames or not bundle.cameras or bundle.fps <= 0:
        raise ValueError("Rendering requires a scene, frames, cameras and a positive fps")
    if width <= 0 or height <= 0 or width % 2 or height % 2:
        raise ValueError("H.264 YUV420 dimensions must be positive and even")
    model = mujoco.MjModel.from_xml_path(str(bundle.scene_xml))
    data = mujoco.MjData(model)
    cameras = {name: model.camera(check_id(name)).id for name in bundle.cameras}
    for i, frame in enumerate(bundle.frames):
        for key, size in (("qpos", model.nq), ("ctrl", model.nu)):
            vector = np.asarray(frame[key], dtype=np.float64)
            if vector.shape != (size,) or not np.isfinite(vector).all():
                raise ValueError(f"Frame {i} requires {size} finite {key} values")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    renderer = _open_renderer(model, width, height)
    result = {}
    shape = (len(bundle.frames), height, width)
    try:
        for name, camera in cameras.items():
            paths = {"rgb": output / f"{name}.mp4", "depth": output / f"{name}.depth.npy",
                     "segmentation": output / f"{name}.segmentation.npy"}
            cpu = _RayCamera(model, camera, width, height) if renderer is None else None
            depth = np.lib.format.open_memmap(paths["depth"], "w+", np.float32, shape)
            mask = np.lib.format.open_memmap(paths["segmentation"], "w+", np.int32, shape)
            with av.open(str(paths["rgb"]), "w") as video:
                stream = video.add_stream("libx264", rate=bundle.fps)
                codec = stream.codec_context
                codec.width, codec.height, codec.pix_fmt = width, height, "yuv420p"
                codec.options = {"preset": "veryfast", "crf": "16"}
                for i, frame in enumerate(bundle.frames):
                    # Only this replay MjData is written. No simulation steps or interpolation.
                    data.time = frame["time"]
                    data.qpos[:] = frame["qpos"]
                    data.ctrl[:] = frame["ctrl"]
                    mujoco.mj_forward(model, data)
                    rgb, depth[i], mask[i] = (cpu.render(data) if cpu else
                                               _gl_frame(renderer, data, camera))
                    image = av.VideoFrame.from_ndarray(rgb, format="rgb24")
                    image.pts = i
                    video.mux(stream.encode(image))
                video.mux(stream.encode())
            depth.flush()
            mask.flush()
            result[name] = paths
    finally:
        if renderer is not None:
            renderer.close()
    metadata = {"backend": "mujoco.opengl" if renderer else "mujoco.mj_multiRay",
                "width": width, "height": height, "fps": bundle.fps, "frames": shape[0],
                "cameras": list(cameras), "depth_unit": "m", "segmentation": "geom_id",
                "background_id": -1}
    (output / "render.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return result
