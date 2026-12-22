"""Replay recorded poses on a separate MuJoCo model with frame-aligned cameras."""

import json
import os
from pathlib import Path

import av
import mujoco
import numpy as np

from nexus.assets.asset_registry import AssetRegistry
from nexus.core.contracts import EpisodeBundle, check_id
from nexus.rendering.semantics import build_semantics


def _panel_textures(model):
    """Recover planar UVs from a broad triangle on each thin instrument panel."""
    for g, mat in enumerate(model.geom_matid):
        if mat < 0 or model.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH:
            continue
        tex = model.mat_texid[mat, mujoco.mjtTextureRole.mjTEXROLE_RGB]
        mesh = model.geom_dataid[g]
        if tex < 0 or model.mesh_texcoordadr[mesh] < 0 or model.tex_nchannel[tex] < 3:
            continue
        half = model.geom_aabb[g, 3:]
        if min(half) > .04 * max(half):
            continue
        first = model.mesh_faceadr[mesh]
        faces = slice(first, first + model.mesh_facenum[mesh])
        triangles = model.mesh_vert[model.mesh_vertadr[mesh] + model.mesh_face[faces]]
        edges = triangles[:, 1:] - triangles[:, :1]
        face = np.argmax(np.linalg.norm(np.cross(edges[:, 0], edges[:, 1]), axis=1))
        uv = model.mesh_texcoord[model.mesh_texcoordadr[mesh] + model.mesh_facetexcoord[first + face]]
        transform = np.linalg.pinv(edges[face]) @ (uv[1:] - uv[0])
        shape = (model.tex_height[tex], model.tex_width[tex], model.tex_nchannel[tex])
        start = model.tex_adr[tex]
        pixels = model.tex_data[start:start + np.prod(shape)].reshape(shape)
        yield g, transform, uv[0] - triangles[face, 0] @ transform, pixels[:, :, :3]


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
        self.groups = mujoco.MjvOption().geomgroup.copy()
        self.panels = list(_panel_textures(model))

    def render(self, data):
        n = len(self.rays)
        rays = self.rays @ data.cam_xmat[self.camera].reshape(3, 3).T
        ids = np.empty(n, dtype=np.int32)
        depth = np.empty(n)
        normals = np.zeros((n, 3))
        mujoco.mj_multiRay(self.model, data, data.cam_xpos[self.camera], rays.ravel(), self.groups,
                           True, -1, ids, depth, normals.ravel(), n, self.far)
        background = (ids < 0) | (depth > self.far)
        ids[background] = -1
        depth[background] = self.far
        # Approximate each light by its forward direction in world coordinates.
        active = self.model.light_active
        if active.any():
            cosine = np.clip(normals @ -data.light_xdir[active].T, 0, 1)
            diffuse = cosine @ self.model.light_diffuse[active]
            ambient = self.model.light_ambient[active].sum(axis=0)
            light = np.clip(.3 + ambient + diffuse, 0, 1)
        else:
            light = .45 + .55 * np.clip(normals @ np.array([.3, -.4, .866]), 0, 1)[:, None]
        rgb = np.full((n, 3), [31, 39, 50], dtype=np.uint8)
        visible = ~background
        rgb[visible] = self.colors[ids[visible]] * (255 * light[visible])
        for geom, transform, bias, pixels in self.panels:
            hit = np.flatnonzero(ids == geom)
            if not len(hit):
                continue
            points = data.cam_xpos[self.camera] + rays[hit] * depth[hit, None]
            local = (points - data.geom_xpos[geom]) @ data.geom_xmat[geom].reshape(3, 3)
            uv = np.clip(local @ transform + bias, 0, 1)
            u, v = np.rint(uv * (np.array(pixels.shape[1::-1]) - 1)).astype(int).T
            rgb[hit] = pixels[v, u] * (.3 + .7 * light[hit])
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
                   height: int = 120, *, rgb_only: bool = False,
                   assets: AssetRegistry | None = None) -> dict[str, dict[str, Path]]:
    """Write camera videos and, for full renders, depth, geom IDs and scene semantics."""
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
            paths = {"rgb": output / f"{name}.mp4"}
            cpu = _RayCamera(model, camera, width, height) if renderer is None else None
            if not rgb_only:
                paths.update(depth=output / f"{name}.depth.npy", segmentation=output / f"{name}.segmentation.npy")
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
                    if rgb_only:
                        if cpu:
                            rgb = cpu.render(data)[0]
                        else:
                            renderer.update_scene(data, camera=camera)
                            rgb = renderer.render()
                    else:
                        rgb, depth[i], mask[i] = (cpu.render(data) if cpu else
                                                   _gl_frame(renderer, data, camera))
                    image = av.VideoFrame.from_ndarray(rgb, format="rgb24")
                    image.pts = i
                    video.mux(stream.encode(image))
                video.mux(stream.encode())
            if not rgb_only:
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
    if not rgb_only:
        # Standalone MJCF recordings have no registered asset ownership.
        scene_meta = bundle.scene_xml.with_name("scene_meta.json")
        meta = json.loads(scene_meta.read_bytes()) if scene_meta.is_file() else {}
        semantics = build_semantics(model, meta, assets or AssetRegistry())
        metadata["semantics"] = "semantics.json"
        (output / metadata["semantics"]).write_text(json.dumps(semantics, ensure_ascii=False, indent=2),
                                                    encoding="utf-8")
    (output / "render.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return result
