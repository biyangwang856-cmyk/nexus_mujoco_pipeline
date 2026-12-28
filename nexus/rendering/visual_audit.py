"""Offline optical, temporal, visibility, and pluggable VLM visual audit checks."""
import base64
from dataclasses import dataclass, field
from io import BytesIO
import json
import os
from typing import Any, Protocol
import urllib.request

import numpy as np

from nexus.core.errors import PlanningError, ValidationError


@dataclass(frozen=True)
class VisualAuditReport:
    passed: bool
    checks: dict[str, bool]
    metrics: dict[str, Any] = field(default_factory=dict)
    vlm_verdict: dict[str, Any] | None = None


class VLMJudge(Protocol):
    def judge_keyframes(self, images_rgb: list[np.ndarray], instruction: str,
                        criteria: tuple[str, ...]) -> dict[str, Any]: ...


class FakeVLMJudge:
    """Deterministic offline judge for unit tests and CI without network access."""

    def __init__(self, responses: list[dict[str, Any]]):
        self._iter = iter(responses)
        self.calls: list[dict[str, Any]] = []

    def judge_keyframes(self, images_rgb: list[np.ndarray], instruction: str,
                        criteria: tuple[str, ...]) -> dict[str, Any]:
        self.calls.append({
            "frame_count": len(images_rgb),
            "shapes": [tuple(img.shape) for img in images_rgb],
            "instruction": instruction,
            "criteria": criteria,
        })
        return next(self._iter)


class QwenVLMJudge:
    """OpenAI-compatible multimodal JSON judge (requires DASHSCOPE_API_KEY)."""

    def __init__(self, model: str | None = None, base_url: str | None = None):
        self.api_key = os.environ.get("DASHSCOPE_API_KEY", "").strip()
        if not self.api_key:
            raise PlanningError("Set DASHSCOPE_API_KEY to use QwenVLMJudge.")
        self.model = model or os.environ.get("NEXUS_VLM_MODEL", "qwen-vl-plus")
        self.base_url = base_url or os.environ.get(
            "NEXUS_LLM_BASE_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1")

    def judge_keyframes(self, images_rgb: list[np.ndarray], instruction: str,
                        criteria: tuple[str, ...]) -> dict[str, Any]:
        from PIL import Image

        content: list[dict[str, Any]] = [{
            "type": "text",
            "text": (
                f"Task instruction: {instruction}\n"
                f"Evaluate the sequential robot keyframes on these boolean criteria: {list(criteria)}.\n"
                'Return strictly a JSON object: {"passed": bool, "criteria": {<name>: bool}, "notes": str}.'
            ),
        }]
        for arr in images_rgb:
            buf = BytesIO()
            Image.fromarray(np.asarray(arr, dtype=np.uint8)).save(buf, format="PNG")
            b64 = base64.b64encode(buf.getvalue()).decode("ascii")
            content.append({"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}})
        payload = {
            "model": self.model,
            "messages": [{"role": "user", "content": content}],
            "temperature": 0,
            "enable_thinking": False,
            "response_format": {"type": "json_object"},
        }
        request = urllib.request.Request(
            self.base_url.rstrip("/") + "/chat/completions",
            data=json.dumps(payload, ensure_ascii=False).encode(),
            headers={"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(request, timeout=90) as response:
                raw = json.loads(response.read())
            return json.loads(raw["choices"][0]["message"]["content"])
        except Exception as exc:
            return {"passed": False, "criteria": {}, "notes": f"judge request/parse error: {type(exc).__name__}: {exc}"}


def _parse_bool(value: Any) -> bool:
    """Strictly parse boolean verdicts; fail closed on string 'false', partial floats, or unknown text."""
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, float, np.integer, np.floating)):
        if not np.isfinite(value):
            return False
        if value == 1:
            return True
        if value == 0:
            return False
        return False
    if isinstance(value, str):
        token = value.strip().lower()
        if token in {"true", "1", "yes", "pass", "passed"}:
            return True
        if token in {"false", "0", "no", "fail", "failed", ""}:
            return False
        return False
    return False


def _laplacian_variance(gray: np.ndarray) -> float:
    if gray.shape[0] < 3 or gray.shape[1] < 3:
        return 0.0
    lap = (
        -4.0 * gray[1:-1, 1:-1]
        + gray[:-2, 1:-1] + gray[2:, 1:-1]
        + gray[1:-1, :-2] + gray[1:-1, 2:]
    )
    return float(np.var(lap))


def select_keyframes(frames_rgb: np.ndarray, count: int = 4) -> list[np.ndarray]:
    if frames_rgb.ndim != 4 or frames_rgb.shape[0] == 0:
        raise ValidationError("Expected a nonempty (T, H, W, 3) RGB array")
    n = frames_rgb.shape[0]
    indices = np.linspace(0, n - 1, min(count, n), dtype=int)
    return [frames_rgb[int(i)] for i in indices]


def audit_rendered_frames(
    frames_rgb: np.ndarray,
    *,
    segmentation: np.ndarray | None = None,
    semantics: dict[str, dict] | None = None,
    required_objects: tuple[str, ...] = (),
    instruction: str = "",
    vlm_judge: VLMJudge | None = None,
    vlm_criteria: tuple[str, ...] = ("no_visual_penetration", "no_floating", "natural_posture", "task_complete"),
    min_brightness: float = 15.0,
    max_brightness: float = 240.0,
    max_crushed_black_frac: float = 0.75,
    max_clipped_white_frac: float = 0.60,
    min_sharpness: float = 2.0,
    min_object_pixel_frac: float = 0.0005,
    require_motion: bool = True,
) -> VisualAuditReport:
    """Audit rendered RGB (+ optional segmentation/semantics + optional VLM judge) quality."""
    rgb = np.asarray(frames_rgb, dtype=np.float32)
    if rgb.ndim != 4 or rgb.shape[-1] != 3 or rgb.shape[0] == 0:
        raise ValidationError("frames_rgb must have shape (T, H, W, 3) with T >= 1")

    gray = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
    mean_luma = float(np.mean(gray))
    crushed_black = float(np.mean(gray < 5.0))
    clipped_white = float(np.mean(gray > 250.0))
    sample_idx = np.linspace(0, len(gray) - 1, min(8, len(gray)), dtype=int)
    sharpness = float(np.mean([_laplacian_variance(gray[int(i)]) for i in sample_idx]))

    exposure_ok = (
        min_brightness <= mean_luma <= max_brightness
        and crushed_black <= max_crushed_black_frac
        and clipped_white <= max_clipped_white_frac
    )
    sharpness_ok = sharpness >= min_sharpness

    checks: dict[str, bool] = {
        "exposure_and_tone": exposure_ok,
        "non_degenerate_sharpness": sharpness_ok,
    }
    metrics: dict[str, Any] = {
        "frames": int(rgb.shape[0]),
        "mean_brightness": round(mean_luma, 3),
        "crushed_black_frac": round(crushed_black, 4),
        "clipped_white_frac": round(clipped_white, 4),
        "sharpness_lap_var": round(sharpness, 3),
    }

    if require_motion and rgb.shape[0] >= 2:
        frame_diff = float(np.mean(np.abs(np.diff(gray, axis=0))))
        max_frame_diff = float(np.max(np.mean(np.abs(np.diff(gray, axis=0)), axis=(1, 2))))
        checks["temporal_non_frozen"] = max_frame_diff > 0.05
        metrics["mean_frame_diff"] = round(frame_diff, 4)
        metrics["max_frame_diff"] = round(max_frame_diff, 4)

    if segmentation is not None and semantics is not None and required_objects:
        mask = np.asarray(segmentation)
        if mask.shape[:3] != rgb.shape[:3]:
            raise ValidationError(f"Segmentation shape {mask.shape} does not match RGB {rgb.shape[:3]}")
        body_to_geoms: dict[str, set[int]] = {}
        for gid_str, info in semantics.items():
            gid = int(gid_str)
            body_to_geoms.setdefault(info["body_name"], set()).add(gid)
            if info.get("asset"):
                body_to_geoms.setdefault(info["asset"], set()).add(gid)
        total_pixels = float(mask.shape[1] * mask.shape[2])
        visibility: dict[str, float] = {}
        missing_objs = []
        for obj in required_objects:
            gids = list(body_to_geoms.get(obj, ()))
            if not gids:
                visibility[obj] = 0.0
                missing_objs.append(obj)
                continue
            per_frame = np.isin(mask, gids).sum(axis=(1, 2)) / total_pixels
            mean_frac = float(np.mean(per_frame))
            visibility[obj] = round(mean_frac, 6)
            if mean_frac < min_object_pixel_frac:
                missing_objs.append(obj)
        checks["object_visibility"] = not missing_objs
        metrics["object_pixel_frac"] = visibility
        metrics["low_visibility_objects"] = missing_objs

    vlm_verdict = None
    if vlm_judge is not None:
        keyframes = select_keyframes(np.asarray(frames_rgb, dtype=np.uint8), count=4)
        vlm_verdict = vlm_judge.judge_keyframes(keyframes, instruction, vlm_criteria)
        passed_flag = _parse_bool(vlm_verdict.get("passed", False)) if isinstance(vlm_verdict, dict) else False
        crit_map = vlm_verdict.get("criteria") if isinstance(vlm_verdict, dict) else None
        if vlm_criteria:
            crit_ok = (
                isinstance(crit_map, dict)
                and all((c in crit_map) and _parse_bool(crit_map[c]) for c in vlm_criteria)
            )
        else:
            crit_ok = isinstance(crit_map, dict) and all(_parse_bool(v) for v in crit_map.values()) if crit_map else True
        checks["vlm_judge"] = bool(passed_flag and crit_ok)

    return VisualAuditReport(passed=all(checks.values()), checks=checks, metrics=metrics, vlm_verdict=vlm_verdict)
