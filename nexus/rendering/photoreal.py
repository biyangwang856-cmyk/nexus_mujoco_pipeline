"""Photorealistic post-processing consumes recordings independently of simulation."""

from abc import ABC, abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass
from numbers import Real
from pathlib import Path

import numpy as np

from nexus.core.contracts import EpisodeBundle
from nexus.core.errors import ValidationError
from nexus.data import ExtensionRegistry


@dataclass(frozen=True)
class PhotorealRequest:
    """Each camera supplies synchronized rgb, depth and segmentation file paths."""

    episode: EpisodeBundle
    rendered: Mapping[str, Mapping[str, Path]]
    output: Path
    prompt: str = ""
    seed: int = 0


class PhotorealRenderer(ABC):
    @abstractmethod
    def render(self, request: PhotorealRequest) -> Mapping[str, Path]:
        """Return one RGB video per camera, preserving frame order, count and fps."""


_providers = ExtensionRegistry(PhotorealRenderer)
register_renderer = _providers.register
get_renderer = _providers.get


def _counts(mask: np.ndarray) -> dict[int, int]:
    labels, counts = np.unique(mask, return_counts=True)
    return dict(zip(labels.tolist(), counts.tolist(), strict=True))


def check_segmentation_consistency(before: np.ndarray, after: np.ndarray, *,
                                   min_iou: float = 0.85, ignore_ids: tuple[int, ...] = ()) -> dict:
    """Compare label volumes across all frames. With no labels to check, IoU is 1."""
    if before.shape != after.shape:
        raise ValidationError(f"Segmentation shape mismatch: {before.shape} vs {after.shape}")
    if not isinstance(min_iou, Real) or not 0 <= min_iou <= 1:
        raise ValidationError("min_iou must be between 0 and 1")

    # Count each volume once instead of scanning the entire video for each ID.
    left, right = _counts(before), _counts(after)
    matches = _counts(before[before == after])
    per_label = {}
    for label in sorted((left.keys() | right.keys()).difference(ignore_ids)):
        intersection = matches.get(label, 0)
        union = left.get(label, 0) + right.get(label, 0) - intersection
        per_label[label] = intersection / union
    minimum = min(per_label.values(), default=1.0)
    mean = sum(per_label.values()) / len(per_label) if per_label else 1.0
    return {"passed": bool(minimum >= min_iou), "min_iou": minimum, "mean_iou": mean,
            "threshold": min_iou, "per_label": per_label}
