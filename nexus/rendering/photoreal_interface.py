"""Photorealistic post-processing consumes recordings independently of simulation."""

from abc import ABC, abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from nexus.core.contracts import EpisodeBundle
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
