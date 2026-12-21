"""Adapt a real robot log and synchronized video to the verified v3 writer."""

from abc import ABC, abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from nexus.core.contracts import EpisodeBundle
from nexus.data import ExtensionRegistry


@dataclass(frozen=True)
class IngestRequest:
    source: Path
    robot: str
    instruction: str
    fps: int = 50


@dataclass(frozen=True)
class IngestResult:
    """Frames need time, state and action. External logs can omit the scene XML."""

    episode: EpisodeBundle
    videos: Mapping[str, Path]


class TrajectoryIngester(ABC):
    @abstractmethod
    def ingest(self, request: IngestRequest) -> IngestResult:
        """Normalize time and units, align camera clips and supply independent acceptance."""

    def export(self, request: IngestRequest, output: Path) -> Path:
        from nexus.data.lerobot_exporter import export_episode

        result = self.ingest(request)
        rendered = {key: {"rgb": path} for key, path in result.videos.items()}
        return export_episode(result.episode, rendered, output)


_providers = ExtensionRegistry(TrajectoryIngester)
register_ingester = _providers.register
get_ingester = _providers.get
