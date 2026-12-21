"""Object-centric trajectory augmentation providers."""

from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from nexus.core.contracts import EpisodeBundle
from nexus.data import ExtensionRegistry


@dataclass(frozen=True)
class ObjectPose:
    """Target pose in world coordinates, in meters and a scalar-first quaternion."""

    position: tuple[float, float, float]
    quaternion_wxyz: tuple[float, float, float, float] = (1, 0, 0, 0)


@dataclass(frozen=True)
class AugmentRequest:
    episode: EpisodeBundle
    object_poses: Mapping[str, ObjectPose]
    seed: int = 0
    samples: int = 1


class TrajectoryAugmenter(ABC):
    @abstractmethod
    def augment(self, request: AugmentRequest) -> Sequence[EpisodeBundle]:
        """Retarget object-relative segments and independently check each new episode."""

    def diversity(self, episodes: Sequence[EpisodeBundle]) -> Mapping[str, float]:
        """Optionally report provider-specific diversity metrics for the generated batch."""
        return {}


_providers = ExtensionRegistry(TrajectoryAugmenter)
register_augmenter = _providers.register
get_augmenter = _providers.get
