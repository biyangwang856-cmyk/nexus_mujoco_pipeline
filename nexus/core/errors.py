"""Errors reported at library, validation, planning and simulation boundaries."""


class NexusError(ValueError):
    """A domain failure with context suitable for the command line."""


class MissingAssetError(NexusError):
    def __init__(self, missing: list[str]):
        self.missing = missing
        super().__init__(f"Missing assets: {', '.join(missing)}. Register them with nexus asset register.")


class RegistryError(NexusError):
    """A provider or library entry is missing or duplicated."""


class ValidationError(NexusError):
    """A specification or plan violates its declared contract."""


class SceneGateError(NexusError):
    """A compiled scene failed physical admission."""


class PhysicalFailure(NexusError):
    """Motion or measured physical evidence failed for a particular scene seed."""


class PlanningError(NexusError):
    """The task cannot be resolved to an executable plan."""
