"""Extension registry shared by data and rendering providers."""

from collections.abc import Callable
from inspect import isabstract

from nexus.core.contracts import check_id


class ExtensionRegistry[T]:
    """Register concrete provider classes, leaving construction to the caller."""

    def __init__(self, interface: type[T]):
        self.interface = interface
        self._providers: dict[str, type[T]] = {}

    def register(self, name: str) -> Callable[[type[T]], type[T]]:
        check_id(name)

        def decorate(provider: type[T]) -> type[T]:
            if not issubclass(provider, self.interface) or isabstract(provider):
                raise TypeError(f"Expected a concrete {self.interface.__name__} implementation")
            if name in self._providers:
                raise ValueError(f"Duplicate {self.interface.__name__} provider: {name}")
            self._providers[name] = provider
            return provider

        return decorate

    def get(self, name: str) -> type[T]:
        return self._providers[name]
