"""Discover built-in providers and explicitly requested Python extension directories."""
from collections.abc import Callable, Iterator
from importlib import import_module
from importlib.util import module_from_spec, spec_from_file_location
import inspect
from pathlib import Path
import pkgutil
import sys

from .contracts import SkillSpec, check_id
from .errors import RegistryError


class Registry[T]:
    def __init__(self, kind: str):
        self.kind = kind
        self._entries: dict[str, T] = {}

    def register(self, name: str) -> Callable[[T], T]:
        check_id(name)

        def decorator(provider: T) -> T:
            if name in self._entries:
                raise RegistryError(f"Duplicate {self.kind}: {name}")
            self._entries[name] = provider
            return provider

        return decorator

    def get(self, name: str) -> T:
        if name not in self._entries:
            raise RegistryError(f"Unknown {self.kind}: {name}")
        return self._entries[name]

    def __iter__(self) -> Iterator[str]:
        return iter(sorted(self._entries))

    def list(self) -> list[str]:
        return list(self)


ROBOTS = Registry[type]("robot")
SKILLS = Registry[type]("skill")
CHECKS = Registry[Callable]("check")
DEVICES = Registry[type]("device")

register_robot = ROBOTS.register
register_device = DEVICES.register


def register_check(name: str, *, required_params: tuple[str, ...] = ()):
    def decorator(check):
        check.required_params = required_params
        return CHECKS.register(name)(check)

    return decorator


def register_skill(cls):
    from .skill_registry import BaseSkill

    if not inspect.isclass(cls) or not issubclass(cls, BaseSkill) or inspect.isabstract(cls):
        raise TypeError("Register a concrete BaseSkill")
    if not isinstance(cls.spec, SkillSpec):
        raise RegistryError(f"{cls.__name__} must declare a SkillSpec")
    return SKILLS.register(cls.spec.name)(cls)


def discover() -> None:
    for package in ("robots", "skills", "checks", "devices"):
        root = import_module(f"nexus.{package}")
        for module in pkgutil.walk_packages(root.__path__, root.__name__ + "."):
            import_module(module.name)


def load_extensions(paths) -> None:
    """Execute trusted provider modules under distinct names, once per directory."""
    for path in paths:
        directory = Path(path).resolve()
        if not directory.is_dir():
            raise RegistryError(f"Expected an extension directory: {directory}")
        for module in pkgutil.iter_modules([str(directory)]):
            key = f"_nexus_{abs(hash(directory)):x}_{module.name}"
            if key in sys.modules:
                continue
            file = directory / (module.name + "/__init__.py" if module.ispkg else module.name + ".py")
            spec = spec_from_file_location(key, file)
            provider = module_from_spec(spec)
            sys.modules[key] = provider
            spec.loader.exec_module(provider)
