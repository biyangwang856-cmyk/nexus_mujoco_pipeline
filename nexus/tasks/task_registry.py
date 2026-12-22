"""Load tasks from the selected library or from a standalone YAML file."""
from pathlib import Path

from nexus import ROOT
from nexus.core.contracts import TaskSpec, parse_spec, read_spec
from nexus.core.errors import RegistryError


class TaskRegistry:
    def __init__(self, root: Path = ROOT / "library/tasks"):
        self.root = Path(root)
        self.discover()

    def discover(self) -> list[TaskSpec]:
        tasks = {}
        for path in sorted(self.root.glob("*/task.yaml")):
            task = self.load(path)
            if task.id in tasks:
                raise RegistryError(f"Duplicate task ID: {task.id}")
            tasks[task.id] = task
        self._tasks = tasks
        return self.list()

    @staticmethod
    def load(path: Path) -> TaskSpec:
        return parse_spec(TaskSpec, read_spec(path))

    def list(self) -> list[TaskSpec]:
        return list(self._tasks.values())

    def get(self, task_id: str) -> TaskSpec:
        if task_id not in self._tasks:
            raise RegistryError(f"Unknown task: {task_id}. See nexus task list.")
        return self._tasks[task_id]

    def resolve(self, reference: str) -> TaskSpec:
        path = Path(reference)
        return self.load(path) if path.is_file() else self.get(reference)
