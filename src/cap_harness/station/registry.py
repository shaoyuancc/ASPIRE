"""Typed discovery of the tasks that a station server offers.

The station runs in a process of its own, a simulation or the real hardware, and
answers on a socket. Its tasks, their words and their lengths are therefore read
from the server and never listed here.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

IMAGES_PER_SECOND = 25.0
"""How often a run asks for new images and adds one to its videos."""


class StationRegistryError(ValueError):
    """Raised when a station task reference is invalid or no server can be reached."""


@dataclass(frozen=True, slots=True)
class StationTaskMetadata:
    """One task as its server describes it."""

    task_name: str
    language: str
    seconds: float
    control_dt: float
    counts: bool = False
    goal_success: float = 1.0
    """The share of the task's parts that must succeed for an episode to pass."""
    goal_throughput: float = 0.0
    task_id: int = 0
    family: str = "station"

    @property
    def horizon(self) -> int:
        """Episode length the task states, in control ticks."""
        return round(self.seconds / self.control_dt)

    @property
    def image_stride(self) -> int:
        """Control ticks from one image to the next."""
        return max(1, round(1.0 / (IMAGES_PER_SECOND * self.control_dt)))

    @property
    def suite_name(self) -> str:
        return self.task_name

    @property
    def task_ref(self) -> str:
        return f"{self.task_name}:{self.task_id}"

    def to_manifest_record(self) -> dict[str, Any]:
        return {
            "counts": self.counts,
            "family": self.family,
            "goal": {"success": self.goal_success, "throughput": self.goal_throughput},
            "horizon": self.horizon,
            "language": self.language,
            "seconds": self.seconds,
            "suite_name": self.suite_name,
            "task_id": self.task_id,
            "task_name": self.task_name,
            "task_ref": self.task_ref,
        }


def connect() -> Any:
    """The client of the station server named by ``STATION_SOCKET``."""
    try:
        # The client belongs to the station and is on PYTHONPATH there, so it is
        # imported only when this benchmark is chosen.
        from station_link import Station
    except ImportError as exc:
        raise StationRegistryError(
            "the station benchmark needs the station's client: put the folder of "
            "station_link.py on PYTHONPATH and set STATION_SOCKET"
        ) from exc
    return Station()


class StationTaskRegistry:
    """Resolve only the tasks that the connected server offers."""

    def __init__(self, station: Any | None = None) -> None:
        self.station = connect() if station is None else station
        self._tasks = {
            str(task["name"]): StationTaskMetadata(
                task_name=str(task["name"]),
                language=str(task["words"]),
                seconds=float(task["seconds"]),
                control_dt=float(task["control_dt"]),
                counts=bool(task.get("counts")),
                **{f"goal_{key}": float(value) for key, value in task.get("goal", {}).items()},
            )
            for task in self.station.tasks()
        }

    @property
    def available_tasks(self) -> tuple[str, ...]:
        return tuple(self._tasks)

    def enumerate_tasks(self) -> tuple[StationTaskMetadata, ...]:
        return tuple(self._tasks.values())

    def resolve(
        self,
        task_ref: str | tuple[str, int] | StationTaskMetadata,
        task_id: int | None = None,
    ) -> StationTaskMetadata:
        if isinstance(task_ref, StationTaskMetadata):
            return task_ref
        if isinstance(task_ref, tuple):
            if len(task_ref) != 2:
                raise StationRegistryError("task tuple must contain (task_name, task_id)")
            task_name, tuple_id = task_ref
            if task_id is not None and task_id != tuple_id:
                raise StationRegistryError("conflicting station task ids")
            task_id = int(tuple_id)
        else:
            task_name = task_ref
            if ":" in task_name:
                task_name, encoded_id = task_name.rsplit(":", 1)
                if task_id is not None and task_id != int(encoded_id):
                    raise StationRegistryError("conflicting station task ids")
                task_id = int(encoded_id)
        if task_id not in {None, 0}:
            raise StationRegistryError("each station task has task_id 0")
        try:
            return self._tasks[str(task_name)]
        except KeyError as exc:
            raise StationRegistryError(
                f"unknown station task {task_name!r}; available: {', '.join(self.available_tasks)}"
            ) from exc


__all__ = [
    "IMAGES_PER_SECOND",
    "StationRegistryError",
    "StationTaskMetadata",
    "StationTaskRegistry",
    "connect",
]
