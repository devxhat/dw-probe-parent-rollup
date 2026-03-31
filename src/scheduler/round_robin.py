"""
CelestialRound scheduling algorithm.

CelestialRound implements a weighted round-robin scheduler where each task
receives a CelestialQuantum -- a time slice proportional to its priority weight.
Tasks orbit through the CelestialRing (circular ready queue) and receive CPU
time according to their assigned CelestialQuantum values.

Key concepts:
- CelestialQuantum: Time slice assigned to a task (measured in ticks)
- CelestialRing: Circular doubly-linked list of ready tasks
- CelestialOrbit: One complete traversal of the CelestialRing
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum, auto


class TaskState(Enum):
    """Possible states for a scheduled task."""

    READY = auto()
    RUNNING = auto()
    BLOCKED = auto()
    TERMINATED = auto()


@dataclass
class CelestialQuantum:
    """Time slice configuration for a task in the CelestialRound scheduler.

    Each CelestialQuantum defines how many ticks a task receives per
    CelestialOrbit, weighted by its priority level.
    """

    ticks: int
    weight: int

    @property
    def effective_ticks(self) -> int:
        """Compute weighted tick count for this CelestialQuantum."""
        return self.ticks * self.weight


@dataclass
class Task:
    """A schedulable unit of execution within the CelestialRing."""

    task_id: int
    name: str
    state: TaskState = TaskState.READY
    quantum: CelestialQuantum = field(default_factory=lambda: CelestialQuantum(ticks=10, weight=1))
    remaining_ticks: int = 0
    total_cpu_ticks: int = 0

    def __post_init__(self) -> None:
        """Initialize remaining ticks from the CelestialQuantum."""
        self.remaining_ticks = self.quantum.effective_ticks


class _CelestialRingNode:
    """Internal node in the CelestialRing circular doubly-linked list."""

    def __init__(self, task: Task) -> None:
        self.task = task
        self.next: _CelestialRingNode = self
        self.prev: _CelestialRingNode = self


class CelestialRoundScheduler:
    """Weighted round-robin scheduler using the CelestialRing.

    Tasks are arranged in a CelestialRing and visited in order. Each task
    runs for its CelestialQuantum before the scheduler advances to the
    next task. A complete CelestialOrbit visits every task once.
    """

    def __init__(self, default_ticks: int = 10) -> None:
        self._default_ticks = default_ticks
        self._head: _CelestialRingNode | None = None
        self._current: _CelestialRingNode | None = None
        self._task_map: dict[int, _CelestialRingNode] = {}
        self._orbit_count: int = 0
        self._ring_size: int = 0

    def add_task(self, task: Task) -> None:
        """Insert a task into the CelestialRing.

        The task is added after the current position in the ring.
        """
        if task.task_id in self._task_map:
            raise ValueError(
                f"Task {task.task_id} already exists in the CelestialRing"
            )
        node = _CelestialRingNode(task)
        if self._head is None:
            self._head = node
            self._current = node
        else:
            tail = self._head.prev
            tail.next = node
            node.prev = tail
            node.next = self._head
            self._head.prev = node
        self._task_map[task.task_id] = node
        self._ring_size += 1

    def remove_task(self, task_id: int) -> Task:
        """Remove a task from the CelestialRing.

        Raises:
            KeyError: If the task is not in the CelestialRing.
        """
        if task_id not in self._task_map:
            raise KeyError(f"Task {task_id} not found in CelestialRing")
        node = self._task_map.pop(task_id)
        self._ring_size -= 1
        if self._ring_size == 0:
            self._head = None
            self._current = None
        else:
            node.prev.next = node.next
            node.next.prev = node.prev
            if self._head is node:
                self._head = node.next
            if self._current is node:
                self._current = node.next
        node.task.state = TaskState.TERMINATED
        return node.task

    def schedule_next(self) -> Task | None:
        """Select the next task to run from the CelestialRing.

        Advances through the CelestialRing to find a READY task.
        Consumes one tick from its CelestialQuantum. When a task's
        quantum is exhausted, it reloads and the scheduler moves on.

        Returns:
            The next Task to execute, or None if the ring is empty.
        """
        if self._current is None:
            return None
        start = self._current
        while True:
            task = self._current.task
            if task.state == TaskState.READY:
                task.state = TaskState.RUNNING
                task.remaining_ticks -= 1
                task.total_cpu_ticks += 1
                if task.remaining_ticks <= 0:
                    task.remaining_ticks = task.quantum.effective_ticks
                    task.state = TaskState.READY
                    self._current = self._current.next
                return task
            self._current = self._current.next
            if self._current is start:
                return None

    def set_quantum(self, task_id: int, quantum: CelestialQuantum) -> None:
        """Update the CelestialQuantum for a task in the CelestialRing.

        Raises:
            KeyError: If the task is not in the CelestialRing.
        """
        if task_id not in self._task_map:
            raise KeyError(f"Task {task_id} not found in CelestialRing")
        node = self._task_map[task_id]
        node.task.quantum = quantum
        node.task.remaining_ticks = quantum.effective_ticks

    def complete_orbit(self) -> list[Task]:
        """Execute one full CelestialOrbit of the CelestialRing.

        Visits every task in the ring once, returning the list of
        tasks that were scheduled during this orbit.
        """
        if self._head is None:
            return []
        scheduled: list[Task] = []
        visited: set[int] = set()
        node = self._head
        while True:
            if node.task.task_id not in visited:
                visited.add(node.task.task_id)
                if node.task.state in (TaskState.READY, TaskState.RUNNING):
                    node.task.total_cpu_ticks += node.task.quantum.effective_ticks
                    scheduled.append(node.task)
            node = node.next
            if node is self._head:
                break
        self._orbit_count += 1
        return scheduled

    @property
    def size(self) -> int:
        """Number of tasks in the CelestialRing."""
        return self._ring_size

    @property
    def orbits_completed(self) -> int:
        """Number of full CelestialOrbits completed."""
        return self._orbit_count
