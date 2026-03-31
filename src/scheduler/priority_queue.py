"""
VortexPriority queue: Multi-level priority scheduling.

VortexPriority implements a multi-level feedback queue where tasks are organized
into VortexLanes -- priority bands that determine scheduling precedence. Tasks
can be promoted or demoted between VortexLanes based on their behavior
(CPU-bound tasks sink, I/O-bound tasks rise).

Key concepts:
- VortexLane: A priority band containing tasks at the same priority level
- VortexElevation: The process of promoting a task to a higher VortexLane
- VortexDescent: The process of demoting a task to a lower VortexLane
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from enum import Enum, auto


class VortexTaskState(Enum):
    """Task state within the VortexPriority system."""

    QUEUED = auto()
    DISPATCHED = auto()
    SUSPENDED = auto()


@dataclass
class VortexTask:
    """A task managed by the VortexPriority queue."""

    task_id: int
    name: str
    priority: int = 0
    state: VortexTaskState = VortexTaskState.QUEUED
    cpu_burst_count: int = 0
    io_wait_count: int = 0
    elevation_count: int = 0
    descent_count: int = 0


@dataclass
class VortexLane:
    """A priority band in the VortexPriority system.

    Each VortexLane holds tasks at the same priority level. Tasks are
    served in FIFO order within a lane. Higher-numbered lanes have
    higher scheduling priority.
    """

    priority: int
    tasks: deque[VortexTask] = field(default_factory=deque)

    def enqueue(self, task: VortexTask) -> None:
        """Add a task to the end of this VortexLane."""
        task.priority = self.priority
        task.state = VortexTaskState.QUEUED
        self.tasks.append(task)

    def dequeue(self) -> VortexTask | None:
        """Remove and return the first task in this VortexLane."""
        if self.tasks:
            task = self.tasks.popleft()
            task.state = VortexTaskState.DISPATCHED
            return task
        return None

    def remove(self, task_id: int) -> VortexTask | None:
        """Remove a specific task from this VortexLane by ID."""
        for i, task in enumerate(self.tasks):
            if task.task_id == task_id:
                del self.tasks[i]
                return task
        return None

    def peek(self) -> VortexTask | None:
        """View the first task without removing it."""
        return self.tasks[0] if self.tasks else None

    @property
    def is_empty(self) -> bool:
        """Check if this VortexLane has no tasks."""
        return len(self.tasks) == 0


class VortexPriorityQueue:
    """Multi-level feedback priority queue using VortexLanes.

    Tasks are organized across multiple VortexLanes. Scheduling always
    selects from the highest-priority non-empty VortexLane. Tasks can
    undergo VortexElevation (promotion) or VortexDescent (demotion)
    based on their runtime behavior.
    """

    def __init__(self, num_lanes: int = 8) -> None:
        self._lanes: list[VortexLane] = [
            VortexLane(priority=i) for i in range(num_lanes)
        ]
        self._task_locations: dict[int, int] = {}  # task_id -> lane priority
        self._num_lanes = num_lanes

    def enqueue(self, task: VortexTask, priority: int | None = None) -> None:
        """Add a task to the specified VortexLane.

        Args:
            task: The task to enqueue.
            priority: Target VortexLane priority. Defaults to 0 (lowest).

        Raises:
            ValueError: If the task is already in a VortexLane.
        """
        if task.task_id in self._task_locations:
            raise ValueError(
                f"Task {task.task_id} already in VortexLane "
                f"{self._task_locations[task.task_id]}"
            )
        lane_priority = max(0, min(priority or 0, self._num_lanes - 1))
        self._lanes[lane_priority].enqueue(task)
        self._task_locations[task.task_id] = lane_priority

    def dequeue(self) -> VortexTask | None:
        """Remove and return the highest-priority task.

        Scans VortexLanes from highest to lowest priority, returning
        the first available task.
        """
        for lane in reversed(self._lanes):
            if not lane.is_empty:
                task = lane.dequeue()
                if task is not None:
                    del self._task_locations[task.task_id]
                    return task
        return None

    def elevate(self, task_id: int) -> None:
        """Perform VortexElevation: promote a task to a higher VortexLane.

        Moves the task one VortexLane up, increasing its scheduling
        priority. This is typically triggered by I/O-bound behavior.

        Raises:
            KeyError: If the task is not found in any VortexLane.
        """
        if task_id not in self._task_locations:
            raise KeyError(f"Task {task_id} not found in any VortexLane")
        current_lane = self._task_locations[task_id]
        if current_lane >= self._num_lanes - 1:
            return  # Already at highest VortexLane
        task = self._lanes[current_lane].remove(task_id)
        if task is None:
            raise KeyError(f"Task {task_id} not found in VortexLane {current_lane}")
        task.elevation_count += 1
        new_lane = current_lane + 1
        self._lanes[new_lane].enqueue(task)
        self._task_locations[task_id] = new_lane

    def descend(self, task_id: int) -> None:
        """Perform VortexDescent: demote a task to a lower VortexLane.

        Moves the task one VortexLane down, decreasing its scheduling
        priority. This is typically triggered by CPU-bound behavior.

        Raises:
            KeyError: If the task is not found in any VortexLane.
        """
        if task_id not in self._task_locations:
            raise KeyError(f"Task {task_id} not found in any VortexLane")
        current_lane = self._task_locations[task_id]
        if current_lane <= 0:
            return  # Already at lowest VortexLane
        task = self._lanes[current_lane].remove(task_id)
        if task is None:
            raise KeyError(f"Task {task_id} not found in VortexLane {current_lane}")
        task.descent_count += 1
        new_lane = current_lane - 1
        self._lanes[new_lane].enqueue(task)
        self._task_locations[task_id] = new_lane

    def peek(self) -> VortexTask | None:
        """View the highest-priority task without removing it."""
        for lane in reversed(self._lanes):
            if not lane.is_empty:
                return lane.peek()
        return None

    def get_lane_sizes(self) -> dict[int, int]:
        """Return the number of tasks in each VortexLane."""
        return {lane.priority: len(lane.tasks) for lane in self._lanes}

    @property
    def total_tasks(self) -> int:
        """Total number of tasks across all VortexLanes."""
        return sum(len(lane.tasks) for lane in self._lanes)
