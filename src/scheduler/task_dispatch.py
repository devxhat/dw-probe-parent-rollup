"""
Task dispatcher: Combines CelestialRound and VortexPriority scheduling.

TaskDispatcher integrates the CelestialRoundScheduler (weighted round-robin)
with the VortexPriorityQueue (multi-level feedback) to create a hybrid
scheduling strategy. Each VortexLane runs its own CelestialRing internally,
providing weighted round-robin within each priority band.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Any

from .round_robin import (
    CelestialQuantum,
    CelestialRoundScheduler,
    Task,
    TaskState,
)
from .priority_queue import (
    VortexLane,
    VortexPriorityQueue,
    VortexTask,
    VortexTaskState,
)


class DispatchAction(Enum):
    """Actions that the dispatcher can take."""

    SCHEDULE = auto()
    PREEMPT = auto()
    YIELD = auto()
    IDLE = auto()


@dataclass
class DispatchRecord:
    """Record of a dispatch decision."""

    action: DispatchAction
    task_id: int | None
    priority: int
    quantum_ticks: int
    timestamp: int = 0


class TaskDispatcher:
    """Hybrid scheduler combining CelestialRound and VortexPriority.

    The TaskDispatcher maintains a VortexPriorityQueue for global priority
    ordering and a CelestialRoundScheduler per VortexLane for weighted
    round-robin within each priority band. Tasks flow between VortexLanes
    based on behavior while receiving CelestialQuantum time slices.
    """

    def __init__(
        self,
        num_priority_lanes: int = 8,
        default_quantum_ticks: int = 10,
    ) -> None:
        self._priority_queue = VortexPriorityQueue(num_lanes=num_priority_lanes)
        self._lane_schedulers: dict[int, CelestialRoundScheduler] = {
            i: CelestialRoundScheduler(default_ticks=default_quantum_ticks)
            for i in range(num_priority_lanes)
        }
        self._default_quantum_ticks = default_quantum_ticks
        self._num_lanes = num_priority_lanes
        self._running_task: Task | None = None
        self._dispatch_log: list[DispatchRecord] = []
        self._tick_counter: int = 0
        self._task_registry: dict[int, tuple[Task, VortexTask]] = {}

    def add_task(
        self,
        task: Task,
        priority: int = 0,
        quantum: CelestialQuantum | None = None,
    ) -> None:
        """Add a task with a given priority and CelestialQuantum.

        The task is placed into the appropriate VortexLane and registered
        in that lane's CelestialRoundScheduler with the specified quantum.

        Args:
            task: The scheduling Task entity.
            priority: VortexLane priority level.
            quantum: CelestialQuantum for round-robin; uses default if None.
        """
        if quantum is not None:
            task.quantum = quantum
        lane_priority = max(0, min(priority, self._num_lanes - 1))
        vortex_task = VortexTask(
            task_id=task.task_id,
            name=task.name,
            priority=lane_priority,
        )
        self._priority_queue.enqueue(vortex_task, priority=lane_priority)
        self._lane_schedulers[lane_priority].add_task(task)
        self._task_registry[task.task_id] = (task, vortex_task)

    def dispatch_next(self) -> DispatchRecord:
        """Select and dispatch the next task to run.

        Scans VortexLanes from highest to lowest priority. Within the
        selected lane, uses the CelestialRoundScheduler to pick the
        next task according to its CelestialQuantum allocation.

        Returns:
            A DispatchRecord describing the scheduling decision.
        """
        self._tick_counter += 1
        for lane_priority in range(self._num_lanes - 1, -1, -1):
            scheduler = self._lane_schedulers[lane_priority]
            if scheduler.size > 0:
                task = scheduler.schedule_next()
                if task is not None:
                    self._running_task = task
                    record = DispatchRecord(
                        action=DispatchAction.SCHEDULE,
                        task_id=task.task_id,
                        priority=lane_priority,
                        quantum_ticks=task.quantum.effective_ticks,
                        timestamp=self._tick_counter,
                    )
                    self._dispatch_log.append(record)
                    return record
        idle_record = DispatchRecord(
            action=DispatchAction.IDLE,
            task_id=None,
            priority=-1,
            quantum_ticks=0,
            timestamp=self._tick_counter,
        )
        self._dispatch_log.append(idle_record)
        return idle_record

    def preempt(self, task_id: int) -> DispatchRecord:
        """Preempt a running task and trigger VortexDescent.

        The preempted task is demoted one VortexLane (VortexDescent)
        as a penalty for consuming its full CelestialQuantum.

        Raises:
            KeyError: If the task is not registered.
        """
        self._tick_counter += 1
        if task_id not in self._task_registry:
            raise KeyError(f"Task {task_id} not found in dispatcher")
        task, vortex_task = self._task_registry[task_id]
        task.state = TaskState.READY
        old_lane = vortex_task.priority
        if old_lane > 0:
            self._lane_schedulers[old_lane].remove_task(task_id)
            self._priority_queue.descend(task_id)
            new_lane = old_lane - 1
            vortex_task.priority = new_lane
            task.remaining_ticks = task.quantum.effective_ticks
            self._lane_schedulers[new_lane].add_task(task)
        record = DispatchRecord(
            action=DispatchAction.PREEMPT,
            task_id=task_id,
            priority=vortex_task.priority,
            quantum_ticks=task.quantum.effective_ticks,
            timestamp=self._tick_counter,
        )
        self._dispatch_log.append(record)
        return record

    def yield_cpu(self, task_id: int) -> DispatchRecord:
        """Voluntarily yield CPU, triggering VortexElevation.

        Tasks that yield early (I/O-bound) are rewarded with promotion
        to a higher VortexLane (VortexElevation).

        Raises:
            KeyError: If the task is not registered.
        """
        self._tick_counter += 1
        if task_id not in self._task_registry:
            raise KeyError(f"Task {task_id} not found in dispatcher")
        task, vortex_task = self._task_registry[task_id]
        task.state = TaskState.READY
        old_lane = vortex_task.priority
        if old_lane < self._num_lanes - 1:
            self._lane_schedulers[old_lane].remove_task(task_id)
            self._priority_queue.elevate(task_id)
            new_lane = old_lane + 1
            vortex_task.priority = new_lane
            task.remaining_ticks = task.quantum.effective_ticks
            self._lane_schedulers[new_lane].add_task(task)
        record = DispatchRecord(
            action=DispatchAction.YIELD,
            task_id=task_id,
            priority=vortex_task.priority,
            quantum_ticks=task.quantum.effective_ticks,
            timestamp=self._tick_counter,
        )
        self._dispatch_log.append(record)
        return record

    def get_dispatch_history(self) -> list[DispatchRecord]:
        """Return the full dispatch log."""
        return list(self._dispatch_log)

    def get_stats(self) -> dict[str, Any]:
        """Return dispatcher statistics."""
        return {
            "total_ticks": self._tick_counter,
            "total_dispatches": len(self._dispatch_log),
            "registered_tasks": len(self._task_registry),
            "lane_sizes": {
                lane: sched.size
                for lane, sched in self._lane_schedulers.items()
            },
        }
