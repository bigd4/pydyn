"""Optional MD lifecycle hooks with stateless defaults and explicit ownership."""

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True, slots=True)
class StepCandidate:
    """Proposed end clock and the conditions used to propagate this step.

    Times are in ps. conditions_clock is the (step, time) at which the driver
    resolved conditions. Neither public counter has advanced yet.
    """

    step: int
    time: float
    conditions: Any
    conditions_clock: tuple[int, float]


class SimulationHook:
    """Implement only the callbacks a component needs.

    Force queries may be speculative. Commit history in after_step.
    Write output in on_output once all histories have committed.
    """
    def force_evaluators(self):
        return ()

    def validate(self, sim):
        pass

    def on_initialize(self, sim):
        pass

    def before_step(self, sim):
        pass

    def geometry_changed(self, state, context, fields):
        pass

    def after_step(self, sim, candidate: StepCandidate):
        pass

    def on_output(self, sim):
        pass

    def on_error(self, sim, error):
        pass

    def on_finalize(self, sim):
        pass


# Capture the empty implementations before any class-level overrides.
_EMPTY_STEP_METHODS = {
    "before_step": SimulationHook.before_step,
    "after_step": SimulationHook.after_step,
    "on_output": SimulationHook.on_output,
}
