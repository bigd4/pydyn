"""Log the completed-step centroid CV and effective bias energy."""

from pathlib import Path

EV_TO_KJMOL = 96.48533212331002


class ColvarLogger:
    """A Simulation.attach callback writing PLUMED-style COLVAR rows.

    ``time`` is in ps and ``umb.bias`` is U_bias in kJ/mol. The first row
    written by this logger starts a new file.
    """

    def __init__(self, path, evaluator):
        self.path = Path(path)
        self.evaluator = evaluator
        self._started = False

    def start_output_segment(self):
        from pydyn.observers import reserve_segment
        self.path = reserve_segment(self.path)
        self._started = False

    def __call__(self, simulation):
        if simulation.ensemble.force_evaluator is not self.evaluator:
            raise ValueError("COLVAR must read the ensemble's centroid bias evaluator")
        values = self.evaluator.last_evaluation(simulation.state)
        cv = values["CV"]
        if cv is None:
            raise ValueError("COLVAR logging requires a scalar CV from the centroid bias")
        if not self._started:
            self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a" if self._started else "w", encoding="utf-8") as output:
            if not self._started:
                output.write("#! FIELDS time cnb umb.bias\n")
            energy = values["U_bias"] * EV_TO_KJMOL
            output.write(f"{simulation.time:.12g}\t{cv:.12g}\t{energy:.12g}\n")
        self._started = True
