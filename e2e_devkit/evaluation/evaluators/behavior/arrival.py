"""ArrivalEvaluator: devkit evaluate_arrival semantics on public Scene evidence.

See the imported numerical function for thresholds and scalar diagnostic fields.
BehaviorEvaluator documents the metric values and their aggregation.
"""

from e2e_devkit.evaluation.evaluators.behavior.metrics import (
    DEFAULT_HEADING_TOLERANCE_DEG,
    DEFAULT_POSITION_TOLERANCE_M,
    evaluate_arrival,
)

from .base import BehaviorEvaluator


class ArrivalEvaluator(BehaviorEvaluator):
    name = "arrival"
    function = staticmethod(evaluate_arrival)
    defaults = {
        "position_tolerance_m": DEFAULT_POSITION_TOLERANCE_M,
        "heading_tolerance_deg": DEFAULT_HEADING_TOLERANCE_DEG,
    }
    reference = True
    scenes_batch = True
