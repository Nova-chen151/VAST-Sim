"""Fast PyTorch implementation of the Waymo Sim Agents metrics."""


def compute_scenario_metrics_for_bundle(*args, **kwargs):
    """Lazily import the evaluator so lightweight CLI operations stay fast."""

    from .fast_sim_agents_metrics.metrics import (
        compute_scenario_metrics_for_bundle as _compute,
    )

    return _compute(*args, **kwargs)


__all__ = ["compute_scenario_metrics_for_bundle"]
