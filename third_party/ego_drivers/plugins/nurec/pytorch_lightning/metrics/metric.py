try:
    from torchmetrics import Metric as _Metric
except ImportError:
    from torchmetrics.metric import Metric as _Metric

class Metric(_Metric):
    def __init__(self, *args, compute_on_step=True, **kwargs):
        # pytorch-lightning 1.x passed this argument; torchmetrics 0.x/1.x
        # computes eagerly through the same Metric state implementation.
        super().__init__()
