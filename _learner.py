"""Feature learner state and validation, shared with the historical PSM format."""

import torch


class _Statistical:
    method = ""
    defaults = {"score_batch_size": 2048}

    def __init__(self, input_dim, config, devices):
        self.input_dim = int(input_dim)
        if self.input_dim < 1:
            raise ValueError("input_dim must be positive")
        self.params = dict(self.defaults)
        self.params.update(config.get("method_params", {}).get(self.method, {}))
        self.seed = int(config.get("seed", 1))
        self.device = torch.device(devices[0]) if devices else torch.device("cpu")
        self.score_batch_size = int(self.params.get("score_batch_size", 2048))
        if self.score_batch_size < 1:
            raise ValueError("score_batch_size must be positive")
        self.seen_classes = 0
        self._stage = -1
        self._boundaries = None

    def _inputs(self, x):
        if not isinstance(x, torch.Tensor) or x.ndim != 2 or x.shape[1] != self.input_dim:
            raise ValueError("features must be an N x input_dim tensor")
        if not torch.isfinite(x).all():
            raise ValueError("features must be finite")
        return x.detach().to(device="cpu", dtype=torch.float64)

    def _fit_inputs(self, x, y, stage, boundaries):
        x = self._inputs(x)
        if not isinstance(y, torch.Tensor) or y.ndim != 1 or len(y) != len(x):
            raise ValueError("labels must be a vector aligned with features")
        if y.dtype != torch.long:
            raise ValueError("labels must have dtype torch.long")
        y = y.detach().cpu()
        boundaries = tuple(int(value) for value in boundaries)
        if (len(boundaries) < 2 or boundaries[0] != 0 or
                any(b <= a for a, b in zip(boundaries, boundaries[1:]))):
            raise ValueError("boundaries must be strictly increasing, beginning with zero")
        if stage != self._stage + 1 or not 0 <= stage < len(boundaries) - 1:
            raise ValueError("stages must be fitted once in order")
        if self._boundaries is not None and boundaries != self._boundaries:
            raise ValueError("stream boundaries differ from the fitted stream")
        low, high = boundaries[stage:stage + 2]
        if self.seen_classes != low:
            raise ValueError("stage does not begin at the previously seen class count")
        if y.numel() == 0 or not torch.equal(torch.unique(y), torch.arange(low, high)):
            raise ValueError("fit requires all and only the current stage's class labels")
        return x, y, low, high, boundaries

    def _finish(self, stage, boundaries, high, callback, stats):
        self._stage = int(stage)
        self._boundaries = boundaries
        self.seen_classes = int(high)
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        if callback is not None:
            callback(0, stats)

    def _score_inputs(self, x):
        if self.seen_classes == 0:
            raise RuntimeError("fit a stage before scoring")
        return self._inputs(x)

    def _check_scores(self, scores):
        scores = scores.detach().cpu()
        if not torch.isfinite(scores).all():
            raise FloatingPointError(f"{self.method} produced nonfinite scores")
        return scores

    def _base_state(self):
        return {"version": 1, "method": self.method, "input_dim": self.input_dim,
                "seen_classes": self.seen_classes, "stage": self._stage,
                "boundaries": self._boundaries, "seed": self.seed,
                "params": self.params.copy()}

    def _load_base(self, state):
        if (state.get("version") != 1 or state.get("method") != self.method or
                state.get("input_dim") != self.input_dim):
            raise ValueError("incompatible statistical learner checkpoint")
        self.seen_classes = int(state["seen_classes"])
        self._stage = int(state["stage"])
        self._boundaries = tuple(state["boundaries"]) if state["boundaries"] is not None else None
        self.seed = int(state["seed"])
        self.params = dict(state["params"])
