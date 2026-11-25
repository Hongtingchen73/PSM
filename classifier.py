"""Fit and score visual Student-t class memories from frozen features."""

import copy
from math import isfinite
from statistics import median

import torch

from ._learner import _Statistical
from .geometry import fit_geometry, unit
from .model import PASM, class_log_density, posterior_memory


class PSM(_Statistical):
    """Append per-class posteriors and calibrate temperature using initial validation data."""

    # The historical learner identifier is part of the checkpoint format.
    method = "ppca"
    defaults = {
        "K": 20,
        "temperature_candidates": (0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0),
        "score_batch_size": 512,
    }

    def __init__(self, input_dim, config, devices):
        method_params = config.get("method_params", {})
        if "psm" in method_params:
            config = {**config, "method_params": {"ppca": method_params["psm"]}}
        super().__init__(input_dim, config, devices)
        if self.input_dim < 2:
            raise ValueError("PSM requires at least two feature dimensions")
        self.model = None
        self.prior = None
        self.calibration = None
        self.class_names = []
        self.scale = 1.0 / (self.input_dim - 1)

    def bind_data(self, data):
        """Bind the ordered class names for the entire stream."""
        names = list(data.class_ids)
        if len(set(names)) != len(names) or (self.class_names and names != self.class_names):
            raise ValueError("Class identity differs")
        self.class_names = names

    @torch.no_grad()
    def fit(self, x, y, stage, boundaries, callback=None, context=None):
        x, y, low, high, bounds = self._fit_inputs(x, y, stage, boundaries)
        if len(self.class_names) < high:
            raise ValueError("Bind class names before fitting")
        if self.model is not None and set(self.class_names[:low]) != set(self.model.class_ids):
            raise ValueError("Old classes must be the existing prefix of seen classes")
        x = unit(x)
        rank = self.params["K"]
        geometries = []
        for column in range(low, high):
            name = self.class_names[column]
            examples = x[y == column]
            visual_mean = examples.mean(0)
            if visual_mean.norm() < 1e-8:
                raise ValueError(f"Class {name} visual mean is degenerate")
            anchor = unit(visual_mean)
            geometry = fit_geometry(examples, anchor, K=rank)
            if geometry["basis"].shape[1] != rank:
                raise ValueError(f"Class {name} cannot support K={rank}: insufficient samples or rank")
            geometries.append((name, geometry, anchor))

        prior = self.prior
        if prior is None:
            scale = median(geometry["sigma2"] for _, geometry, _ in geometries)
            prior = {"alpha0": 2.0, "kappa0": 1.0, "beta0": scale, "s_base": scale}
        memories = [
            posterior_memory(
                geometry, anchor, name, alpha0=prior["alpha0"],
                kappa0=prior["kappa0"], beta0=prior["beta0"],
            )
            for name, geometry, anchor in geometries
        ]
        model = self.model if self.model is not None else PASM(a=1.0, b=0.0)
        for memory in memories:
            model.append(memory)
        self.model, self.prior = model, prior
        self._finish(stage, bounds, high, callback, {"solver": "visual_ppca", "K": rank, "text_used": False})

    def column_labels(self):
        return list(range(self.seen_classes))

    @torch.no_grad()
    def scores(self, x):
        """Return visual spherical log densities scaled by 1/(D - 1), in stream order."""
        x = self._score_inputs(x)
        names = self.class_names[:self.seen_classes]
        if set(names) != set(self.model.class_ids):
            raise ValueError("PPCA candidate classes differ")
        blocks = []
        for chunk in x.split(self.score_batch_size):
            densities = [class_log_density(chunk, self.model.memories[name]) for name in names]
            blocks.append(torch.stack(densities, dim=1) * self.scale)
        return self._check_scores(torch.cat(blocks))

    def calibrate_initial(self, x, y):
        if self._stage != 0 or self.calibration is not None:
            raise ValueError("Calibration is initial-only, once")
        y = torch.as_tensor(y, dtype=torch.long).cpu()
        if y.ndim != 1 or not len(y) or y.min() < 0 or y.max() >= self.seen_classes:
            raise ValueError("Initial validation labels required")
        logits = self.scores(x)
        if len(logits) != len(y):
            raise ValueError("Calibration requires aligned initial validation scores and labels")
        candidates = self.params["temperature_candidates"]
        if not candidates or any(
            type(temperature) not in (int, float) or not isfinite(temperature) or temperature <= 0
            for temperature in candidates
        ):
            raise ValueError("Temperatures must be positive and finite")
        rows = torch.arange(len(y))
        trials = [
            {"temperature": temperature, "nll": float(-(logits / temperature).log_softmax(1)[rows, y].mean())}
            for temperature in candidates
        ]
        best = min(trials, key=lambda trial: trial["nll"])
        self.calibration = {
            "temperature": best["temperature"],
            "score_scale": self.scale,
            "source": "initial_validation_only",
            "sample_count": len(y),
            "trials": trials,
            "scoring_returns_scaled_logits": True,
            "text_used": False,
        }
        return copy.deepcopy(self.calibration)

    def state_dict(self):
        return {
            **self._base_state(),
            "model": self.model.state_dict(),
            "prior": copy.deepcopy(self.prior),
            "calibration": copy.deepcopy(self.calibration),
            "class_names": self.class_names[:],
            "score_scale": self.scale,
        }

    def load_state_dict(self, state):
        if self.class_names and self.class_names != state["class_names"]:
            raise ValueError("Class identity differs")
        if state["score_scale"] != self.scale:
            raise ValueError("PPCA score scale differs")
        score_batch_size = int(state["params"].get("score_batch_size", self.score_batch_size))
        if score_batch_size < 1:
            raise ValueError("Checkpoint score_batch_size must be positive")
        model = PASM.from_state_dict(state["model"])
        self._load_base(state)
        self.score_batch_size = score_batch_size
        self.model = model
        self.prior = copy.deepcopy(state["prior"])
        self.calibration = copy.deepcopy(state["calibration"])
        self.class_names = list(state["class_names"])
