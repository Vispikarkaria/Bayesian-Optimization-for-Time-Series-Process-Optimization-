from __future__ import annotations
import numpy as np
import torch
from typing import Tuple, Dict, Any, List

from botorch.models import SingleTaskGP
from botorch.fit import fit_gpytorch_model
from botorch.acquisition import UpperConfidenceBound
from botorch.optim import optimize_acqf
from gpytorch.mlls import ExactMarginalLogLikelihood

from .fourier import FourierSeriesGenerator10
from .simulator import TimeSeriesSimulator

Tensor = torch.Tensor

class BOTSPO:
    """Bayesian Optimization of Time-Series Profiles with Parametric Operator."""
    def __init__(self, total_time: float = 400.0, time_step: float = 0.002,
                 device: str = "cpu"):
        self.device = torch.device(device)
        self.fourier = FourierSeriesGenerator10(total_time=total_time, time_step=time_step)
        self.sim = TimeSeriesSimulator()
        self.dim = 10
        self.bounds = torch.tensor(np.vstack([np.zeros(self.dim), np.ones(self.dim)]),
                                   dtype=torch.float32, device=self.device)
        self.gp = None
        self.X = None
        self.Y = None

    def objective(self, params_np: np.ndarray) -> float:
        t = np.linspace(0, self.fourier.total_time, int(self.fourier.total_time / self.fourier.time_step))
        y = self.fourier.generate(params_np, t)
        # maximize simulator -> minimize negative value for BO
        return float(-self.sim.simulate(y))

    def seed(self, n: int = 10, seed: int | None = 123) -> None:
        rng = np.random.default_rng(seed)
        X0 = rng.random((n, self.dim))
        y_list = [self.objective(x) for x in X0]
        Y0 = np.array(y_list, dtype=np.float32).reshape(-1, 1)

        self.X = torch.tensor(X0, dtype=torch.float32, device=self.device)
        self.Y = torch.tensor(Y0, dtype=torch.float32, device=self.device)

        self.gp = SingleTaskGP(self.X, self.Y)
        mll = ExactMarginalLogLikelihood(self.gp.likelihood, self.gp)
        fit_gpytorch_model(mll)

    def step(self, beta: float = 1.0, num_restarts: int = 10, raw_samples: int = 128) -> Dict[str, Any]:
        assert self.gp is not None, "Call seed() before step()."
        acq = UpperConfidenceBound(self.gp, beta=beta)
        cand, _ = optimize_acqf(acq, bounds=self.bounds, q=1,
                                num_restarts=num_restarts, raw_samples=raw_samples)
        cand_np = cand.detach().cpu().numpy().reshape(-1)
        y = self.objective(cand_np)
        y_t = torch.tensor([[y]], dtype=torch.float32, device=self.device)

        X_new = torch.cat([self.X, cand], dim=0)
        Y_new = torch.cat([self.Y, y_t], dim=0)

        self.gp = SingleTaskGP(X_new, Y_new)
        mll = ExactMarginalLogLikelihood(self.gp.likelihood, self.gp)
        fit_gpytorch_model(mll)

        self.X, self.Y = X_new, Y_new

        best_idx = int(torch.argmin(self.Y))  # because we're minimizing negative
        return {
            "candidate": cand_np.tolist(),
            "y": float(y),
            "best_y": float(self.Y[best_idx].item()),
            "best_x": self.X[best_idx].detach().cpu().numpy().tolist()
        }

    def run(self, steps: int = 20, beta: float = 1.0) -> Dict[str, Any]:
        hist = {"y": [], "best_y": []}
        for _ in range(steps):
            out = self.step(beta=beta)
            hist["y"].append(out["y"])
            hist["best_y"].append(out["best_y"])
        return hist
