from __future__ import annotations
import numpy as np

class TimeSeriesSimulator:
    """Toy simulator: transforms series then returns a scalar objective."""
    def __init__(self):
        pass

    def simulate(self, series: np.ndarray) -> float:
        s = np.asarray(series, dtype=float)
        feat = np.sin(s) + np.cos(s)
        return float(np.sum(feat))
