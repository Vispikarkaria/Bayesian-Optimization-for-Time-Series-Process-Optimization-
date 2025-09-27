from __future__ import annotations
import numpy as np
import torch
from typing import Tuple, List
from .fourier import FourierSeriesGenerator10

def build_series_dataset(params_mat: np.ndarray,
                         fourier: FourierSeriesGenerator10,
                         seq_len: int | None = 150_000) -> torch.Tensor:
    t = np.linspace(0, fourier.total_time, int(fourier.total_time / fourier.time_step))
    series_list: List[np.ndarray] = []
    for p in params_mat:
        y = fourier.generate(p, t)
        if seq_len is not None:
            y = y[:seq_len]
        # min-max scale per-series to [0,1]
        y_min, y_max = y.min(), y.max()
        y = (y - y_min) / (y_max - y_min + 1e-12)
        series_list.append(y.astype(np.float32))

    X = np.stack(series_list, axis=0)[:, :, None]  # (N, T, 1)
    return torch.tensor(X, dtype=torch.float32)
