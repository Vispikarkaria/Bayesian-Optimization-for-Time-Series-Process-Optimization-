from __future__ import annotations
import numpy as np
import torch
from torch.utils.data import TensorDataset, DataLoader
from typing import Dict, Any
from .models import TimeSeriesLSTM

def train_lstm(X: torch.Tensor, y: torch.Tensor, epochs: int = 5, batch_size: int = 1,
               lr: float = 1e-3, device: str = "cpu") -> Dict[str, Any]:
    device = torch.device(device)
    X = X.to(device)
    y = y.to(device).float().view(-1, 1)

    ds = TensorDataset(X, y)
    dl = DataLoader(ds, batch_size=batch_size, shuffle=True)

    model = TimeSeriesLSTM(input_size=1, hidden_size=64, output_size=1).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = torch.nn.MSELoss()

    losses = []
    for ep in range(epochs):
        model.train()
        ep_loss = 0.0
        for xb, yb in dl:
            opt.zero_grad()
            pred = model(xb)
            loss = loss_fn(pred, yb)
            loss.backward()
            opt.step()
            ep_loss += loss.item() * xb.size(0)
        ep_loss /= len(ds)
        losses.append(ep_loss)
    return {"model": model, "losses": losses}
