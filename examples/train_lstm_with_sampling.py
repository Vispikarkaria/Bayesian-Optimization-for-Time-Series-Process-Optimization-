#!/usr/bin/env python
import argparse, numpy as np, torch, json
from botsppo.samplers import sample_random, sample_lhs, sample_sobol
from botsppo.fourier import FourierSeriesGenerator10
from botsppo.simulator import TimeSeriesSimulator
from botsppo.dataset import build_series_dataset
from botsppo.train_lstm import train_lstm

def collect(params_mat, fourier, sim):
    t = np.linspace(0, fourier.total_time, int(fourier.total_time / fourier.time_step))
    yvals = []
    for p in params_mat:
        series = fourier.generate(p, t)
        val = sim.simulate(series)
        yvals.append(val)
    yvals = np.asarray(yvals, dtype=np.float32)
    # scale targets to [0,1]
    y_min, y_max = yvals.min(), yvals.max()
    y_scaled = (yvals - y_min) / (y_max - y_min + 1e-12)
    return y_scaled

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=16)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--sampler", type=str, choices=["random", "lhs", "sobol"], default="random")
    ap.add_argument("--device", type=str, default="cpu")
    args = ap.parse_args()

    if args.sampler == "random":
        P = sample_random(args.n, 10, seed=123)
    elif args.sampler == "lhs":
        P = sample_lhs(args.n, 10, seed=123)
    else:
        P = sample_sobol(args.n, 10, seed=123)

    fourier = FourierSeriesGenerator10()
    sim = TimeSeriesSimulator()
    X = build_series_dataset(P, fourier, seq_len=150_000)
    y = torch.tensor(collect(P, fourier, sim), dtype=torch.float32)

    out = train_lstm(X, y, epochs=args.epochs, device=args.device)
    print(json.dumps({"losses": out["losses"]}, indent=2))

if __name__ == "__main__":
    main()
