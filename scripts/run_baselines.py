#!/usr/bin/env python
import argparse, json, numpy as np
from botsppo.samplers import sample_random, sample_lhs, sample_sobol
from botsppo.fourier import FourierSeriesGenerator10
from botsppo.simulator import TimeSeriesSimulator

def evaluate(params_mat, fourier, sim):
    t = np.linspace(0, fourier.total_time, int(fourier.total_time / fourier.time_step))
    vals = []
    for p in params_mat:
        y = fourier.generate(p, t)
        vals.append(sim.simulate(y))
    return np.array(vals)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=32)
    args = ap.parse_args()

    f = FourierSeriesGenerator10()
    s = TimeSeriesSimulator()

    rnd = sample_random(args.n, 10, seed=123)
    lhs = sample_lhs(args.n, 10, seed=123)
    sob = sample_sobol(args.n, 10, seed=123)

    rnd_vals = evaluate(rnd, f, s)
    lhs_vals = evaluate(lhs, f, s)
    sob_vals = evaluate(sob, f, s)

    out = {
        "random_mean": float(rnd_vals.mean()),
        "lhs_mean": float(lhs_vals.mean()),
        "sobol_mean": float(sob_vals.mean())
    }
    print(json.dumps(out, indent=2))

if __name__ == "__main__":
    main()
