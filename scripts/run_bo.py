#!/usr/bin/env python
import argparse, json, numpy as np, torch
from botsppo.bo import BOTSPO

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed_n", type=int, default=10)
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--beta", type=float, default=1.0)
    ap.add_argument("--device", type=str, default="cpu")
    args = ap.parse_args()

    bo = BOTSPO(device=args.device)
    bo.seed(n=args.seed_n)
    hist = bo.run(steps=args.steps, beta=args.beta)

    print(json.dumps({"y": hist["y"], "best_y": hist["best_y"]}, indent=2))

if __name__ == "__main__":
    main()
