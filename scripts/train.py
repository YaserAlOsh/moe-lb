#!/usr/bin/env python3
"""Single training run.
  python scripts/train.py --preset tiny --synthetic --ctrl delayaware --delay 4 --schedule fw:0.5,wiki:0.5 --tokens 2e5 --out results/dev
"""
import argparse, dataclasses, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from moe_lb.train import Args, run

ap = argparse.ArgumentParser()
for f in dataclasses.fields(Args):
    t = f.type if f.type in (int, float, str) else {"int": int, "float": float, "str": str, "bool": bool}[f.type]
    if t is bool:
        ap.add_argument("--" + f.name.replace("_", "-"), action="store_true")
    else:
        ap.add_argument("--" + f.name.replace("_", "-"), type=t, default=f.default)
ns = ap.parse_args()
run(Args(**{k.replace("-", "_"): v for k, v in vars(ns).items()}))
