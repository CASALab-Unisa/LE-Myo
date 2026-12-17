"""Parameters, FLOPs and single-window CPU latency (Sec. V-E and supplementary Table S26):
forward pass only, FP32, batch size 1, 50 warm-up and --iters timed passes.

    python analysis/inference_cost.py --classes 49 --threads 1
"""
import argparse
import os
import platform
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch
from torch.utils.flop_counter import FlopCounterMode

from lemyo.model import build_model, count_parameters


@torch.no_grad()
def measure(model, inputs, iters):
    model.eval()
    fc = FlopCounterMode(display=False)
    with fc:
        model(*inputs)
    for _ in range(50):
        model(*inputs)
    ts = []
    for _ in range(iters):
        t0 = time.perf_counter()
        model(*inputs)
        ts.append(1000 * (time.perf_counter() - t0))
    return count_parameters(model), fc.get_total_flops(), np.median(ts), np.percentile(ts, 95)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--classes", type=int, default=49, help="49 (DB2/DB3) or 40 (DB7)")
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--iters", type=int, default=1000)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    emg, acc = torch.randn(1, 400, 12), torch.randn(1, 400, 36)
    print("CPU %s, %d thread(s), PyTorch %s, %d classes"
          % (platform.processor() or platform.machine(), args.threads, torch.__version__, args.classes))
    print("%-14s %12s %10s %12s %10s" % ("network", "parameters", "GFLOPs", "median (ms)", "P95 (ms)"))
    for name, mods, x in (("sEMG + ACC", ("emg", "acc"), (emg, acc)), ("sEMG only", ("emg",), (emg,)),
                          ("ACC only", ("acc",), (acc,))):
        p, fl, med, p95 = measure(build_model(args.classes, mods), x, args.iters)
        print("%-14s %12d %10.3f %12.2f %10.2f" % (name, p, fl / 1e9, med, p95))


if __name__ == "__main__":
    main()
