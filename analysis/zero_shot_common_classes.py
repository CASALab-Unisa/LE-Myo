"""Cross-subject recognition without labeled target data on the 40 classes shared by DB7 and DB2
(supplementary Table S7): pre-training on the source participants of one fold (DB7, DB2 or both,
optionally with a subject-adversarial branch), then zero-shot and AdaBN evaluation on the
held-out participants of both databases.

    python analysis/zero_shot_common_classes.py --fold 0 --train-ds DB7,DB2 --out results/zs_joint_f0.csv
    python analysis/zero_shot_common_classes.py --fold 0 --train-ds DB7,DB2 --adversarial --out results/zs_adv_f0.csv
    python analysis/zero_shot_common_classes.py --fold 0 --train-ds DB7 --out results/zs_db7_f0.csv
"""
import argparse
import csv
import math
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from lemyo.data import COMMON_CLASSES, DEFAULT_ROOT, DEFAULT_SUFFIX, SEED, h5_path, load_h5, load_labels
from lemyo.engine import adapt_bn, pin, predict_proba, setup_torch
from lemyo.model import build_model, glorot_init_

N_SUBJ, PER_FOLD = {"DB7": 20, "DB2": 40}, {"DB7": 4, "DB2": 8}


def fold_subjects(ds, k):
    """Fold k holds out DB7 participants 4k+1..4k+4 and DB2 participants 8k+1..8k+8."""
    test = list(range(k * PER_FOLD[ds] + 1, (k + 1) * PER_FOLD[ds] + 1))
    return [s for s in range(1, N_SUBJ[ds] + 1) if s not in test], test


def load_split(root, suffix, ds, s, split):
    e = load_h5(h5_path(root, ds, suffix, "emg", split, s), "EMG")
    a = load_h5(h5_path(root, ds, suffix, "acc", split, s), "ACC")
    y = load_labels(h5_path(root, ds, suffix, "emg", split, s)) - 1
    keep = y < COMMON_CLASSES
    return e[keep], a[keep], y[keep]


class GradientReversal(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, coeff):
        ctx.coeff = coeff
        return x.view_as(x)

    @staticmethod
    def backward(ctx, g):
        return -ctx.coeff * g, None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-root", default=DEFAULT_ROOT)
    ap.add_argument("--data-suffix", default=DEFAULT_SUFFIX)
    ap.add_argument("--fold", type=int, required=True, choices=range(5))
    ap.add_argument("--train-ds", default="DB7,DB2", help="source databases: DB7, DB2 or DB7,DB2")
    ap.add_argument("--adversarial", action="store_true", help="subject-adversarial branch (gradient reversal)")
    ap.add_argument("--adv-weight", type=float, default=0.3)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    dev = setup_torch(SEED)
    t0 = time.perf_counter()
    E, A, Y, D = [], [], [], []
    for ds in args.train_ds.split(","):
        for s in fold_subjects(ds, args.fold)[0]:
            e, a, y = load_split(args.data_root, args.data_suffix, ds, s, "Train")
            E.append(e); A.append(a); Y.append(y); D.append(np.full(len(y), len(D)))
        print("  %s source participants loaded (%.0f s)" % (ds, time.perf_counter() - t0), flush=True)
    n_dom = len(D)
    E, A = pin(torch.from_numpy(np.concatenate(E))), pin(torch.from_numpy(np.concatenate(A)))
    Y, Dm = torch.from_numpy(np.concatenate(Y)), torch.from_numpy(np.concatenate(D))
    n = len(Y)

    model = glorot_init_(build_model(COMMON_CLASSES, ("emg", "acc"))).to(dev)
    feat = {}
    model.fused.register_forward_hook(lambda m, i, o: feat.__setitem__("f", i[0]))
    params = list(model.parameters())
    if args.adversarial:
        dom = nn.Sequential(nn.Linear(model.fused.in_features, 128), nn.ReLU(), nn.Linear(128, n_dom)).to(dev)
        params += list(dom.parameters())
    opt = torch.optim.Adam(params, lr=1e-3, eps=1e-7)
    steps, step = args.epochs * math.ceil(n / args.batch_size), 0
    for ep in range(args.epochs):
        for g in opt.param_groups:
            g["lr"] = 1e-3 * 0.5 * (1 + math.cos(math.pi * ep / args.epochs))
        model.train()
        perm = torch.randperm(n)
        for i in range(0, n, args.batch_size):
            idx = perm[i:i + args.batch_size]
            yb = Y[idx].to(dev)
            heads = model(E[idx].to(dev, non_blocking=True), A[idx].to(dev, non_blocking=True))
            loss = sum(F.cross_entropy(o, yb) for o in heads)
            if args.adversarial:
                coeff = args.adv_weight * (2 / (1 + math.exp(-10 * step / steps)) - 1)
                loss = loss + F.cross_entropy(dom(GradientReversal.apply(feat["f"], coeff)), Dm[idx].to(dev))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            step += 1
        print("  epoch %2d (%.0f s)" % (ep + 1, time.perf_counter() - t0), flush=True)

    clean = {k: v.clone() for k, v in model.state_dict().items()}
    rows = []
    for ds in ("DB7", "DB2"):
        for s in fold_subjects(ds, args.fold)[1]:
            e, a, y = load_split(args.data_root, args.data_suffix, ds, s, "Test")
            xs = [torch.from_numpy(e), torch.from_numpy(a)]
            res = []
            for adabn in (False, True):
                model.load_state_dict(clean)
                if adabn:                               # unlabeled training repetitions of the target
                    et, at, _ = load_split(args.data_root, args.data_suffix, ds, s, "Train")
                    adapt_bn(model, [torch.from_numpy(et), torch.from_numpy(at)], 512)
                res.append(float(np.mean(predict_proba(model, xs, 1024).cpu().numpy().argmax(1) == y)))
            rows.append((ds, s, *res))
            print("  %s s%-2d  zero-shot %6.2f %%  AdaBN %6.2f %%" % (ds, s, 100 * res[0], 100 * res[1]), flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["dataset", "subject", "accuracy", "accuracy_adabn"])
        w.writerows([(r[0], r[1], "%.6f" % r[2], "%.6f" % r[3]) for r in rows])


if __name__ == "__main__":
    main()
