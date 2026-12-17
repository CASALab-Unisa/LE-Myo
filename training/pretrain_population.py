"""Population (multi-subject) pre-training on the training repetitions (1, 3, 4, 6) of the source participants.

Same-database pre-training for the intra-subject protocol (all participants):
    python training/pretrain_population.py --dataset DB7 --out models/population/DB7_pre.pt
Subject-disjoint pre-training for personalization (fold 0 of DB7, targets 1-4 excluded):
    python training/pretrain_population.py --dataset DB7 --subjects 5-20 --out models/population/DB7_pre_fold0.pt

Writes the state dict (<out>.pt) and the settings needed to rebuild the network (<out>.json).
"""
import argparse
import gc
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch

from lemyo.data import (DEFAULT_ROOT, DEFAULT_SUFFIX, N_CLASSES, N_SUBJECTS, SEED, h5_path, harmonize, load_h5,
                        load_labels, parse_subjects)
from lemyo.engine import fit, load_compatible, pin, setup_torch
from lemyo.model import build_model, glorot_init_


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-root", default=DEFAULT_ROOT)
    ap.add_argument("--dataset", choices=sorted(N_CLASSES), default="DB7")
    ap.add_argument("--data-suffix", default=DEFAULT_SUFFIX)
    ap.add_argument("--subjects", default="all", help="source participants")
    ap.add_argument("--extra-datasets", default="",
                    help="other databases pooled with all their participants (e.g. DB2); "
                         "only the 40 shared classes are kept (Joint DBs)")
    ap.add_argument("--harmonize", action="store_true", help="DB2/DB3 electrodes in the DB7 order")
    ap.add_argument("--modalities", default="emg,acc", help="emg,acc (default) or emg (sEMG-only)")
    ap.add_argument("--demean", default="", help="modalities whose window mean is removed, e.g. acc")
    ap.add_argument("--no-aux", action="store_true", help="fused head only")
    ap.add_argument("--kin-target", default="", help="glove: kinematic regression during pre-training")
    ap.add_argument("--kin-weight", type=float, default=1.0)
    ap.add_argument("--init-from", default="", help="checkpoint to continue from (sequential DB2 -> DB3)")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--out", required=True, help="checkpoint path, e.g. models/population/DB7_pre.pt")
    args = ap.parse_args()

    device = setup_torch(args.seed, args.threads)
    mods = tuple(m for m in args.modalities.split(",") if m)
    demean = tuple(m for m in args.demean.split(",") if m)
    extra = [d for d in args.extra_datasets.split(",") if d]
    n_cls = min(N_CLASSES[d] for d in [args.dataset] + extra)
    sources = [(args.dataset, s) for s in parse_subjects(args.subjects, N_SUBJECTS[args.dataset])]
    sources += [(d, s) for d in extra for s in range(1, N_SUBJECTS[d] + 1)]

    t0 = time.perf_counter()
    X, Y, K = {m: [] for m in mods}, [], []
    for ds, s in sources:
        y = load_labels(h5_path(args.data_root, ds, args.data_suffix, mods[0], "Train", s)) - 1
        keep = y < n_cls
        for m in mods:
            x = load_h5(h5_path(args.data_root, ds, args.data_suffix, m, "Train", s), m.upper())
            if args.harmonize and ds in ("DB2", "DB3"):
                x = harmonize(x, m)
            if m in demean:
                x = (x - x.mean(axis=1, keepdims=True)).astype(np.float32)
            X[m].append(x[keep])
        Y.append(y[keep])
        if args.kin_target:          # mean finger posture, z-scored per source participant; NaN = no glove
            g = load_h5(h5_path(args.data_root, ds, args.data_suffix, args.kin_target, "Train", s),
                        args.kin_target.upper())
            mu, sd = np.nanmean(g, axis=(0, 1), keepdims=True), np.nanstd(g, axis=(0, 1), keepdims=True) + 1e-6
            K.append(np.nanmean((g - mu) / sd, axis=1).astype(np.float32)[keep])
            del g
        print("  %s s%-2d loaded (%.0f s)" % (ds, s, time.perf_counter() - t0), flush=True)
    y = torch.from_numpy(np.concatenate(Y))
    xs = [pin(torch.from_numpy(np.concatenate(X[m]))) for m in mods]
    channels = {m: xs[i].shape[2] for i, m in enumerate(mods)}
    kin = None
    if args.kin_target:
        kf = np.concatenate(K)
        km = np.isfinite(kf).all(axis=1)
        kf[~km] = 0.0
        kin = (pin(torch.from_numpy(kf)), pin(torch.from_numpy(km)), args.kin_weight)
    del X, K
    gc.collect()
    print("%d training windows, %d source participants, %d classes" % (len(y), len(sources), n_cls), flush=True)

    model = glorot_init_(build_model(n_cls, mods, channels, aux=not args.no_aux,
                                     n_kin=kin[0].shape[1] if kin else 0)).to(device)
    init = torch.load(args.init_from, map_location=device) if args.init_from else None
    n_ep, secs, hist = fit(model, xs, pin(y), [x[:0] for x in xs], y[:0], args.epochs, args.batch_size,
                           schedule="cosine", lr=args.lr, kin=kin, init_state=init, verbose=True)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    torch.save({k: v.cpu() for k, v in model.state_dict().items()}, args.out)
    meta = dict(dataset=args.dataset, n_classes=int(n_cls), modalities=list(mods), channels=channels,
                aux=not args.no_aux, data_suffix=args.data_suffix, demean=args.demean, harmonize=args.harmonize,
                sources=["%s s%d" % src for src in sources])
    with open(os.path.splitext(args.out)[0] + ".json", "w") as f:
        json.dump(meta, f, indent=1)
    print("saved %s  (%d epochs, %.1f min, final training accuracy %.4f)"
          % (args.out, n_ep, secs / 60, hist["train_acc"][-1]))


if __name__ == "__main__":
    main()
