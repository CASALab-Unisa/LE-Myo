"""Gesture recognition with a saved model: subject-specific (train_subject.py --save-model) or
population checkpoint (pretrain_population.py).

Input windows
  NinaPro    the preprocessed windows of one participant (default: test repetitions 2 and 5)
               python inference/predict.py --model models/DB7_intra/s1.pt --data-root $DATA
  own data   an .npz with emg (N, 400, 12) and/or acc (N, 400, 36), preprocessed like NinaPro;
             optional y (0-based labels) and rep (execution index of each window, for the vote)
               python inference/predict.py --model models/DB7_intra/s1.pt --windows my_windows.npz

Decision rule (--heads)
  mean    average of the fused, sEMG and ACC head probabilities (paper, Eq. 3; default)
  fused   fused head only
  emg     sEMG head only: needs only the sEMG windows
  acc     ACC head only: needs only the ACC windows

Options
  --adabn   re-estimate the BatchNorm statistics on unlabeled windows of the same person before
            predicting (NinaPro: the training repetitions; own data: --adapt-windows)
  execution-level accuracy (majority vote per gesture execution) is reported when labels and
  repetition/execution indices are available.
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch
from sklearn.metrics import f1_score

from lemyo.data import DEFAULT_ROOT, h5_path, harmonize, load_h5, load_labels, load_reps
from lemyo.engine import adapt_bn, execution_vote, head_probabilities
from lemyo.model import build_model


def load_model(path, device):
    with open(os.path.splitext(path)[0] + ".json") as f:
        meta = json.load(f)
    model = build_model(meta["n_classes"], meta["modalities"], meta["channels"], aux=meta["aux"])
    state = {k: v for k, v in torch.load(path, map_location="cpu").items() if not k.startswith("kin_head")}
    model.load_state_dict(state)
    return model.to(device).eval(), meta


def prepare(x, m, meta):
    x = np.nan_to_num(x)
    if meta.get("harmonize") and m in ("emg", "acc"):
        x = harmonize(x, m)
    if m in (meta.get("demean") or "").split(","):
        x = x - x.mean(axis=1, keepdims=True)
    return np.ascontiguousarray(x, dtype=np.float32)


@torch.no_grad()
def predict(model, xs, heads, device, batch_size=512):
    """Probabilities of the chosen decision rule and, for the multimodal network, of every head."""
    n = next(iter(xs.values())).shape[0]
    t = {m: torch.from_numpy(x) for m, x in xs.items()}
    if not hasattr(model, "fused"):                                  # single-modality network
        m = model.modalities[0]
        p = np.concatenate([torch.softmax(model(t[m][i:i + batch_size].to(device)), 1).cpu().numpy()
                            for i in range(0, n, batch_size)])
        return p, {}
    if heads in ("emg", "acc"):
        p = np.concatenate([torch.softmax(model.single_head(heads, t[heads][i:i + batch_size].to(device)), 1)
                            .cpu().numpy() for i in range(0, n, batch_size)])
        return p, {}
    per_head = head_probabilities(model, [t[m] for m in model.modalities], batch_size)
    if heads == "fused" or not model.aux:
        return per_head["fused"], per_head
    return sum(per_head.values()) / len(per_head), per_head


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="<name>.pt with <name>.json next to it")
    ap.add_argument("--heads", choices=("mean", "fused", "emg", "acc"), default="mean")
    ap.add_argument("--data-root", default=DEFAULT_ROOT, help="NinaPro input: folder with <DB>_400_100<suffix>/")
    ap.add_argument("--subject", type=int, default=None, help="NinaPro participant (default: the model's own)")
    ap.add_argument("--split", choices=("Test", "Train"), default="Test", help="Test = repetitions 2 and 5")
    ap.add_argument("--windows", default="", help="own data: .npz with emg/acc windows (optional y, rep)")
    ap.add_argument("--adabn", action="store_true", help="adapt BatchNorm statistics to the person first")
    ap.add_argument("--adapt-windows", default="", help="own data: unlabeled .npz windows for --adabn")
    ap.add_argument("--out", default="", help="optional .npz with probabilities and predictions")
    ap.add_argument("--csv", default="", help="optional CSV to which one summary row is appended")
    ap.add_argument("--device", default="auto", help="auto | cpu | cuda")
    args = ap.parse_args()

    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device)
    model, meta = load_model(args.model, device)
    needed = (args.heads,) if args.heads in ("emg", "acc") else tuple(model.modalities)
    if args.heads in ("emg", "acc") and args.heads not in model.modalities:
        raise SystemExit("this model has no %s input" % args.heads)

    y = rep = None
    if args.windows:
        z = np.load(args.windows)
        xs = {m: prepare(z[m], m, meta) for m in needed}
        y = z["y"].astype(np.int64) if "y" in z.files else None
        rep = z["rep"].astype(np.int64) if "rep" in z.files else None
        subject = None
    else:
        subject = args.subject or meta.get("subject")
        if subject is None:
            raise SystemExit("give --subject for a population checkpoint")
        p = lambda m, split: h5_path(args.data_root, meta["dataset"], meta["data_suffix"], m, split, subject)
        xs = {m: prepare(load_h5(p(m, args.split), m.upper()), m, meta) for m in needed}
        y = load_labels(p(needed[0], args.split)) - 1
        rep = load_reps(p(needed[0], args.split))

    if args.adabn:
        if args.windows:
            if not args.adapt_windows:
                raise SystemExit("--adabn with --windows needs --adapt-windows")
            za = np.load(args.adapt_windows)
            xa = [torch.from_numpy(prepare(za[m], m, meta)) for m in model.modalities]
        else:
            xa = [torch.from_numpy(prepare(load_h5(p(m, "Train"), m.upper()), m, meta)) for m in model.modalities]
        adapt_bn(model, xa)

    probs, per_head = predict(model, xs, args.heads, device)
    pred = probs.argmax(1)
    print("model %s (%s, %d classes, inputs %s), decision: %s%s"
          % (args.model, meta["dataset"], meta["n_classes"], "+".join(model.modalities), args.heads,
             ", AdaBN" if args.adabn else ""))
    print("windows: %d" % len(pred))
    row = {"model": args.model, "subject": subject, "heads": args.heads, "windows": len(pred)}
    if y is not None:
        row["accuracy"] = float(np.mean(pred == y))
        row["macro_f1"] = float(f1_score(y, pred, average="macro"))
        print("window accuracy:    %.2f %%" % (100 * row["accuracy"]))
        print("macro-F1:           %.2f %%" % (100 * row["macro_f1"]))
        if rep is not None:
            row["accuracy_vote"] = execution_vote(pred, y, rep)[0]
            print("execution accuracy: %.2f %%  (majority vote)" % (100 * row["accuracy_vote"]))
        for name, ph in per_head.items():
            row["accuracy_head_" + name] = float(np.mean(ph.argmax(1) == y))
            print("  head %-6s %.2f %%" % (name, 100 * row["accuracy_head_" + name]))
    if args.csv:
        new = not os.path.exists(args.csv)
        with open(args.csv, "a") as f:
            if new:
                f.write(",".join(row) + "\n")
            f.write(",".join(str(v) for v in row.values()) + "\n")
    if args.out:
        out = dict(probs=probs.astype(np.float32), pred=pred.astype(np.int16),
                   **{"probs_head_" + k: v.astype(np.float32) for k, v in per_head.items()})
        if y is not None:
            out["y"] = y.astype(np.int16)
        np.savez_compressed(args.out, **out)
        print("saved", args.out)


if __name__ == "__main__":
    main()
