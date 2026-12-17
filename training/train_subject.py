"""Per-participant training, calibration and self-training, evaluated on the test repetitions.

Intra-subject (complete framework, Tables II-III):
    python training/train_subject.py --dataset DB7 --subjects all --pretrain-from models/population/DB7_pre.pt \
        --kin-target glove --distill glove --save-model models/DB7_intra --out results/DB7_intra.csv

Personalization of a new user with B = 1 labeled repetition and self-training (Tables IV-VI):
    python training/train_subject.py --dataset DB7 --subjects 1-4 --pretrain-from models/population/DB7_pre_fold0.pt \
        --train-reps 1 --self-train 2 --out results/DB7_B1_ST.csv

One CSV row per participant: window accuracy, macro-F1, execution-level (majority-vote) accuracy.
"""
import argparse
import csv
import gc
import json
import os
import random
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch
from sklearn.metrics import f1_score

from lemyo.data import (DEFAULT_ROOT, DEFAULT_SUFFIX, N_CLASSES, N_SUBJECTS, SEED, data_dir, harmonize,
                        load_h5, load_labels, load_reps, parse_subjects)
from lemyo.engine import (adapt_bn, embed, execution_vote, fit, head_probabilities, load_compatible,
                          pin, predict_proba, setup_torch)
from lemyo.model import build_model, glorot_init_

# Selective fine-tuning (supplementary Table S11): trainable parameter-name fragments of each encoder.
SELECTIVE = {
    #            sEMG encoder                                      ACC encoder
    "emb":       ((), ()),
    "last":      ((".conv3.", ".se."), (".conv6.", ".conv7.")),
    "last2":     ((".conv3.", ".se.", ".conv2.", ".bn2.", ".short."),
                  (".conv6.", ".conv7.", ".conv3.", ".conv4.", ".conv5.", ".bn5.", ".short.")),
    "first":     ((".conv1.",), (".block1.",)),
    "firstonly": ((".conv1.",), (".block1.",)),
}
HEADS = ("fc.", "aux_heads.")


def configure_calibration(model, mode):
    """Freezes the parts of a pre-trained model that the calibration mode does not adapt."""
    if mode == "head":                                   # linear probe
        for name, p in model.named_parameters():
            p.requires_grad = name.startswith(HEADS)
        model.freeze_bn = True
    elif mode == "fusion":                               # fusion module + heads
        for name, p in model.named_parameters():
            p.requires_grad = not name.startswith("streams.")
        model.freeze_bn = True
    elif mode in SELECTIVE:
        emg_keys, acc_keys = SELECTIVE[mode]
        bottom = mode in ("first", "firstonly")
        for name, p in model.named_parameters():
            if not name.startswith("streams."):
                p.requires_grad = True if mode != "firstonly" else name.startswith(HEADS)
            elif ".head." in name:                       # embedding bridges
                p.requires_grad = not bottom
            elif name.startswith("streams.emg."):
                p.requires_grad = any(k in name for k in emg_keys)
            elif name.startswith("streams.acc."):
                p.requires_grad = any(k in name for k in acc_keys)
            else:
                p.requires_grad = False
        model.freeze_bn = True
    elif mode == "bn":                                   # BatchNorm affine parameters + heads
        bn_ids = {id(p) for mod in model.modules()
                  if isinstance(mod, torch.nn.modules.batchnorm._BatchNorm) for p in mod.parameters()}
        for name, p in model.named_parameters():
            p.requires_grad = id(p) in bn_ids or name.startswith(HEADS)
    n_tr = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_all = sum(p.numel() for p in model.parameters())
    if mode not in ("full", "none", "proto", "lda"):
        print("      calibration '%s': %.1f %% of the parameters trained" % (mode, 100 * n_tr / n_all), flush=True)


def frozen_classifier(mode, e_tr, y_tr, e_te, n_classes):
    """Prototypes (Euclidean distance to class means) or shrinkage LDA on frozen embeddings."""
    classes = np.unique(y_tr)
    if mode == "proto":
        mu = np.stack([e_tr[y_tr == c].mean(0) for c in classes])
        d2 = ((e_te[:, None, :] - mu[None]) ** 2).sum(-1)
        logit = -d2 / max(d2.mean(), 1e-6)
    else:
        from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
        lda = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto").fit(e_tr, y_tr)
        logit = np.log(np.clip(lda.predict_proba(e_te), 1e-12, None))
    probs = np.full((e_te.shape[0], n_classes), -1e9, np.float32)
    probs[:, classes] = logit
    probs = np.exp(probs - probs.max(1, keepdims=True))
    return probs / probs.sum(1, keepdims=True)


def run_subject(args, subject, device):
    n_classes = N_CLASSES[args.dataset]
    mods = tuple(m for m in args.modalities.split(",") if m)
    base = data_dir(args.data_root, args.dataset, args.data_suffix)

    def path(m, split):
        return os.path.join(base, "%s%s" % (m.upper(), split), "s%d.h5" % subject)

    y_train_all = load_labels(path(mods[0], "Train"))
    y_test = load_labels(path(mods[0], "Test"))
    reps = load_reps(path(mods[0], "Train"))
    rep_test = load_reps(path(mods[0], "Test"))
    true_label = y_test - 1

    # labeled calibration windows (--train-reps), validation split, unlabeled windows (self-training)
    idx = np.arange(len(y_train_all))
    if args.train_reps:
        idx = idx[np.isin(reps, [int(r) for r in args.train_reps.split(",")])]
    if args.val_frac > 0:
        from sklearn.model_selection import train_test_split
        tr_idx, va_idx = train_test_split(idx, test_size=args.val_frac, random_state=SEED, stratify=y_train_all[idx])
    else:
        tr_idx, va_idx = idx, idx[:0]
    ul_idx = None
    if args.self_train or args.adabn:
        ul_idx = np.setdiff1d(np.arange(len(y_train_all)), idx)
        if args.st_reps:
            ul_idx = ul_idx[np.isin(reps[ul_idx], [int(r) for r in args.st_reps.split(",")])]
    rest_idx = np.setdiff1d(np.arange(len(y_train_all)), idx) if args.eval_per_rep else None

    def to_device(a):
        t = torch.from_numpy(np.ascontiguousarray(a))
        if device.type == "cuda" and args.data_device != "cpu":
            try:
                return t.to(device)
            except torch.OutOfMemoryError:
                torch.cuda.empty_cache()
                print("      GPU full: data kept in RAM", flush=True)
        return t.pin_memory() if device.type == "cuda" else t

    Y_tr = to_device(y_train_all[tr_idx] - 1)
    Y_va = to_device(y_train_all[va_idx] - 1)

    data, channels, data_ul, data_rest, valid_masks = {}, {}, {}, {}, {}
    demean = tuple(m for m in args.demean.split(",") if m)
    privileged = tuple(dict.fromkeys(m for m in (args.kin_target, args.distill) if m and m not in mods))
    kin_full = kin_mask = None
    for m in mods + privileged:
        full = load_h5(path(m, "Train"), m.upper())
        te = load_h5(path(m, "Test"), m.upper())
        if args.harmonize and m in ("emg", "acc"):
            full, te = harmonize(full, m), harmonize(te, m)
        if m not in ("emg", "acc"):
            # gyroscope, magnetometer, CyberGlove: per-channel z-score with training-window statistics
            # (NaN = glove not recorded, e.g. DB2 exercise D: ignored and masked)
            mu = np.nanmean(full[tr_idx], axis=(0, 1), keepdims=True)
            sd = np.nanstd(full[tr_idx], axis=(0, 1), keepdims=True) + 1e-6
            full, te = (full - mu) / sd, (te - mu) / sd
            if m == args.kin_target:
                kin_full = np.nanmean(full, axis=1).astype(np.float32)      # mean finger posture
                kin_mask = np.isfinite(kin_full).all(axis=1)
                kin_full[~kin_mask] = 0.0
            valid_masks[m] = np.isfinite(full).all(axis=(1, 2))[tr_idx]
            full, te = np.nan_to_num(full, nan=0.0), np.nan_to_num(te, nan=0.0)
        if m in demean:                                  # mean-centered windows (MC-ACC)
            full = full - full.mean(axis=1, keepdims=True)
            te = te - te.mean(axis=1, keepdims=True)
        channels[m] = full.shape[2]
        data[m] = (to_device(full[tr_idx]), to_device(full[va_idx]), to_device(te))
        if ul_idx is not None and m in mods:
            data_ul[m] = to_device(full[ul_idx])
        if rest_idx is not None and m in mods:
            data_rest[m] = to_device(full[rest_idx])
        del full, te
        gc.collect()

    def split(*ms):
        return [[data[m][i] for m in ms] for i in range(3)]

    mmd_pack = None
    if args.mmd > 0:
        rng = np.random.RandomState(subject)
        src, ysrc = {m: [] for m in mods}, []
        for s in parse_subjects(args.mmd_subjects, N_SUBJECTS[args.dataset]):
            ys = load_labels(os.path.join(base, "%sTrain" % mods[0].upper(), "s%d.h5" % s))
            sel = np.sort(rng.choice(len(ys), min(args.mmd_n, len(ys)), replace=False))
            ysrc.append(ys[sel] - 1)
            for m in mods:
                src[m].append(load_h5(os.path.join(base, "%sTrain" % m.upper(), "s%d.h5" % s), m.upper())[sel])
        src_t = [pin(torch.from_numpy(np.concatenate(src[m]))) for m in mods]
        mmd_pack = (src_t, [data_ul[m] for m in mods], args.mmd, torch.from_numpy(np.concatenate(ysrc)))

    pretrained = torch.load(args.pretrain_from, map_location=device) if args.pretrain_from else None
    saved, models = {}, {}

    def new_model(ms, n_kin=0):
        return glorot_init_(build_model(n_classes, ms, channels, aux=not args.no_aux, n_kin=n_kin)).to(device)

    def train_eval(model, ms, kin=None, kd=None, tr=None, y_tr=None):
        first = tr is None
        tr0, va, te = split(*ms)
        tr = tr0 if tr is None else tr
        y_tr = Y_tr if y_tr is None else y_tr
        models["final"] = model
        epochs, init = args.epochs, pretrained
        if pretrained is not None and (args.calib_mode != "full" or args.adabn):
            load_compatible(model, pretrained, verbose=False)
            init = None
            if args.adabn and ul_idx is not None:        # BN statistics on all unlabeled training windows
                adapt_bn(model, [torch.cat([data[m][0].cpu(), data_ul[m].cpu()]) for m in ms])
            configure_calibration(model, args.calib_mode)
            if args.calib_mode in ("none", "proto", "lda") and first:
                epochs = 0                               # no gradient updates (zero-shot / frozen classifiers)
        n_ep, secs, hist = fit(model, tr, y_tr, va, Y_va, epochs, args.batch_size, schedule=args.schedule,
                               lr=args.lr, kin=kin, kd=kd, mmd=mmd_pack, init_state=init, verbose=args.verbose)
        probs = predict_proba(model, te).cpu().numpy()
        if args.calib_mode in ("proto", "lda"):
            probs = frozen_classifier(args.calib_mode, embed(model, tr), y_tr.cpu().numpy(), embed(model, te), n_classes)
        saved["probs"] = probs.astype(np.float16)
        if getattr(model, "aux", False):
            for name, ph in head_probabilities(model, te).items():
                saved["probs_head_" + name] = ph.astype(np.float16)
                print("      head %-6s %.2f %%" % (name, 100 * np.mean(ph.argmax(1) == true_label)))
        for k, v in hist.items():
            saved["history_" + k] = np.asarray(v)
        return probs, n_ep, secs

    kin = kd = None
    if args.kin_target:
        kin = (to_device(kin_full[tr_idx]), to_device(kin_mask[tr_idx]), args.kin_weight)
        print("      kinematic regression: %d channels, %.1f %% of the windows with glove"
              % (kin_full.shape[1], 100 * kin_mask[tr_idx].mean()), flush=True)
    if args.distill:
        # teacher with the CyberGlove as an extra input, trained on the windows with valid glove data,
        # then frozen; the student (sEMG + ACC) never sees the glove
        tmods = list(mods) + [args.distill]
        teacher = new_model(tmods)
        t_tr, t_va, t_te = split(*tmods)
        valid = torch.from_numpy(valid_masks[args.distill])
        kmask, y_t = None, Y_tr
        if not bool(valid.all()):
            sel = torch.nonzero(valid).flatten()
            t_tr, y_t, kmask = [x[sel] for x in t_tr], Y_tr[sel.to(Y_tr.device)], valid.float()
        fit(teacher, t_tr, y_t, t_va, Y_va, args.epochs, args.batch_size, schedule=args.schedule)
        lt = torch.log(predict_proba(teacher, split(*tmods)[0], 1024).clamp_min(1e-12))
        pt = predict_proba(teacher, t_te).cpu().numpy()
        saved["probs_teacher"] = pt.astype(np.float16)
        print("      teacher (%s): test %.2f %%" % ("+".join(tmods), 100 * np.mean(pt.argmax(1) == true_label)), flush=True)
        kd = (lt, args.kd_T, args.kd_alpha) + ((kmask,) if kmask is not None else ())
        del teacher
        torch.cuda.empty_cache()

    probs, n_ep, secs = train_eval(new_model(mods, kin_full.shape[1] if args.kin_target else 0), list(mods), kin=kin, kd=kd)

    # confidence-based self-training (Eq. 10): pseudo-labels regenerated each round, model re-initialized
    prev_lab = None
    if args.self_train and args.st_consistency:
        prev_lab = predict_proba(models["final"], [data_ul[m] for m in mods], 1024).max(1)[1].cpu()
    for rnd in range(args.self_train):
        ul = [data_ul[m] for m in mods]
        conf, lab = predict_proba(models["final"], ul, 1024).max(1)
        keep = conf.cpu() >= args.st_thresh
        if args.st_consistency and prev_lab is not None:
            keep = keep & (lab.cpu() == prev_lab)
        prev_lab = lab.cpu().clone()
        sel = torch.nonzero(keep).flatten()
        if args.st_balance and len(sel):                 # oversample pseudo-labels to the largest class
            ls = lab.cpu()[sel]
            cnt = torch.bincount(ls)
            g = torch.Generator().manual_seed(rnd)
            sel = torch.cat([sel[ls == c][torch.randint(0, int(cnt[c]), (int(cnt.max()),), generator=g)]
                             for c in range(len(cnt)) if cnt[c] > 0])
        y_ul = y_train_all[ul_idx] - 1
        print("      self-training round %d: %.1f %% of the unlabeled windows selected, %.2f %% correct"
              % (rnd + 1, 100 * len(sel) / len(conf), 100 * np.mean(lab.cpu().numpy()[sel.numpy()] == y_ul[sel.numpy()])),
              flush=True)
        tr_st = [torch.cat([data[m][0].cpu(), data_ul[m][sel.to(data_ul[m].device)].cpu()]) for m in mods]
        y_st = torch.cat([Y_tr.cpu(), lab.cpu()[sel]]).to(Y_tr.device)
        probs, n_ep, secs = train_eval(new_model(mods), list(mods), tr=tr_st, y_tr=y_st)
        print("      self-training round %d: test %.2f %%" % (rnd + 1, 100 * np.mean(probs.argmax(1) == true_label)), flush=True)

    pred = probs.argmax(1)
    accuracy = float(np.mean(pred == true_label))
    macro_f1 = float(f1_score(true_label, pred, average="macro"))
    accuracy_vote, y_seg, p_seg = execution_vote(pred, true_label, rep_test)
    f1_vote = float(f1_score(y_seg, p_seg, average="macro"))

    if args.eval_per_rep:
        # accuracy on each repetition not used for calibration (temporal variability; DB6 sessions)
        rows = []

        def per_rep(pr, y, r):
            for rr in np.unique(r):
                s = r == rr
                rows.append((subject, int(rr), int(s.sum()), float(np.mean(pr[s] == y[s])),
                             execution_vote(pr[s], y[s], r[s])[0]))
        per_rep(pred, true_label, rep_test)
        if len(rest_idx):
            pr_rest = predict_proba(models["final"], [data_rest[m] for m in mods], 1024).cpu().numpy().argmax(1)
            per_rep(pr_rest, y_train_all[rest_idx] - 1, reps[rest_idx])
        pr_path = os.path.splitext(args.out)[0] + "_perrep.csv"
        new = not os.path.exists(pr_path)
        with open(pr_path, "a", newline="") as f:
            w = csv.writer(f)
            if new:
                w.writerow(["subject", "rep", "windows", "accuracy", "accuracy_vote"])
            w.writerows(sorted(rows, key=lambda x: x[1]))

    if args.save_preds:
        os.makedirs(args.save_preds, exist_ok=True)
        np.savez_compressed(os.path.join(args.save_preds, "s%d.npz" % subject), y_test=true_label.astype(np.int16),
                            rep_test=rep_test.astype(np.int16), **saved)
    if args.save_model:
        os.makedirs(args.save_model, exist_ok=True)
        torch.save(models["final"].state_dict(), os.path.join(args.save_model, "s%d.pt" % subject))
        meta = dict(dataset=args.dataset, subject=subject, n_classes=int(n_classes), modalities=list(mods),
                    channels={m: int(channels[m]) for m in mods}, aux=not args.no_aux,
                    data_suffix=args.data_suffix, demean=args.demean, harmonize=args.harmonize)
        with open(os.path.join(args.save_model, "s%d.json" % subject), "w") as f:
            json.dump(meta, f, indent=1)

    del data, data_ul, data_rest, Y_tr, Y_va
    gc.collect()
    torch.cuda.empty_cache()
    return accuracy, macro_f1, n_ep, secs, accuracy_vote, f1_vote


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_argument_group("data")
    g.add_argument("--data-root", default=DEFAULT_ROOT, help="folder with the preprocessed <DB>_400_100<suffix>/")
    g.add_argument("--dataset", choices=sorted(N_CLASSES), default="DB7")
    g.add_argument("--data-suffix", default=DEFAULT_SUFFIX)
    g.add_argument("--subjects", default="all", help="'all', '1-4' or '1,5,9'")
    g.add_argument("--modalities", default="emg,acc",
                   help="network inputs: emg,acc (default); emg = sEMG-only model; also gyro, mag, glove")
    g.add_argument("--demean", default="", help="modalities whose window mean is removed, e.g. acc (MC-ACC)")
    g.add_argument("--harmonize", action="store_true", help="DB2/DB3 electrodes in the DB7 order")
    g = ap.add_argument_group("model and training")
    g.add_argument("--no-aux", action="store_true", help="fused head only (ablation: no auxiliary heads/averaging)")
    g.add_argument("--epochs", type=int, default=40)
    g.add_argument("--batch-size", type=int, default=64)
    g.add_argument("--lr", type=float, default=1e-3)
    g.add_argument("--schedule", choices=("cosine", "plateau"), default="cosine",
                   help="plateau = early-stopping protocol of Table S3 (use with --val-frac 0.2 --epochs 100)")
    g.add_argument("--val-frac", type=float, default=0.0, help="random validation fraction of the labeled windows")
    g.add_argument("--seed", type=int, default=SEED)
    g = ap.add_argument_group("privileged kinematic supervision (training only)")
    g.add_argument("--kin-target", default="", help="glove: kinematic regression")
    g.add_argument("--kin-weight", type=float, default=1.0)
    g.add_argument("--distill", default="", help="glove: distillation from a teacher with the glove as input")
    g.add_argument("--kd-T", type=float, default=2.0)
    g.add_argument("--kd-alpha", type=float, default=1.0)
    g = ap.add_argument_group("personalization")
    g.add_argument("--pretrain-from", default="", help="population checkpoint (training/pretrain_population.py)")
    g.add_argument("--train-reps", default="", help="labeled repetitions: 1 (B=1), 1,3 (B=2), 1,3,4 (B=3); default all")
    g.add_argument("--calib-mode", default="full",
                   choices=("full", "none", "head", "bn", "fusion", "emb", "last", "last2", "first", "firstonly",
                            "proto", "lda"),
                   help="full fine-tuning (default); none = zero-shot; head = linear probe; bn; fusion; emb, last, "
                        "last2 = top-down selective; first, firstonly = bottom-up; proto, lda = frozen embeddings")
    g.add_argument("--adabn", action="store_true", help="re-estimate BatchNorm statistics on unlabeled windows")
    g.add_argument("--self-train", type=int, default=0, help="self-training rounds (paper: 2)")
    g.add_argument("--st-thresh", type=float, default=0.9, help="confidence threshold tau")
    g.add_argument("--st-reps", default="", help="unlabeled repetitions (default: the training ones not labeled)")
    g.add_argument("--st-consistency", action="store_true", help="STDA-inspired: same pseudo-label in consecutive rounds")
    g.add_argument("--st-balance", action="store_true", help="STDA-inspired: class-balanced oversampling")
    g.add_argument("--mmd", type=float, default=0.0, help="MK-MMD weight (STDA-inspired comparison)")
    g.add_argument("--mmd-subjects", default="", help="source participants for MK-MMD, e.g. 5-20")
    g.add_argument("--mmd-n", type=int, default=1500, help="source windows per participant for MK-MMD")
    g = ap.add_argument_group("output")
    g.add_argument("--out", required=True, help="results CSV (one row per participant)")
    g.add_argument("--resume", action="store_true", help="skip participants already in the CSV")
    g.add_argument("--eval-per-rep", action="store_true", help="also <out>_perrep.csv: accuracy per repetition")
    g.add_argument("--save-preds", default="", help="folder for the test probabilities (s<N>.npz)")
    g.add_argument("--save-model", default="", help="folder for the final model (s<N>.pt + s<N>.json)")
    g.add_argument("--data-device", choices=("auto", "cpu"), default="auto", help="cpu: keep the data in RAM")
    g.add_argument("--threads", type=int, default=4)
    g.add_argument("--verbose", action="store_true")
    args = ap.parse_args()

    random.seed(args.seed)
    device = setup_torch(args.seed, args.threads)
    subjects = parse_subjects(args.subjects, N_SUBJECTS[args.dataset])
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    print("%s, participants %s, modalities %s, device %s -> %s"
          % (args.dataset, args.subjects, args.modalities, device, args.out), flush=True)

    accs, done = [], set()
    if args.resume and os.path.exists(args.out):
        with open(args.out, newline="") as fh:
            for row in csv.DictReader(fh):
                if int(row["subject"]) in subjects:
                    done.add(int(row["subject"]))
                    accs.append(float(row["accuracy"]))
    todo = [s for s in subjects if s not in done]
    append = args.resume and os.path.exists(args.out)
    t_start = time.perf_counter()
    with open(args.out, "a" if append else "w", newline="") as fh:
        writer = csv.writer(fh)
        if not append:
            writer.writerow(["subject", "accuracy", "macro_f1", "epochs", "seconds", "accuracy_vote", "macro_f1_vote"])
        for k, s in enumerate(todo, 1):
            print("\n[%d/%d] participant %d" % (k, len(todo), s), flush=True)
            a, f1, n_ep, secs, av, fv = run_subject(args, s, device)
            accs.append(a)
            print("      window accuracy %.2f %%   macro-F1 %.2f %%   execution accuracy %.2f %%   (%.1f min)"
                  % (100 * a, 100 * f1, 100 * av, secs / 60), flush=True)
            writer.writerow([s, "%.6f" % a, "%.6f" % f1, n_ep, "%.1f" % secs, "%.6f" % av, "%.6f" % fv])
            fh.flush()
    accs = np.array(accs)
    print("\n%d participants: window accuracy %.2f +/- %.2f %%  (%.1f min)"
          % (len(accs), 100 * accs.mean(), 100 * accs.std(ddof=1) if len(accs) > 1 else 0.0,
             (time.perf_counter() - t_start) / 60))


if __name__ == "__main__":
    main()
