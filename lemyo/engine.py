"""Training loop, prediction, embeddings and BatchNorm adaptation."""
import math
import time

import numpy as np
import torch
import torch.nn.functional as F

BN_TYPES = (torch.nn.BatchNorm1d, torch.nn.BatchNorm2d)


def setup_torch(seed, threads=None):
    if threads:
        torch.set_num_threads(threads)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = False
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def pin(t):
    return t.pin_memory() if torch.cuda.is_available() else t


def take(xs, idx, device):
    """Rows idx of each tensor (on the GPU or in pinned RAM), moved to the model's device."""
    return [x[idx.to(x.device)].to(device, non_blocking=True) for x in xs]


def load_compatible(model, state, verbose=True):
    """Loads the tensors of a checkpoint whose shape matches (e.g. skips 40-class heads in a 49-class model)."""
    own = model.state_dict()
    compat = {k: v for k, v in state.items() if k in own and own[k].shape == v.shape}
    skipped = [k for k in state if k not in compat]
    if skipped and verbose:
        print("      initialization: %d tensors not transferred (%s ...)" % (len(skipped), skipped[0]), flush=True)
    model.load_state_dict(compat, strict=False)
    return model


@torch.no_grad()
def predict_proba(model, xs, batch_size=256):
    """Class probabilities (averaged over the heads for the multimodal network), eval mode."""
    model.eval()
    device = next(model.parameters()).device
    out = [torch.softmax(model(*[x[i:i + batch_size].to(device, non_blocking=True) for x in xs]), dim=1)
           for i in range(0, xs[0].shape[0], batch_size)]
    return torch.cat(out) if out else torch.empty(0, device=device)


@torch.no_grad()
def head_probabilities(model, xs, batch_size=256):
    """Probabilities of each head of a multimodal network: {'fused': ..., 'emg': ..., 'acc': ...}."""
    model.eval()
    device = next(model.parameters()).device
    names = ("fused",) + (model.modalities if model.aux else ())
    out = {n: [] for n in names}
    for i in range(0, xs[0].shape[0], batch_size):
        heads, _ = model.head_logits(*[x[i:i + batch_size].to(device, non_blocking=True) for x in xs])
        for n, h in zip(names, heads):
            out[n].append(torch.softmax(h, dim=1).cpu().numpy())
    return {n: np.concatenate(v) for n, v in out.items()}


@torch.no_grad()
def embed(model, xs, batch_size=256):
    """128-d representation before the classifier (multimodal: ReLU of the fused embedding)."""
    model.eval()
    device = next(model.parameters()).device
    multimodal = hasattr(model, "fused")
    layer = model.fused if multimodal else model.stream
    grab = []
    h = layer.register_forward_hook(lambda mod, inp, out: grab.append((F.relu(out) if multimodal else out).cpu()))
    for i in range(0, xs[0].shape[0], batch_size):
        model(*[x[i:i + batch_size].to(device, non_blocking=True) for x in xs])
    h.remove()
    return torch.cat(grab).numpy() if grab else np.zeros((0, 1), np.float32)


@torch.no_grad()
def adapt_bn(model, xs, batch_size=256):
    """AdaBN: re-estimates the BatchNorm statistics on unlabeled windows (one cumulative pass)."""
    bns = [m for m in model.modules() if isinstance(m, BN_TYPES)]
    for m in bns:
        m.reset_running_stats()
        m.momentum = None
    device = next(model.parameters()).device
    model.train()
    for i in range(0, xs[0].shape[0], batch_size):
        model(*[x[i:i + batch_size].to(device, non_blocking=True) for x in xs])
    for m in bns:
        m.momentum = 0.01
    model.eval()


def fit(model, x_train, y_train, x_val, y_val, epochs, batch_size, schedule="cosine", lr=1e-3,
        kin=None, kd=None, mmd=None, init_state=None, verbose=False,
        patience=10, lr_patience=5, lr_factor=0.7, lr_min_delta=1e-4):
    """Trains with the sum of the cross-entropies of all heads (Eq. 2) plus the optional terms.

    x_*: lists of tensors, one per modality; y_*: 0-based class indices.
    schedule 'cosine' (paper): fixed epochs, cosine learning rate, final weights.
    schedule 'plateau' (supplementary Table S3): ReduceLROnPlateau and early stopping on the
        validation accuracy, as in Keras 2.10 (best weights restored only if early stopping fires).
    kin = (targets, mask, weight): kinematic regression on the windows with valid glove data (Eq. 4).
    kd = (teacher_log_probs, T, alpha[, mask]): distillation of every head (Eq. 8).
    mmd = (source_windows, target_windows, weight, source_labels): MK-MMD on the fused embedding
        with source classification (STDA-inspired comparison, supplementary Sec. F-C).
    """
    if init_state is not None:
        load_compatible(model, init_state)
    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=lr, eps=1e-7)
    feat_buf = []
    if mmd is not None:
        model.fused.register_forward_hook(lambda m, i, o: feat_buf.append(torch.relu(o)))
    dev = next(model.parameters()).device
    bn_frozen = [m for m in model.modules() if isinstance(m, BN_TYPES)] if getattr(model, "freeze_bn", False) else []
    n = y_train.shape[0]
    lr_best, lr_wait = -np.inf, 0
    es_best, es_wait, best_state = -np.inf, 0, None
    hist = {"train_loss": [], "train_acc": [], "val_acc": [], "lr": [], "best_epoch": 0, "early_stopped": False}
    t0 = time.perf_counter()
    has_val = y_val.shape[0] > 0
    epoch = 0
    for epoch in range(epochs):
        if schedule == "cosine":
            for g in opt.param_groups:
                g["lr"] = lr * 0.5 * (1 + math.cos(math.pi * epoch / epochs))
        model.train()
        for m in bn_frozen:
            m.eval()
        perm = torch.randperm(n, device=x_train[0].device)
        loss_sum = torch.zeros((), device=dev)
        hit_sum = torch.zeros((), device=dev)
        for i in range(0, n, batch_size):
            idx = perm[i:i + batch_size]
            yb = y_train[idx.to(y_train.device)].to(dev)
            out = model(*take(x_train, idx, dev))
            heads = list(out) if isinstance(out, tuple) else [out]
            kin_pred = heads.pop() if getattr(model, "n_kin", 0) else None
            loss = sum(F.cross_entropy(o, yb) for o in heads)
            if kin_pred is not None:
                targets, mask, w = kin
                kb = targets[idx.to(targets.device)].to(dev)
                mb = mask[idx.to(mask.device)].to(dev)
                if mb.any():
                    loss = loss + w * F.mse_loss(kin_pred[mb], kb[mb])
            if kd is not None:
                lt, T, alpha = kd[:3]
                kmask = kd[3][idx.to(kd[3].device)].to(dev) if len(kd) > 3 else None
                pt = torch.softmax(lt[idx.to(lt.device)].to(dev) / T, dim=1)
                for o in heads:
                    kl = F.kl_div(F.log_softmax(o / T, dim=1), pt, reduction="none").sum(1)
                    if kmask is not None:
                        kl = kl * kmask
                    loss = loss + alpha * T * T * kl.mean()
            if mmd is not None:
                src, tgt, wm, ysrc = mmd
                bs = idx.numel()
                si = torch.randint(0, src[0].shape[0], (bs,))
                ti = torch.randint(0, tgt[0].shape[0], (bs,))
                bns = [m for m in model.modules() if isinstance(m, BN_TYPES) and m.training]
                for m in bns:
                    m.eval()
                feat_buf.clear(); so = model(*take(src, si, dev)); fs = feat_buf[-1]
                feat_buf.clear(); model(*take(tgt, ti, dev)); ft = feat_buf[-1]
                for m in bns:
                    m.train()
                sh = list(so) if isinstance(so, tuple) else [so]
                if getattr(model, "n_kin", 0):
                    sh.pop()
                ys = ysrc[si].to(dev)
                loss = loss + sum(F.cross_entropy(o, ys) for o in sh)
                z = torch.cat([fs, ft])
                d2 = torch.cdist(z, z).pow(2)
                bw = d2.detach().sum() / (z.shape[0] ** 2 - z.shape[0])
                kmat = sum(torch.exp(-d2 / (bw * f)) for f in (0.25, 0.5, 1.0, 2.0, 4.0))
                n_s = fs.shape[0]
                loss = loss + wm * (kmat[:n_s, :n_s].mean() + kmat[n_s:, n_s:].mean() - 2 * kmat[:n_s, n_s:].mean())
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            loss_sum += loss.detach() * idx.numel()
            hit_sum += (heads[0].detach().argmax(1) == yb).sum()

        val_acc = ((predict_proba(model, x_val, 1024).argmax(1) == y_val.to(dev)).float().mean().item()
                   if has_val else float("nan"))
        hist["train_loss"].append(loss_sum.item() / n)
        hist["train_acc"].append(hit_sum.item() / n)
        hist["val_acc"].append(val_acc)
        hist["lr"].append(opt.param_groups[0]["lr"])
        if verbose:
            print("        epoch %3d  loss %.4f  train_acc %.4f  val_acc %.4f  lr %.2e  (%.1f s)"
                  % (epoch + 1, hist["train_loss"][-1], hist["train_acc"][-1], val_acc,
                     opt.param_groups[0]["lr"], time.perf_counter() - t0), flush=True)
        if schedule == "cosine" or not has_val:
            continue
        if val_acc > lr_best + lr_min_delta:
            lr_best, lr_wait = val_acc, 0
        else:
            lr_wait += 1
            if lr_wait >= lr_patience:
                for g in opt.param_groups:
                    g["lr"] *= lr_factor
                lr_wait = 0
        if best_state is None:
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        es_wait += 1
        if val_acc > es_best:
            es_best, es_wait = val_acc, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            hist["best_epoch"] = epoch + 1
        if es_wait >= patience and epoch > 0:
            model.load_state_dict(best_state)
            hist["early_stopped"] = True
            break
    return epoch + 1, time.perf_counter() - t0, hist


def execution_vote(pred, y, rep):
    """Execution-level accuracy: majority vote over the windows of each (gesture, repetition),
    ties resolved by the smallest class index (Eq. 11). Returns (accuracy, y_exec, pred_exec)."""
    seg = y.astype(np.int64) * 1000 + rep.astype(np.int64)
    segs = np.unique(seg)
    y_seg = np.array([y[seg == g][0] for g in segs])
    p_seg = np.array([np.bincount(pred[seg == g]).argmax() for g in segs])
    return float(np.mean(p_seg == y_seg)), y_seg, p_seg
