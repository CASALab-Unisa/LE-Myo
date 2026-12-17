"""Multimodal recognition network (paper Fig. 1, Sec. III-C and supplementary Sec. B-C).

Input windows: sEMG (B, 400, 12) and ACC (B, 400, 36). Each modality has a convolutional encoder
and an embedding bridge producing a 128-d embedding; the embeddings are fused by multi-head
self-attention and gated attention. Three linear heads (fused, sEMG, ACC) are trained jointly and,
at inference, their class probabilities are averaged (Eq. 3).
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

EMG_BRANCHES = [(20, 3, 7), (16, 4, 6), (12, 5, 5), (8, 6, 4)]   # (k1, k2, pooling p)
D_MODEL = 128
DEFAULT_CHANNELS = {"emg": 12, "acc": 36, "gyro": 36, "mag": 36}


def bn(c):
    return nn.BatchNorm2d(c, eps=1e-3, momentum=0.01)


class ConvBNReLU(nn.Sequential):
    def __init__(self, cin, cout, kernel, stride=1, padding=0):
        super().__init__(nn.Conv2d(cin, cout, kernel, stride, padding), bn(cout), nn.ReLU())


class SEBlock(nn.Module):
    """Squeeze-and-excitation, reduction ratio 8."""

    def __init__(self, c, r=8):
        super().__init__()
        self.fc1 = nn.Linear(c, max(c // r, 1))
        self.fc2 = nn.Linear(max(c // r, 1), c)

    def forward(self, x):
        s = torch.sigmoid(self.fc2(F.relu(self.fc1(x.mean(dim=(2, 3))))))
        return x * s[:, :, None, None]


class GatedAttention(nn.Module):
    """G(v) = v * sigmoid(W v + b)."""

    def __init__(self, d):
        super().__init__()
        self.fc = nn.Linear(d, d)

    def forward(self, x):
        return x * torch.sigmoid(self.fc(x))


def crop_time(x, target):
    """Symmetric cropping along the time axis (dim 2)."""
    top = (x.shape[2] - target) // 2
    return x[:, :, top:top + target] if x.shape[2] > target else x


class EmbeddingBridge(nn.Module):
    """Dense(192, SELU) -> AlphaDropout(0.1) -> gated attention -> Dense(128, SELU)."""

    def __init__(self, din, mid=192, dout=D_MODEL):
        super().__init__()
        self.fc1 = nn.Linear(din, mid)
        self.drop = nn.AlphaDropout(0.1)
        self.gate = GatedAttention(mid)
        self.fc2 = nn.Linear(mid, dout)

    def forward(self, x):
        return F.selu(self.fc2(self.gate(self.drop(F.selu(self.fc1(x))))))


class EMGBranch(nn.Module):
    def __init__(self, k1, k2, pool):
        super().__init__()
        self.conv1 = ConvBNReLU(1, 32, (k1, 1), padding="same")
        self.pool1 = nn.MaxPool2d((20, 1), (20, 1), ceil_mode=True)
        self.short = nn.Sequential(nn.Conv2d(32, 64, 1), bn(64))
        self.conv2 = nn.Conv2d(32, 64, (k2, 1), padding="same")
        self.bn2 = bn(64)
        self.pool2 = nn.MaxPool2d((pool, 1), (pool, 1), ceil_mode=True)
        self.conv3 = ConvBNReLU(64, 64, (1, 12))
        self.se = SEBlock(64)

    def forward(self, x):
        b = self.pool1(self.conv1(x))
        b = F.relu(F.relu(self.bn2(self.conv2(b))) + self.short(b))
        return self.se(self.conv3(self.pool2(b))).flatten(1)


class EMGEncoder(nn.Module):
    """Four multi-scale branches (temporal lengths 400 -> 20 -> 3, 4, 4, 5), 1024 features."""

    def __init__(self):
        super().__init__()
        self.branches = nn.ModuleList(EMGBranch(k1, k2, p) for k1, k2, p in EMG_BRANCHES)
        self.head = EmbeddingBridge(sum(64 * math.ceil(20 / p) for _, _, p in EMG_BRANCHES))

    def forward(self, x):                       # (B, 400, 12)
        x = x.unsqueeze(1)
        return self.head(torch.cat([b(x) for b in self.branches], dim=1))


class ACCEncoder(nn.Module):
    """Temporal, intra-sensor (1x3, stride 3) and inter-sensor convolutions, 256 features.

    Also used for gyroscope, magnetometer and CyberGlove: channels that are not a multiple of 3
    are zero-padded on the right, because the stride-3 convolution groups them three by three.
    """

    def __init__(self, channels=36):
        super().__init__()
        self.groups = -(-channels // 3)
        self.pad = 3 * self.groups - channels
        self.block1 = nn.Sequential(
            ConvBNReLU(1, 8, (5, 1), (2, 1)), nn.AvgPool2d((2, 1), (2, 1)),
            ConvBNReLU(8, 16, (5, 1), (2, 1)), nn.AvgPool2d((2, 1), (2, 1)))
        self.conv3 = ConvBNReLU(16, 24, (3, 1))
        self.conv4 = ConvBNReLU(24, 32, (3, 1))
        self.conv5 = nn.Conv2d(32, 32, (1, 3), (1, 3))
        self.bn5 = bn(32)
        self.short = nn.Sequential(nn.Conv2d(16, 32, 1, (1, 3)), bn(32))
        self.conv6 = ConvBNReLU(32, 32, (5, 1))
        self.pool3 = nn.AvgPool2d((2, 1), (2, 1))
        self.conv7 = ConvBNReLU(32, 32, (1, self.groups))
        self.head = EmbeddingBridge(32 * 8)

    def forward(self, x):                       # (B, 400, C)
        if self.pad:
            x = F.pad(x, (0, self.pad))
        x = self.block1(x.unsqueeze(1))                         # (B, 16, 24, C)
        y = self.bn5(self.conv5(self.conv4(self.conv3(x))))     # (B, 32, 20, C/3)
        x = self.conv6(F.relu(y + crop_time(self.short(x), y.shape[2])))
        return self.head(self.conv7(self.pool3(x)).flatten(1))


def make_encoder(modality, channels):
    return EMGEncoder() if modality == "emg" else ACCEncoder(channels)


class SingleModalityNet(nn.Module):
    """One encoder and one linear classifier (e.g. the sEMG-only model)."""

    def __init__(self, num_classes, modality, channels):
        super().__init__()
        self.modalities = (modality,)
        self.aux = False
        self.stream = make_encoder(modality, channels)
        self.fc = nn.Linear(D_MODEL, num_classes)

    def forward(self, x):
        return self.fc(self.stream(x))          # logits


class MultimodalNet(nn.Module):
    """Modality-specific encoders, self-attention + gated fusion, jointly trained heads.

    aux=True: one auxiliary head per modality; in eval mode the output is the log of the averaged
    class probabilities of all heads (Eq. 3). aux=False: fused head only (ablation).
    n_kin > 0: kinematic regression head on the fused features, returned only in training mode
    (privileged supervision, Eq. 4).
    """

    def __init__(self, num_classes, modalities=("emg", "acc"), channels=None, aux=True, n_kin=0):
        super().__init__()
        channels = {**DEFAULT_CHANNELS, **(channels or {})}
        self.modalities = tuple(modalities)
        self.aux = aux
        self.n_kin = n_kin
        n = len(self.modalities)
        self.streams = nn.ModuleDict({m: make_encoder(m, channels[m]) for m in self.modalities})
        self.mha = nn.MultiheadAttention(D_MODEL, 4, batch_first=True)
        self.gate = GatedAttention(D_MODEL * n)
        self.fused = nn.Linear(D_MODEL * n, D_MODEL)
        self.fc = nn.Linear(D_MODEL, num_classes)
        if aux:
            self.aux_heads = nn.ModuleDict({m: nn.Linear(D_MODEL, num_classes) for m in self.modalities})
        if n_kin:
            self.kin_head = nn.Sequential(nn.Linear(D_MODEL * n, D_MODEL), nn.ReLU(), nn.Linear(D_MODEL, n_kin))

    def head_logits(self, *xs):
        """(fused, <modality 1>, <modality 2>, ...) logits and the fused features r_f."""
        emb = [self.streams[m](x) for m, x in zip(self.modalities, xs)]
        t = torch.stack(emb, dim=1)
        r = self.gate(self.mha(t, t, t, need_weights=False)[0].flatten(1))
        logits = (self.fc(F.relu(self.fused(r))),)
        if self.aux:
            logits += tuple(self.aux_heads[m](e) for m, e in zip(self.modalities, emb))
        return logits, r

    def forward(self, *xs):
        heads, r = self.head_logits(*xs)
        if self.training:
            kin = (self.kin_head(r),) if self.n_kin else ()
            return heads + kin if (self.aux or kin) else heads[0]
        if not self.aux:
            return heads[0]
        p = sum(torch.softmax(h, dim=1) for h in heads) / len(heads)
        return torch.log(p.clamp_min(1e-12))

    def single_head(self, modality, x):
        """Logits of the auxiliary head of one modality: needs only that sensor."""
        return self.aux_heads[modality](self.streams[modality](x))


def build_model(num_classes, modalities=("emg", "acc"), channels=None, aux=True, n_kin=0):
    modalities = tuple(modalities)
    if len(modalities) == 1 and not n_kin:
        m = modalities[0]
        return SingleModalityNet(num_classes, m, {**DEFAULT_CHANNELS, **(channels or {})}[m])
    return MultimodalNet(num_classes, modalities, channels, aux, n_kin)


def glorot_init_(model):
    """Glorot-uniform weights and zero biases (convolutions, dense layers, attention projections)."""
    for m in model.modules():
        if isinstance(m, (nn.Conv2d, nn.Linear)):
            nn.init.xavier_uniform_(m.weight)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.MultiheadAttention):
            d, h, k = m.embed_dim, m.num_heads, m.head_dim
            for i in range(3):
                lim = math.sqrt(6.0 / (d * h + k * d))
                nn.init.uniform_(m.in_proj_weight.data[i * d:(i + 1) * d], -lim, lim)
            nn.init.zeros_(m.in_proj_bias)
            lim = math.sqrt(6.0 / (k * h + d * h))
            nn.init.uniform_(m.out_proj.weight, -lim, lim)
            nn.init.zeros_(m.out_proj.bias)
    return model


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
