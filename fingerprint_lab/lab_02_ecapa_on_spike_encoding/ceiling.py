"""ceiling.py — ECAPA-TDNN trained directly on precomputed input frames, no SNN.

Copied from lab_02_ceiling @ 7f4fab2 and extended with the spk:<encoding> input kind (this lab's
features.py: 4-bit packed spike counts per 10 ms of the 80 input neurons). Recipe unchanged.

  python ceiling.py --input zca80 --train "<dir>/vox2_s*__meta.json" --eval "<dir>/vox1_s*__meta.json" \
      --out <dir> [--resume <dir>]
  python ceiling.py --input mel80 ...          # control: the same recipe on log-mel
  python ceiling.py --input spk:gamma40 ...    # spike counts of one encoding (key <encoding> in the shards)
  python ceiling.py --input zca80 ... --smoke  # 2 epochs of 300 steps on the full training set, full eval

Inputs (10 ms frames, 80 channels):
  zca80  the SNN's input drive rebuilt from the stored z (features.zca80: per band sust ON, onset ON,
         sust OFF, onset OFF), standardised per channel with fixed training statistics.
  mel80  ECAPA recipe log-mel with its per-crop mean normalisation.
  spk:<enc>  80 spike counts per 10 ms (unpacked from 4 bits), standardised per channel with fixed
         training statistics (as zca80).
Both: SpecAugment (one time mask 0-10 frames, one channel mask 0-8 channels) during training.
Model / recipe (training/be_ann_w_fingerprints/ecapa_baseline.ipynb = TaoRuijie ECAPA-TDNN): C 512,
192-d, AAM-softmax m 0.2 s 30, Adam lr 1e-3 x 0.97 per epoch, wd 2e-5, 2 s random crops.
Train rows: zca80 every row of the shards (clean + augmented copies); mel80 the rows that have mel.
Eval: every clip of the eval shards (clean), whole clip, scored with lab_02 ann_backend.verify
(all-pairs cosine, same-session pairs excluded, histogram EER) -> directly comparable to the SNN.
Checkpoint <out>/ckpt_<input>.pt after every epoch; --resume <dir> continues from <dir>/ckpt_<input>.pt.
--frames: where the frame arrays are read from during training. mmap = in place (random 2 s crops from
a Kaggle dataset mount are far too slow: >5 s per step, smoke v68); local = copied once to --stage-dir
(sequential read), memmapped there, deleted at the end; falls back to ram when the disk is short;
ram = read whole into memory.
"""
import argparse
import glob
import json
import math
import os
import queue
import shutil
import sys
import threading
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
CROP = 200                                   # frames = 2 s
ZQ, MQ, M0, Z_CLIP = 40.0, 0.15, -14.0, 3.0  # = features.py


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)

# ═══════════════════════════════ ECAPA-TDNN (TaoRuijie, as ecapa_baseline.ipynb) ═══════════════════════════════

class SEModule(nn.Module):
    def __init__(self, channels, bottleneck=128):
        super().__init__()
        self.se = nn.Sequential(nn.AdaptiveAvgPool1d(1), nn.Conv1d(channels, bottleneck, 1), nn.ReLU(),
                                nn.Conv1d(bottleneck, channels, 1), nn.Sigmoid())

    def forward(self, x):
        return x * self.se(x)


class Bottle2neck(nn.Module):
    def __init__(self, inplanes, planes, kernel_size, dilation, scale=8):
        super().__init__()
        width = int(math.floor(planes / scale))
        self.conv1, self.bn1 = nn.Conv1d(inplanes, width * scale, 1), nn.BatchNorm1d(width * scale)
        self.nums = scale - 1
        pad = math.floor(kernel_size / 2) * dilation
        self.convs = nn.ModuleList([nn.Conv1d(width, width, kernel_size, dilation=dilation, padding=pad)
                                    for _ in range(self.nums)])
        self.bns = nn.ModuleList([nn.BatchNorm1d(width) for _ in range(self.nums)])
        self.conv3, self.bn3 = nn.Conv1d(width * scale, planes, 1), nn.BatchNorm1d(planes)
        self.relu, self.width, self.se = nn.ReLU(), width, SEModule(planes)

    def forward(self, x):
        out = self.bn1(self.relu(self.conv1(x)))
        spx = torch.split(out, self.width, 1)
        for i in range(self.nums):
            sp = spx[i] if i == 0 else sp + spx[i]
            sp = self.bns[i](self.relu(self.convs[i](sp)))
            out = sp if i == 0 else torch.cat((out, sp), 1)
        out = torch.cat((out, spx[self.nums]), 1)
        return self.se(self.bn3(self.relu(self.conv3(out)))) + x


class FbankAug(nn.Module):
    """SpecAugment: one time mask then one channel mask, per sample (as the reference)."""
    def __init__(self, freq_mask_width=(0, 8), time_mask_width=(0, 10)):
        super().__init__()
        self.freq_mask_width, self.time_mask_width = freq_mask_width, time_mask_width

    def mask_along_axis(self, x, dim):
        batch, fea, t = x.shape
        D, wr = (fea, self.freq_mask_width) if dim == 1 else (t, self.time_mask_width)
        mask_len = torch.randint(wr[0], wr[1], (batch, 1), device=x.device).unsqueeze(2)
        mask_pos = torch.randint(0, max(1, D - mask_len.max()), (batch, 1), device=x.device).unsqueeze(2)
        ar = torch.arange(D, device=x.device).view(1, 1, -1)
        mask = ((mask_pos <= ar) * (ar < (mask_pos + mask_len))).any(dim=1)
        mask = mask.unsqueeze(2) if dim == 1 else mask.unsqueeze(1)
        return x.masked_fill_(mask, 0.0)

    def forward(self, x):
        return self.mask_along_axis(self.mask_along_axis(x, dim=2), dim=1)


class ECAPA_TDNN(nn.Module):
    """The reference network after its front-end: input (B, 80, T) frames."""
    def __init__(self, C, n_in=80):
        super().__init__()
        self.conv1, self.relu, self.bn1 = nn.Conv1d(n_in, C, 5, padding=2), nn.ReLU(), nn.BatchNorm1d(C)
        self.layer1 = Bottle2neck(C, C, 3, 2)
        self.layer2 = Bottle2neck(C, C, 3, 3)
        self.layer3 = Bottle2neck(C, C, 3, 4)
        self.layer4 = nn.Conv1d(3 * C, 1536, 1)
        self.attention = nn.Sequential(nn.Conv1d(4608, 256, 1), nn.ReLU(), nn.BatchNorm1d(256), nn.Tanh(),
                                       nn.Conv1d(256, 1536, 1), nn.Softmax(dim=2))
        self.bn5, self.fc6, self.bn6 = nn.BatchNorm1d(3072), nn.Linear(3072, 192), nn.BatchNorm1d(192)

    def forward(self, x):
        x = self.bn1(self.relu(self.conv1(x)))
        x1 = self.layer1(x)
        x2 = self.layer2(x + x1)
        x3 = self.layer3(x + x1 + x2)
        x = self.relu(self.layer4(torch.cat((x1, x2, x3), dim=1)))
        t = x.size()[-1]
        g = torch.cat((x, torch.mean(x, 2, keepdim=True).repeat(1, 1, t),
                       torch.sqrt(torch.var(x, 2, keepdim=True).clamp(min=1e-4)).repeat(1, 1, t)), 1)
        w = self.attention(g)
        mu = torch.sum(x * w, 2)
        sg = torch.sqrt((torch.sum((x ** 2) * w, 2) - mu ** 2).clamp(min=1e-4))
        return self.bn6(self.fc6(self.bn5(torch.cat((mu, sg), 1))))


class AAMSoftmax(nn.Module):                    # = lab_02 ann_backend.AAMSoftmax
    def __init__(self, emb, n_cls, m=0.2, s=30.0):
        super().__init__()
        self.W = nn.Parameter(torch.empty(n_cls, emb))
        nn.init.xavier_normal_(self.W)
        self.s, self.m = s, m

    def forward(self, e, y):
        m = self.m
        cos = F.linear(F.normalize(e.float()), F.normalize(self.W.float())).clamp(-1 + 1e-7, 1 - 1e-7)
        sin = (1 - cos * cos).sqrt()
        phi = cos * math.cos(m) - sin * math.sin(m)
        phi = torch.where(cos > math.cos(math.pi - m), phi, cos - math.sin(math.pi - m) * m)
        logits = torch.where(F.one_hot(y, cos.shape[1]).bool(), phi, cos) * self.s
        return F.cross_entropy(logits, y), (cos.argmax(1) == y).float().mean()

# ═══════════════════════════════ data ═══════════════════════════════

def place_frames(paths, how, stage):
    """{path: how to open it} for the frame arrays: 'mmap', 'local' (copy to stage) or 'ram'."""
    if how == "local":
        need = sum(os.path.getsize(p) for p in paths)
        os.makedirs(stage, exist_ok=True)
        free = shutil.disk_usage(stage).free
        log(f"frames {need / 1e9:.1f} GB, {stage} free {free / 1e9:.1f} GB")
        if need > free - 3e9:
            log("not enough local disk: frames go to RAM")
            how = "ram"
    return {p: how for p in paths}


def open_frames(path, how, stage):
    if how == "ram":
        return np.load(path)
    if how == "local":
        dst = os.path.join(stage, path.replace("/", "_"))
        if not os.path.exists(dst):
            shutil.copyfile(path, dst + ".tmp")
            os.replace(dst + ".tmp", dst)
        path = dst
    return np.load(path, mmap_mode="r")


class Bank:
    """Rows of several shards: frame arrays + offsets, one global row index.
    A shard is a file prefix: "<folder>/" (features.py layout) or "<dir>/vox2_s01__" (flattened upload)."""
    def __init__(self, prefixes, key, need, how="mmap", stage=None):
        self.arrs, self.src, self.start, self.len, pid, ses = [], [], [], [], [], []
        t0 = time.time()
        place = place_frames([f"{d}{key}.npy" for d in prefixes], how, stage)
        for k, d in enumerate(sorted(prefixes)):
            a = open_frames(f"{d}{key}.npy", place[f"{d}{key}.npy"], stage)
            off = np.load(f"{d}{key}_off.npy")
            n = np.diff(off)
            keep = np.flatnonzero(n >= need) if key == "mel" else np.arange(len(n))
            keep = keep[n[keep] > 0]
            self.arrs.append(a)
            self.src.append(np.full(len(keep), k, np.int32)); self.start.append(off[:-1][keep]); self.len.append(n[keep])
            p, s = np.load(f"{d}person.npy"), np.load(f"{d}session.npy")
            pid.append(p[keep]); ses.append(np.char.add(np.char.add(p[keep], "/"), s[keep]))
        self.src, self.start, self.len = (np.concatenate(x) for x in (self.src, self.start, self.len))
        self.pid, self.ses = np.concatenate(pid), np.concatenate(ses)
        self.n = len(self.src)
        log(f"  {len(prefixes)} shards of {key} frames ({set(place.values())}) in {time.time() - t0:.0f}s")

    def crops(self, rows, T, rng):
        """(B, T, C) raw frames: a random T-frame crop of each row (wrapped if shorter)."""
        out = np.empty((len(rows), T, self.arrs[0].shape[1]), self.arrs[0].dtype)
        for b, r in enumerate(rows):
            a, s0, n = self.arrs[self.src[r]], self.start[r], self.len[r]
            if n >= T:
                o = int(rng.integers(0, n - T + 1))
                out[b] = a[s0 + o:s0 + o + T]
            else:
                out[b] = np.resize(a[s0:s0 + n], (T, a.shape[1])) if n else 0
        return out

    def whole(self, r, cap):
        n = min(int(self.len[r]), cap)
        return np.asarray(self.arrs[self.src[r]][self.start[r]:self.start[r] + n])


class Transform(nn.Module):
    """Raw stored frames (B, T, C) -> network input (B, 80, T), on the device."""
    def __init__(self, kind, mean=None, std=None):
        super().__init__()
        self.kind = kind
        self.register_buffer("mean", torch.zeros(80) if mean is None else torch.as_tensor(mean, dtype=torch.float32))
        self.register_buffer("std", torch.ones(80) if std is None else torch.as_tensor(std, dtype=torch.float32))

    def raw(self, q):
        if self.kind == "spk":                                       # (B, T, 40) packed -> (B, 80, T)
            q = q.to(torch.uint8)
            x = torch.stack([q & 15, q >> 4], 3).flatten(2).float()
            return x.transpose(1, 2)
        if self.kind == "mel80":
            x = q.float() * MQ + M0                                  # (B, T, 80) log-mel
            return (x - x.mean(1, keepdim=True)).transpose(1, 2)     # per-crop mean normalisation
        z = q.float() / ZQ                                           # (B, T, 20)
        on, off = (z / Z_CLIP).clamp(0, 1), (-z / Z_CLIP).clamp(0, 1)
        d = lambda x: (x - torch.cat([x[:, :1], x[:, :-1]], 1)).clamp(min=0)   # noqa: E731
        x = torch.stack([on, d(on), off, d(off)], 3).flatten(2)     # (B, T, 80) = features.zca80
        return x.transpose(1, 2)

    def forward(self, q):
        x = self.raw(q)
        if self.kind != "mel80":
            x = (x - self.mean[None, :, None]) / self.std[None, :, None]
        return x


class Prefetch:
    """Background threads building training batches (numpy memmap reads release the GIL)."""
    def __init__(self, bank, y, batch, epoch_seed, n_threads=4, depth=8, max_steps=0):
        self.q = queue.Queue(depth)
        rng = np.random.default_rng(epoch_seed)
        perm = rng.permutation(bank.n)
        self.full = bank.n // batch
        self.steps = min(self.full, max_steps) if max_steps else self.full
        jobs = queue.Queue()
        for i in range(self.steps):
            jobs.put((i, np.sort(perm[i * batch:(i + 1) * batch])))
        self.done = {}
        self.lock = threading.Condition()

        def work(t):
            r = np.random.default_rng(epoch_seed * 1000 + t)
            while True:
                try:
                    i, rows = jobs.get_nowait()
                except queue.Empty:
                    return
                item = (bank.crops(rows, CROP, r), y[rows])
                with self.lock:
                    while i - self.next >= depth:
                        self.lock.wait()
                    self.done[i] = item
                    self.lock.notify_all()
        self.next = 0
        self.threads = [threading.Thread(target=work, args=(t,), daemon=True) for t in range(n_threads)]
        for t in self.threads:
            t.start()

    def __iter__(self):
        for i in range(self.steps):
            with self.lock:
                while i not in self.done:
                    self.lock.wait()
                item = self.done.pop(i)
                self.next = i + 1
                self.lock.notify_all()
            yield item

# ═══════════════════════════════ eval (lab_02 ann_backend.verify, verbatim) ═══════════════════════════════

def eer_from_hist(gen, imp):
    frr = np.cumsum(gen) / max(gen.sum(), 1)
    far = 1.0 - np.cumsum(imp) / max(imp.sum(), 1)
    k = int(np.argmin(np.abs(frr - far)))
    return float((frr[k] + far[k]) / 2)


@torch.no_grad()
def verify(E, spk, sess, dev, block=1024, bins=4000):
    spk = torch.as_tensor(spk, device=dev)
    sess = torch.as_tensor(sess, device=dev)
    N = E.shape[0]
    g_sf, g_lk, imp = np.zeros(bins), np.zeros(bins), np.zeros(bins)
    r1 = n1 = 0
    for s in range(0, N, block):
        S = E[s:s + block] @ E.T
        rows = torch.arange(s, min(s + block, N), device=dev)
        same_spk = spk[rows, None] == spk[None]
        same_ses = sess[rows, None] == sess[None]
        self_ = rows[:, None] == torch.arange(N, device=dev)[None]
        h = lambda m: torch.histc(S[m], bins, -1, 1).cpu().numpy()  # noqa: E731
        g_sf += h(same_spk & ~same_ses)
        g_lk += h(same_spk & ~self_)
        imp += h(~same_spk)
        Sx = S.masked_fill(same_ses, -3.0)
        has = (same_spk & ~same_ses).any(1)
        nn_ = Sx.argmax(1)
        r1 += int((spk[nn_] == spk[rows])[has].sum())
        n1 += int(has.sum())
    return dict(eer=eer_from_hist(g_sf, imp), eer_leaky=eer_from_hist(g_lk, imp), rank1=r1 / max(n1, 1))


@torch.no_grad()
def embed_all(net, tf, bank, dev, cap=800, batch=128):
    """Whole-clip embeddings (<= 8 s), length-sorted batches cut to the batch's shortest clip
    (no padding, so the attentive statistics are exact; the cut is a few frames)."""
    net.eval()
    order = np.argsort(np.minimum(bank.len, cap), kind="stable")
    out = torch.empty(bank.n, 192, device=dev)
    for s in range(0, bank.n, batch):
        rows = order[s:s + batch]
        n = max(int(min(bank.len[rows].min(), cap)), CROP // 2)
        x = np.stack([np.resize(bank.whole(r, cap), (n, bank.arrs[0].shape[1])) if bank.len[r] < n
                      else bank.whole(r, cap)[:n] for r in rows])
        with torch.autocast("cuda", dtype=torch.float16, enabled=dev.type == "cuda"):
            e = net(tf(torch.from_numpy(x).to(dev)))
        out[torch.as_tensor(rows, device=dev)] = F.normalize(e.float(), dim=1)
    return out


def codes(x):
    u, c = np.unique(x, return_inverse=True)
    return c.astype(np.int64), u

# ═══════════════════════════════ train ═══════════════════════════════

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="zca80 | mel80 | spk:<encoding>")
    ap.add_argument("--train", required=True, help="glob of the training shards' meta.json files")
    ap.add_argument("--eval", required=True, help="glob of the eval shards' meta.json files")
    ap.add_argument("--out", required=True)
    ap.add_argument("--resume", default=None, help="folder holding ckpt_<input>.pt of an earlier session")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--C", type=int, default=512)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=2e-5)
    ap.add_argument("--stop-at", type=float, default=0.0, help="unix time: no epoch starts that would end after it")
    ap.add_argument("--steps", type=int, default=0, help="cap on steps per epoch (0 = the whole training set)")
    ap.add_argument("--smoke", action="store_true", help="2 epochs of 300 steps (= --epochs 2 --steps 300)")
    ap.add_argument("--frames", choices=("mmap", "local", "ram"), default="mmap")
    ap.add_argument("--stage-dir", default="/tmp/ceiling_frames", help="--frames local: copy target")
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--cpu", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    dev = torch.device("cpu" if a.cpu or not torch.cuda.is_available() else "cuda")
    torch.manual_seed(a.seed)
    assert a.input in ("zca80", "mel80") or a.input.startswith("spk:"), a.input
    key = {"zca80": "zca", "mel80": "mel"}.get(a.input, a.input[4:])
    kind = "spk" if a.input.startswith("spk:") else a.input
    tag = a.input.replace(":", "_")                                # file names: ckpt_spk_gamma40.pt
    t0 = time.time()
    tr = Bank([m[:-len("meta.json")] for m in glob.glob(a.train)], key, 1, a.frames, a.stage_dir)
    te = Bank([m[:-len("meta.json")] for m in glob.glob(a.eval)], key, 1, a.frames, a.stage_dir)
    assert not set(tr.pid) & set(te.pid), "train/eval speaker overlap"
    y, spk_names = codes(tr.pid)
    te_spk, _ = codes(te.pid)
    te_ses, _ = codes(te.ses)
    if a.smoke:
        a.epochs, a.steps = 2, 300
    log(f"device {dev} {torch.cuda.get_device_name(0) if dev.type == 'cuda' else ''} | input {a.input} | "
        f"train {tr.n} rows {len(spk_names)} speakers, mean {tr.len.mean():.0f} frames | eval {te.n} rows "
        f"{len(set(te.pid))} speakers {len(set(te.ses))} sessions | loaded in {time.time() - t0:.0f}s")

    ck_path = os.path.join(a.out, f"ckpt_{tag}.pt")
    resume = os.path.join(a.resume, f"ckpt_{tag}.pt") if a.resume else None
    ck = torch.load(resume, map_location="cpu", weights_only=False) if resume and os.path.exists(resume) else None
    if ck is not None:
        tf = Transform(kind, ck["tf_mean"], ck["tf_std"]).to(dev)
        log(f"resume from {resume}: epoch {ck['epoch'] + 1} done")
    else:
        mean = std = None
        if kind != "mel80":                        # fixed per-channel standardisation, 2000 training crops
            x = Transform(kind).raw(torch.from_numpy(
                tr.crops(np.random.default_rng(1).choice(tr.n, min(2000, tr.n), replace=False), CROP,
                         np.random.default_rng(2))))
            mean, std = x.mean((0, 2)), x.std((0, 2)).clamp(min=1e-3)
        tf = Transform(kind, mean, std).to(dev)
    specaug = FbankAug().to(dev)
    net = ECAPA_TDNN(a.C).to(dev)
    aam = AAMSoftmax(192, len(spk_names)).to(dev)
    opt = torch.optim.Adam(list(net.parameters()) + list(aam.parameters()), lr=a.lr, weight_decay=a.wd)
    sched = torch.optim.lr_scheduler.StepLR(opt, step_size=1, gamma=0.97)
    scaler = torch.amp.GradScaler(enabled=dev.type == "cuda")
    hist, best, start = [], None, 0
    if ck is not None:
        assert ck["spk_names"] == list(spk_names), "speaker list differs from the checkpoint's"
        net.load_state_dict(ck["net"]); aam.load_state_dict(ck["aam"]); opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"]); scaler.load_state_dict(ck["scaler"])
        hist, best, start = ck["hist"], ck["best"], ck["epoch"] + 1
    log(f"ECAPA-TDNN C={a.C}: {sum(p.numel() for p in net.parameters()) / 1e6:.2f}M params "
        f"(+ AAM {aam.W.numel() / 1e6:.2f}M) | epochs {start}..{a.epochs - 1}")

    ep_s = None
    for ep in range(start, a.epochs):
        if a.stop_at and ep_s and time.time() + 1.1 * ep_s > a.stop_at:
            log(f"stop: epoch {ep} would end after --stop-at; resume from {ck_path}")
            break
        te0 = time.time()
        net.train(); aam.train()
        pf = Prefetch(tr, y, a.batch, a.seed * 100 + ep, max_steps=a.steps)
        lsum = asum = wait = 0.0
        marks = {}
        tw = time.time()
        for i, (q, yy) in enumerate(pf):
            wait += time.time() - tw
            x = specaug(tf(torch.from_numpy(q).to(dev, non_blocking=True)))
            with torch.autocast("cuda", dtype=torch.float16, enabled=dev.type == "cuda"):
                e = net(x)
            loss, acc = aam(e, torch.from_numpy(yy).to(dev))
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt); scaler.update()
            lsum += loss.item(); asum += acc.item()
            if i in (10, 110):                     # steps 1-10, then 11-110 (step 0 = warm-up)
                k0 = 0 if i == 10 else 10
                dt_, dw = time.time() - marks[k0][0], wait - marks[k0][1]
                log(f"  steps {k0 + 1}-{i}: {dt_ / (i - k0) * 1e3:.0f} ms/step ({dw / (i - k0) * 1e3:.0f} waiting for "
                    f"data) -> ~{dt_ / (i - k0) * pf.full / 60:.1f} min per full epoch ({pf.full} steps) | GPU peak "
                    f"{torch.cuda.max_memory_allocated() / 2**30 if dev.type == 'cuda' else 0:.1f} GB")
            if i in (0, 10):
                marks[i] = (time.time(), wait)
            tw = time.time()
            if (i + 1) % max(pf.steps // 5, 1) == 0:
                log(f"  ep {ep} step {i + 1}/{pf.steps} loss {lsum / (i + 1):.3f} acc {asum / (i + 1):.3f}")
        sched.step()
        t_tr = time.time() - te0
        tv = time.time()
        r = verify(embed_all(net, tf, te, dev), te_spk, te_ses, dev)
        t_ev = time.time() - tv
        ep_s = time.time() - te0
        row = dict(epoch=ep, loss=lsum / max(pf.steps, 1), train_acc=asum / max(pf.steps, 1),
                   lr=opt.param_groups[0]["lr"], **r, train_s=t_tr, eval_s=t_ev)
        hist.append(row)
        is_best = best is None or r["eer"] < best["eer"]
        if is_best:
            best = row
        log(f"ep {ep}: loss {row['loss']:.3f} acc {row['train_acc']:.3f} | vox1 EER {r['eer']:.4f} "
            f"(leaky {r['eer_leaky']:.4f}) rank1 {r['rank1']:.3f}{'  *best*' if is_best else ''} | "
            f"train {t_tr / 60:.1f} min, eval {t_ev / 60:.1f} min")
        tmp = ck_path + ".tmp"
        torch.save(dict(net=net.state_dict(), aam=aam.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(),
                        scaler=scaler.state_dict(), epoch=ep, hist=hist, best=best, args=vars(a),
                        tf_mean=tf.mean.cpu(), tf_std=tf.std.cpu(), spk_names=list(spk_names)), tmp)
        os.replace(tmp, ck_path)
        json.dump(dict(input=a.input, args=vars(a), best=best, history=hist),
                  open(os.path.join(a.out, f"history_{tag}.json"), "w"), indent=1)
    if a.frames == "local":
        shutil.rmtree(a.stage_dir, ignore_errors=True)
    if best:
        log(f"best epoch {best['epoch']}: vox1 EER {best['eer']:.4f} rank1 {best['rank1']:.3f} | "
            f"last epoch {hist[-1]['epoch']}: {hist[-1]['eer']:.4f}")


if __name__ == "__main__":
    main()
