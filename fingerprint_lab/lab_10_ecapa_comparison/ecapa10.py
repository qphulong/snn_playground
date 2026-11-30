"""ecapa10.py — lab_10 arms E1 / E2 / E3: ECAPA-TDNN on the same rows, epochs and eval as our system (lab_09 B).

  python ecapa10.py --input mel80 --arch c1024 --train "<dir>/vox2_*__meta.json" --eval "<dir>/vox1_*__meta.json" --out <dir>
  python ecapa10.py --input zca80 --arch c1024 ...        # E2: the SNN's own input drive instead of log-mel
  python ecapa10.py --input mel80 --arch small ...        # E3: ECAPA shrunk to our backend's backprop weight count
  ... --smoke                                             # 2 epochs of 300 steps, full eval, timing + memory
  ... --resume <dir>                                      # continue from <dir>/ckpt_<tag>.pt (Kaggle 12 h sessions)

Data = features10.py's ecapa__<corpus>__<shard> folders (flattened for upload: <prefix>meta.json etc.):
  train: every lab_09 VoxCeleb2 window, 3 rows each (clean + 2 corrupted copies), each row ONE third of the window
         (the window's 3 thirds spread over its 3 rows), 10 ms frames;
  eval:  lab_09's 33,055 VoxCeleb1 windows (<= 2 per session, clean), the whole window (<= 30 s).
Same protocol as S (lab_09 B, ann_backend.py --per-session-epoch 2):
  each epoch <= 2 windows per session at random (fresh draw, own seeded stream), each with its clean row and ONE of
  its corrupted rows at random -> the same rows per epoch as S; 40 epochs; batch 256; seeds 1234 / 1235 / 1236.
  Eval every epoch = ann_backend.verify (all-pairs cosine, same-session pairs excluded, histogram EER) + minDCF
  (p 0.01 / 0.05); one embedding per window from the whole window.
ECAPA keeps its own recipe (TaoRuijie, as training/be_ann_w_fingerprints/ecapa_baseline.ipynb and lab_02_ceiling):
  2 s random crops of a row, SpecAugment (time mask 0-10 frames, channel mask 0-8), AAM-softmax m 0.2 s 30,
  Adam lr 1e-3 x 0.97 per epoch, wd 2e-5, AMP. Inputs: mel80 = log-mel with per-crop (eval: per-window) mean
  normalisation; zca80 = the SNN's drive rebuilt from the stored whitened bands (lab_02_ceiling), standardised per
  channel with fixed training statistics.
Architectures: c1024 = the reference (C 1024, D 1536, attention 256, SE 128, embedding 192, 14.7M weights);
  small = the same network with every width scaled by C/1024 (D 1.5 C, attention C/4, SE C/8), C chosen so the
  backprop weight count is closest to S's backend (634,881 trainable weights, lab_09 v113).
Cost record (history json "cost"): weights by kind; MACs per second of audio (torch FlopCounterMode on a 30 s input,
  front end counted analytically); GPU embedding time per 30 s window; training wall time per epoch.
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
EVAL_CAP = 3100                              # frames: every eval window whole (<= 30.02 s)
ZQ, MQ, M0, Z_CLIP = 40.0, 0.15, -14.0, 3.0  # = features10.py
S_BACKEND_WEIGHTS = 634881                   # lab_09 v113 AttnNet trainable weights (complexity.py, net.parameters())


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)

# ═══════════════════════════════ ECAPA-TDNN (TaoRuijie), widths as parameters ═══════════════════════════════

class SEModule(nn.Module):
    def __init__(self, channels, bottleneck=128):
        super().__init__()
        self.se = nn.Sequential(nn.AdaptiveAvgPool1d(1), nn.Conv1d(channels, bottleneck, 1), nn.ReLU(),
                                nn.Conv1d(bottleneck, channels, 1), nn.Sigmoid())

    def forward(self, x):
        return x * self.se(x)


class Bottle2neck(nn.Module):
    def __init__(self, inplanes, planes, kernel_size, dilation, scale=8, se=128):
        super().__init__()
        width = int(math.floor(planes / scale))
        self.conv1, self.bn1 = nn.Conv1d(inplanes, width * scale, 1), nn.BatchNorm1d(width * scale)
        self.nums = scale - 1
        pad = math.floor(kernel_size / 2) * dilation
        self.convs = nn.ModuleList([nn.Conv1d(width, width, kernel_size, dilation=dilation, padding=pad)
                                    for _ in range(self.nums)])
        self.bns = nn.ModuleList([nn.BatchNorm1d(width) for _ in range(self.nums)])
        self.conv3, self.bn3 = nn.Conv1d(width * scale, planes, 1), nn.BatchNorm1d(planes)
        self.relu, self.width, self.se = nn.ReLU(), width, SEModule(planes, se)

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
    """The reference network after its front-end: input (B, 80, T) frames. Defaults = the reference widths."""
    def __init__(self, C=1024, n_in=80, D=1536, A=256, se=128, emb=192):
        super().__init__()
        self.conv1, self.relu, self.bn1 = nn.Conv1d(n_in, C, 5, padding=2), nn.ReLU(), nn.BatchNorm1d(C)
        self.layer1 = Bottle2neck(C, C, 3, 2, se=se)
        self.layer2 = Bottle2neck(C, C, 3, 3, se=se)
        self.layer3 = Bottle2neck(C, C, 3, 4, se=se)
        self.layer4 = nn.Conv1d(3 * C, D, 1)
        self.attention = nn.Sequential(nn.Conv1d(3 * D, A, 1), nn.ReLU(), nn.BatchNorm1d(A), nn.Tanh(),
                                       nn.Conv1d(A, D, 1), nn.Softmax(dim=2))
        self.bn5, self.fc6, self.bn6 = nn.BatchNorm1d(2 * D), nn.Linear(2 * D, emb), nn.BatchNorm1d(emb)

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


def widths(C):
    return dict(C=C, D=int(round(1.5 * C)), A=max(C // 4, 1), se=max(C // 8, 1))


def n_trainable(m):
    return sum(p.numel() for p in m.parameters() if p.requires_grad)


def small_arch(target=S_BACKEND_WEIGHTS):
    """C (multiple of 8) whose proportionally scaled ECAPA has the trainable weight count closest to target."""
    best = min(range(8, 1025, 8), key=lambda C: abs(n_trainable(ECAPA_TDNN(**widths(C))) - target))
    return widths(best)


ARCH = {"c1024": dict(C=1024, D=1536, A=256, se=128)}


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
    if how == "local":
        need = sum(os.path.getsize(p) for p in paths)
        os.makedirs(stage, exist_ok=True)
        free = shutil.disk_usage(stage).free
        log(f"frames {need / 1e9:.1f} GB, {stage} free {free / 1e9:.1f} GB")
        if need > free - 3e9:
            log("not enough local disk: frames stay memory-mapped from the mount")
            how = "mmap"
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
    """Rows of several shards (prefix = "<folder>/" or a flattened "<dir>/<name>__"): frames + offsets + ids."""
    def __init__(self, prefixes, key, how="mmap", stage=None):
        self.arrs, src, start, ln, pid, ses, lbl = [], [], [], [], [], [], []
        t0 = time.time()
        prefixes = sorted(prefixes)
        place = place_frames([f"{d}{key}.npy" for d in prefixes], how, stage)
        for k, d in enumerate(prefixes):
            a = open_frames(f"{d}{key}.npy", place[f"{d}{key}.npy"], stage)
            off = np.load(f"{d}{key}_off.npy")
            n = np.diff(off)
            keep = np.flatnonzero(n > 0)
            self.arrs.append(a)
            src.append(np.full(len(keep), k, np.int32)); start.append(off[:-1][keep]); ln.append(n[keep])
            p, s = np.load(f"{d}person.npy"), np.load(f"{d}session.npy")
            pid.append(p[keep]); ses.append(np.char.add(np.char.add(p[keep], "/"), s[keep]))
            lbl.append(np.load(f"{d}label.npy")[keep])
        self.src, self.start, self.len = (np.concatenate(x) for x in (src, start, ln))
        self.pid, self.ses, self.lbl = np.concatenate(pid), np.concatenate(ses), np.concatenate(lbl)
        self.n = len(self.src)
        log(f"  {len(prefixes)} shards of {key} frames ({set(place.values())}), {self.n} rows in {time.time() - t0:.0f}s")

    def crops(self, rows, T, rng):
        out = np.empty((len(rows), T, self.arrs[0].shape[1]), self.arrs[0].dtype)
        for b, r in enumerate(rows):
            a, s0, n = self.arrs[self.src[r]], self.start[r], self.len[r]
            if n >= T:
                o = int(rng.integers(0, n - T + 1))
                out[b] = a[s0 + o:s0 + o + T]
            else:
                out[b] = np.resize(a[s0:s0 + n], (T, a.shape[1]))
        return out

    def whole(self, r, cap):
        n = min(int(self.len[r]), cap)
        return np.asarray(self.arrs[self.src[r]][self.start[r]:self.start[r] + n])


def window_table(lbl):
    """= ann_backend.window_table (lab_09): rows -> windows; clean row and corrupted rows of each window."""
    from ann_backend import window_table as wt
    return wt(lbl)


def epoch_rows(t, k, rng):
    """= ann_backend.epoch_rows (lab_09 --per-session-epoch k)."""
    from ann_backend import epoch_rows as er
    return er(t, k, rng)


class Transform(nn.Module):
    """Raw stored frames (B, T, C) -> network input (B, 80, T), on the device."""
    def __init__(self, kind, mean=None, std=None):
        super().__init__()
        self.kind = kind
        self.register_buffer("mean", torch.zeros(80) if mean is None else torch.as_tensor(mean, dtype=torch.float32))
        self.register_buffer("std", torch.ones(80) if std is None else torch.as_tensor(std, dtype=torch.float32))

    def raw(self, q):
        if self.kind == "mel80":
            x = q.float() * MQ + M0
            return (x - x.mean(1, keepdim=True)).transpose(1, 2)
        z = q.float() / ZQ
        on, off = (z / Z_CLIP).clamp(0, 1), (-z / Z_CLIP).clamp(0, 1)
        d = lambda x: (x - torch.cat([x[:, :1], x[:, :-1]], 1)).clamp(min=0)   # noqa: E731
        return torch.stack([on, d(on), off, d(off)], 3).flatten(2).transpose(1, 2)

    def forward(self, q):
        x = self.raw(q)
        if self.kind == "zca80":
            x = (x - self.mean[None, :, None]) / self.std[None, :, None]
        return x


class Prefetch:
    """Background threads building training batches from a fixed row order (memmap reads release the GIL)."""
    def __init__(self, bank, y, order, batch, epoch_seed, n_threads=4, depth=8, max_steps=0):
        self.full = len(order) // batch
        self.steps = min(self.full, max_steps) if max_steps else self.full
        jobs = queue.Queue()
        for i in range(self.steps):
            jobs.put((i, np.sort(order[i * batch:(i + 1) * batch])))
        self.done, self.next = {}, 0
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

# ═══════════════════════════════ eval (= lab_10 ann_backend.verify) ═══════════════════════════════

def eer_from_hist(gen, imp):
    frr = np.cumsum(gen) / max(gen.sum(), 1)
    far = 1.0 - np.cumsum(imp) / max(imp.sum(), 1)
    k = int(np.argmin(np.abs(frr - far)))
    return float((frr[k] + far[k]) / 2)


def min_dcf(gen, imp, p_target, c_miss=1.0, c_fa=1.0):
    if gen.sum() == 0 or imp.sum() == 0:                 # e.g. NaN embeddings (histc drops NaN)
        return float("nan")
    frr = np.r_[0.0, np.cumsum(gen) / max(gen.sum(), 1)]
    far = np.r_[1.0, 1.0 - np.cumsum(imp) / max(imp.sum(), 1)]
    dcf = c_miss * p_target * frr + c_fa * (1 - p_target) * far
    return float(dcf.min() / min(c_miss * p_target, c_fa * (1 - p_target)))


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
    return dict(eer=eer_from_hist(g_sf, imp), eer_leaky=eer_from_hist(g_lk, imp), rank1=r1 / max(n1, 1),
                mindcf01=min_dcf(g_sf, imp, 0.01), mindcf05=min_dcf(g_sf, imp, 0.05))


@torch.no_grad()
def embed_all(net, tf, bank, dev, cap=EVAL_CAP, batch=32):
    """One embedding per eval window from the whole window: length-sorted batches cut to the batch's shortest
    window (no padding; windows are 30 s except a session's last, so the cut is a few frames)."""
    net.eval()
    order = np.argsort(np.minimum(bank.len, cap), kind="stable")
    out = torch.empty(bank.n, net.fc6.out_features, device=dev)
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

# ═══════════════════════════════ cost ═══════════════════════════════

def mel_front_macs_per_s():
    """Analytic: pre-emphasis 1, Hamming 400, 512-point real FFT (~2.5 N log2 N real mult-adds), power 257 x 2,
    80 triangular mel filters over 257 bins, log 80; x 100 frames per second."""
    per_frame = 400 + 2.5 * 512 * 9 + 2 * 257 + 80 * 257 + 80
    return 16000 + 100 * per_frame


def cost_record(net, n_in_kind, dev, n_cls):
    from torch.utils.flop_counter import FlopCounterMode
    m = ECAPA_TDNN(**net.arch_kw).eval()
    x = torch.zeros(1, 80, 3000)
    with FlopCounterMode(display=False) as fc:
        with torch.no_grad():
            m(x)
    macs_s = fc.get_total_flops() / 2 / 30.0
    rec = dict(weights_backprop=n_trainable(net), weights_aam_training_only=n_cls * net.fc6.out_features,
               weights_no_labels=0, weights_fixed=("mel filterbank 80 x 257" if n_in_kind == "mel80" else
                                                   "SNN cochlea (64 gammatone ch) + ZCA 20 x 20, as S"),
               encoder_macs_per_s=macs_s, front_end_macs_per_s=mel_front_macs_per_s() if n_in_kind == "mel80" else None,
               model_bytes_fp32=4 * sum(p.numel() for p in net.parameters()))
    if dev.type == "cuda":                                   # GPU time per 30 s window, batch 1 and batch 32
        g = ECAPA_TDNN(**net.arch_kw).to(dev).eval()
        for B in (1, 32):
            xx = torch.randn(B, 80, 3000, device=dev)
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
                for _ in range(3):
                    g(xx)
                torch.cuda.synchronize(); t0 = time.time()
                for _ in range(10):
                    g(xx)
                torch.cuda.synchronize()
            rec[f"gpu_s_per_30s_window_b{B}"] = (time.time() - t0) / 10 / B
        del g
    return rec

# ═══════════════════════════════ train ═══════════════════════════════

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", choices=("zca80", "mel80"), required=True)
    ap.add_argument("--arch", choices=("c1024", "small"), default="c1024")
    ap.add_argument("--train", required=True, help="glob of the training shards' meta.json files")
    ap.add_argument("--eval", required=True, help="glob of the eval shards' meta.json files")
    ap.add_argument("--out", required=True)
    ap.add_argument("--resume", default=None, help="folder holding ckpt_<tag>.pt of an earlier session")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--per-session-epoch", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=2e-5)
    ap.add_argument("--stop-at", type=float, default=0.0, help="unix time: no epoch starts that would end after it")
    ap.add_argument("--steps", type=int, default=0, help="cap on steps per epoch (0 = all)")
    ap.add_argument("--smoke", action="store_true", help="2 epochs of 300 steps (= --epochs 2 --steps 300)")
    ap.add_argument("--eval-limit", type=int, default=0, help="debug: first N eval rows")
    ap.add_argument("--frames", choices=("mmap", "local", "ram"), default="mmap")
    ap.add_argument("--stage-dir", default="/tmp/ecapa_frames")
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--cpu", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    dev = torch.device("cpu" if a.cpu or not torch.cuda.is_available() else "cuda")
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    key = "zca" if a.input == "zca80" else "mel"
    arch_kw = ARCH["c1024"] if a.arch == "c1024" else small_arch()
    tag = f"{a.input}_{a.arch}_s{a.seed}"
    t0 = time.time()
    tr = Bank([m[:-len("meta.json")] for m in glob.glob(a.train, recursive=True)], key, a.frames, a.stage_dir)
    te = Bank([m[:-len("meta.json")] for m in glob.glob(a.eval, recursive=True)], key, a.frames, a.stage_dir)
    if a.eval_limit:
        for k in ("src", "start", "len", "pid", "ses", "lbl"):
            setattr(te, k, getattr(te, k)[:a.eval_limit])
        te.n = a.eval_limit
    assert not set(tr.pid) & set(te.pid), "train/eval speaker overlap"
    assert not any("#aug" in str(x) for x in te.lbl), "eval rows must be clean"
    y, spk_names = codes(tr.pid)
    te_spk, _ = codes(te.pid)
    te_ses, _ = codes(te.ses)
    wt = window_table(tr.lbl)
    n_ep = len(epoch_rows(wt, a.per_session_epoch, np.random.default_rng(0)))
    if a.smoke:
        a.epochs, a.steps = 2, 300
    log(f"device {dev} {torch.cuda.get_device_name(0) if dev.type == 'cuda' else ''} | {tag} | train {tr.n} rows "
        f"({len(wt['wkey'])} windows, {len(wt['skey'])} sessions, {len(spk_names)} speakers, mean {tr.len.mean():.0f} "
        f"frames) -> {n_ep} rows per epoch (<= {a.per_session_epoch} windows / session, clean + 1 corrupted) | eval "
        f"{te.n} rows {len(set(te.pid))} speakers {len(set(te.ses))} sessions, mean {te.len.mean():.0f} frames | "
        f"loaded in {time.time() - t0:.0f}s")

    ck_path = os.path.join(a.out, f"ckpt_{tag}.pt")
    resume = os.path.join(a.resume, f"ckpt_{tag}.pt") if a.resume else None
    ck = torch.load(resume, map_location="cpu", weights_only=False) if resume and os.path.exists(resume) else None
    if a.resume:
        assert ck is not None, f"--resume given but {resume} not found"
    if ck is not None:
        tf = Transform(a.input, ck["tf_mean"], ck["tf_std"]).to(dev)
        log(f"resume from {resume}: epoch {ck['epoch'] + 1} done")
    else:
        mean = std = None
        if a.input == "zca80":
            x = Transform("zca80").raw(torch.from_numpy(
                tr.crops(np.random.default_rng(1).choice(tr.n, min(2000, tr.n), replace=False), CROP,
                         np.random.default_rng(2))))
            mean, std = x.mean((0, 2)), x.std((0, 2)).clamp(min=1e-3)
        tf = Transform(a.input, mean, std).to(dev)
    specaug = FbankAug().to(dev)
    net = ECAPA_TDNN(**arch_kw).to(dev)
    net.arch_kw = arch_kw
    aam = AAMSoftmax(192, len(spk_names)).to(dev)
    opt = torch.optim.Adam(list(net.parameters()) + list(aam.parameters()), lr=a.lr, weight_decay=a.wd)
    sched = torch.optim.lr_scheduler.StepLR(opt, step_size=1, gamma=0.97)
    scaler = torch.amp.GradScaler(enabled=dev.type == "cuda")
    hist, best, start, cost = [], None, 0, None
    srng_state = None
    if ck is not None:
        assert ck["spk_names"] == list(spk_names), "speaker list differs from the checkpoint's"
        net.load_state_dict(ck["net"]); aam.load_state_dict(ck["aam"]); opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"]); scaler.load_state_dict(ck["scaler"])
        hist, best, start, cost = ck["hist"], ck["best"], ck["epoch"] + 1, ck.get("cost")
    if cost is None:
        cost = cost_record(net, a.input, dev, len(spk_names))
    log(f"ECAPA-TDNN {arch_kw}: {n_trainable(net):,} backprop weights (+ AAM {aam.W.numel():,}, training only) | "
        f"encoder {cost['encoder_macs_per_s'] / 1e9:.3f} GMAC per s of audio | epochs {start}..{a.epochs - 1}")

    ep_s = None
    for ep in range(start, a.epochs):
        if a.stop_at and ep_s and time.time() + 1.1 * ep_s > a.stop_at:
            log(f"stop: epoch {ep} would end after --stop-at; resume from {ck_path}")
            break
        te0 = time.time()
        net.train(); aam.train()
        er = epoch_rows(wt, a.per_session_epoch, np.random.default_rng((a.seed + 3) * 1000 + ep))   # own stream / epoch
        assert len(er) == n_ep
        order = er[np.random.default_rng(a.seed * 100 + ep).permutation(len(er))]
        if a.steps and len(order) < a.steps * a.batch:          # smoke on a tiny set: repeat rows to reach --steps
            order = np.resize(order, a.steps * a.batch)
        pf = Prefetch(tr, y, order, a.batch, a.seed * 100 + ep, max_steps=a.steps)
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
            if i in (10, 110):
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
                   lr=opt.param_groups[0]["lr"], **r, train_s=t_tr, eval_s=t_ev, steps=pf.steps)
        hist.append(row)
        is_best = best is None or r["eer"] < best["eer"]
        if is_best:
            best = row
        log(f"ep {ep}: loss {row['loss']:.3f} acc {row['train_acc']:.3f} | vox1 EER {r['eer']:.4f} "
            f"(leaky {r['eer_leaky']:.4f}) rank1 {r['rank1']:.3f} minDCF {r['mindcf01']:.3f}/{r['mindcf05']:.3f}"
            f"{'  *best*' if is_best else ''} | train {t_tr / 60:.1f} min, eval {t_ev / 60:.1f} min")
        cost["train_gpu_s_total"] = sum(h["train_s"] for h in hist)
        tmp = ck_path + ".tmp"
        torch.save(dict(net=net.state_dict(), aam=aam.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(),
                        scaler=scaler.state_dict(), epoch=ep, hist=hist, best=best, args=vars(a), arch=arch_kw,
                        cost=cost, tf_mean=tf.mean.cpu(), tf_std=tf.std.cpu(), spk_names=list(spk_names)), tmp)
        os.replace(tmp, ck_path)
        if is_best:
            torch.save(dict(net=net.state_dict(), arch=arch_kw, input=a.input, tf_mean=tf.mean.cpu(),
                            tf_std=tf.std.cpu(), row=row), os.path.join(a.out, f"best_{tag}.pt"))
        json.dump(dict(input=a.input, arch=a.arch, arch_kw=arch_kw, args=vars(a), cost=cost, best=best, history=hist),
                  open(os.path.join(a.out, f"history_{tag}.json"), "w"), indent=1)
    # the local frame copy is kept: the next run of the session (another seed) reuses it
    if best:
        log(f"best epoch {best['epoch']}: vox1 EER {best['eer']:.4f} minDCF {best['mindcf01']:.3f} rank1 "
            f"{best['rank1']:.3f} | last epoch {hist[-1]['epoch']}: {hist[-1]['eer']:.4f}")


if __name__ == "__main__":
    main()
