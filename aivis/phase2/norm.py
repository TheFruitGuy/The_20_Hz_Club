"""Where a louder context takes the score (W35), and whether fin whale pulse trains hide their own pulses (W36).
ai-interactions/preregistration.md, 14.11.2026.

    python -m aivis.phase2.norm freeze    # W35 (a) to (c) (GPU): table norm_freeze
    python -m aivis.phase2.norm depth     # W35 (d) (GPU): table norm_depth
    python -m aivis.phase2.norm example   # data of fig 15b (GPU): outputs/phase2/norm/example.npz
    python -m aivis.phase2.norm trains    # W36 (a) (CPU, seconds): tables norm_trains_dev, norm_trains_dev_bins
    python -m aivis.phase2.norm make      # W36 (b) clips (CPU): outputs/phase2/norm/clips, manifest.parquet
    python -m aivis.phase2.norm run       # W36 (b, c): the models on them, normal and frozen (GPU), resumable
    python -m aivis.phase2.norm report    # W36 (b, c): table norm_trains
    python -m aivis.phase2.norm all

Frozen statistics. A clip is scored with some statistics taken from a reference clip (W35: the original event
clip; W36: the clip without the other pulses) and everything else from the clip itself:
    scale    YOLO: minimum and 98th percentile of the window image, which the baseline scales the image with
             (it maps the loudest pixel to black); pixels beyond them are clipped to black and white
    demean   Whale-VAD and NAVE: the complex mean of the STFT over the tile, which both subtract
    pcen     NAVE: the smoother M of its PCEN channel (per-bin moving average of the raw magnitude, about 0.8 s)
    fdy      NAVE: the time average over the tile that the two FDY convolutions of the stem pick their kernel
             mixture from
    attn     NAVE: the output of the self-attention of every Conformer block (in the released model only block
             1's is not zero, W28; its attention is close to uniform, W9, so it passes on a tile-wide average)
    input    the fixed front end, not learned: scale (YOLO), demean (Whale-VAD), demean and pcen (NAVE)
    input+global (NAVE)  input, and the network's two tile-wide averages fdy and attn
The re-implemented front ends reproduce the models' own (checked on the first event of every run: a clip frozen to
its own statistics scores exactly as the model does).

W35: the W34 hits (event-set events each model hits, orig) with everything more than 1 s outside the event 10 and
20 dB louder (aivis.phase2.context.envelope), scored normally and with each freeze; retention as W34. Depth (d):
features of the event frames at every depth (Whale-VAD stem, proj, lstm1, lstm2; NAVE stem, proj, block1 to 4),
norm of the change over the norm of the original. Example (fig 15b): the BP event hit by all three models whose
mean normal retention at +10 dB is closest to the median of that mean (another class if no BP event qualifies).

W36: (a) dev BP labels (validation, Phase I LOSO outcomes): other BP labels in the same file with centres 2 to 15 s
away; logistic regression (Newton, Wald interval) of hit on that number, the label SNR and the site. (b) the BP
probe calls as targets at -3, 0, +3 dB (call / noise against the background's own band noise) at 37.5 s in a
call-free background of their site, with k = 0, 2, 4, 6 other BP probe calls of at most 4 s at PLACES (8.5 s
apart, the median spacing of dev BP labels), at the target's call / noise ratio (equal) or 10 dB above (louder);
the target is the same samples in every variant. Detection as in the Phase I probes (aivis.phase2.stimuli). (c) the
same clips scored with the statistics (input; NAVE also input+global) of the k = 0 clip.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager

import numpy as np
import pandas as pd
import soundfile as sf
import torch

from ..phase1 import probes as p1
from . import adapters, common, context, events, stimuli
from .common import CENTRE_S, CLASSES, CLIP_S, MODELS, SR, say

OUT = common.ROOT / "norm"
CLIPS = OUT / "clips"
LEVELS = (10.0, 20.0)
FREEZES = {"yolo": {"input": {"scale"}},
           "whalevad": {"input": {"demean"}},
           "nave": {"demean": {"demean"}, "pcen": {"pcen"}, "fdy": {"fdy"}, "attn": {"attn"},
                    "input": {"demean", "pcen"}, "input+global": {"demean", "pcen", "fdy", "attn"}}}
TRAIN_FREEZES = {"yolo": ("input",), "whalevad": ("input",), "nave": ("input", "input+global")}
GLOBAL = {"fdy", "attn"}
PLACES = (8.5, -8.5, 17.0, -17.0, -25.5, -34.0)
KS = (0, 2, 4, 6)
TRAIN_SNRS = (-3.0, 0.0, 3.0)
NB_LEVELS = {"equal": 0.0, "louder": 10.0}
NB_MAX_S = 4.0


def tag(msg):
    say("norm", msg)


# =============================================================================== frozen front ends

def nave_feat(fe, seg: torch.Tensor, ref: torch.Tensor | None = None, fz: set = frozenset()) -> torch.Tensor:
    """NAVE's 4 input channels (as nave_features.NAVEFeatureExtractor) with demean and pcen from ref if frozen."""
    def stft(a):
        return torch.stft(a, n_fft=fe.n_fft, hop_length=fe.hop_length, win_length=fe.win_length,
                          window=fe.window, center=False, return_complex=True)
    st = stft(seg)
    sr = stft(ref) if ref is not None and fz & {"demean", "pcen"} else None
    dm = st - (sr if "demean" in fz else st).mean(dim=-1, keepdim=True)
    ang = dm.angle()
    base = torch.stack([dm.abs(), torch.cos(ang), torch.sin(ang)], dim=1)
    E = st.abs()
    M = fe._ema(sr.abs() if "pcen" in fz else E)
    pcen = (E / (fe.eps + M) ** fe.alpha + fe.delta) ** fe.power - fe.delta ** fe.power
    return torch.cat([base, pcen.unsqueeze(1)], dim=1)


def wvad_feat(tr, seg: torch.Tensor, ref: torch.Tensor | None = None, fz: set = frozenset()) -> torch.Tensor:
    """Whale-VAD's input (as whalevad.spectrogram, demean and trig) with the complex mean from ref if frozen."""
    def spec(a):
        return tr.spectrogram(a.unsqueeze(1)).squeeze(-3).transpose(-1, -2)      # (B, T, F) complex
    f = spec(seg)
    f = f - (spec(ref) if "demean" in fz else f).mean(dim=-2, keepdim=True)
    return torch.stack([f.abs(), torch.cos(f.angle()), torch.sin(f.angle())], dim=1)


def check_front(ad) -> None:
    if ad.kind == "nave":
        import nave_config as cfg   # noqa: E402  (on the path after nave.load)
        if cfg.NORM_FEATURES != "demean" or not cfg.USE_PCEN or cfg.FEAT_CHANNELS != 4:
            raise SystemExit("norm: NAVE front end is not demean + PCEN with 4 channels")
    else:
        tr = ad.front
        if tr.norm_features != "demean" or tr.complex_repr != "trig" or tr.apply_log:
            raise SystemExit("norm: Whale-VAD front end is not demean + trig without log")


def _fdy_modules(net):
    return [m for m in net.stem.modules() if type(m).__name__ == "FDYConv2d"]


def _fit(r: torch.Tensor, like: torch.Tensor) -> torch.Tensor:
    return r.expand_as(like) if r.shape[0] == 1 and like.shape[0] != 1 else r


def record(net, feat: torch.Tensor, fz: set) -> dict:
    """The tile-wide averages of NAVE (FDY input means, attention outputs) on a reference input."""
    got, hooks = {}, []
    if "fdy" in fz:
        for i, m in enumerate(_fdy_modules(net)):
            hooks.append(m.att.register_forward_pre_hook(lambda _m, inp, i=i: got.__setitem__(("fdy", i), inp[0].detach())))
    if "attn" in fz:
        for i, blk in enumerate(net.blocks):
            hooks.append(blk.attn.register_forward_hook(lambda _m, _i, out, i=i: got.__setitem__(("attn", i), out.detach())))
    try:
        net(feat)
    finally:
        for h in hooks:
            h.remove()
    return got


@contextmanager
def replaced(net, rec: dict | None, fz: set):
    hooks = []
    if rec:
        if "fdy" in fz:
            for i, m in enumerate(_fdy_modules(net)):
                hooks.append(m.att.register_forward_pre_hook(lambda _m, inp, i=i: (_fit(rec[("fdy", i)], inp[0]),)))
        if "attn" in fz:
            for i, blk in enumerate(net.blocks):
                hooks.append(blk.attn.register_forward_hook(lambda _m, _i, out, i=i: _fit(rec[("attn", i)], out)))
    try:
        yield
    finally:
        for h in hooks:
            h.remove()


def frame_probs(ad, x: torch.Tensor, ref: torch.Tensor | None, fz: set) -> torch.Tensor:
    """(B, frames, 3) probabilities of a frame model with the frozen statistics fz taken from ref ((B or 1, n))."""
    parts = []
    with torch.no_grad():
        for s, e in ad.tiles(x.shape[1]):
            seg = x[:, s:e].to(ad.device, torch.float32)
            rseg = None if ref is None else ref[:, s:e].to(ad.device, torch.float32)
            if ad.kind == "nave":
                feat = nave_feat(ad.front, seg, rseg, fz)
                rec = record(ad.net, nave_feat(ad.front, rseg), fz) if rseg is not None and fz & GLOBAL else None
                with replaced(ad.net, rec, fz):
                    p = ad.head(feat)
            else:
                p = ad.head(wvad_feat(ad.front, seg, rseg, fz))
            parts.append((s, p))
    return ad.stitch(parts)


class YoloImages:
    """The baseline's window image (preprocess_data.create_chunk_spectrogram) with optional frozen scaling."""

    def __init__(self, ad):
        import scipy.signal
        self.sig = scipy.signal
        _, cfg = adapters._baseline_spec()
        self.fs, self.win, self.hop, self.nfft = cfg["desired_fs"], cfg["win_len"], cfg["hop_len"], cfg["nfft"]
        self.sos = scipy.signal.iirfilter(20, [5, 124], rp=None, rs=None, btype="band", analog=False, ftype="butter",
                                          output="sos", fs=self.fs)
        self.ad = ad

    def chunk(self, audio: np.ndarray, w0: float) -> np.ndarray:
        s = int(round(w0 * SR))
        c = np.asarray(audio[s:s + self.ad.win_n], dtype=np.float32)
        return np.pad(c, (0, self.ad.win_n - len(c))) if len(c) < self.ad.win_n else c

    def sxx(self, chunk: np.ndarray) -> np.ndarray:
        c = self.sig.sosfilt(self.sos, chunk)
        _, _, s = self.sig.spectrogram(c, fs=self.fs, window="hann", nperseg=self.win, noverlap=self.win - self.hop,
                                       nfft=self.nfft, detrend=False, return_onesided=True, scaling="density",
                                       axis=-1, mode="magnitude")
        return 1 - s

    def gray(self, audio: np.ndarray, w0: float, ref: np.ndarray | None = None) -> np.ndarray:
        s = self.sxx(self.chunk(audio, w0))
        r = s if ref is None else self.sxx(self.chunk(ref, w0))
        lo, per = r.min(), np.percentile(r.flatten(), 98)
        s = (s - lo) / (per - lo)
        s[s > 1] = 1
        if ref is not None:
            s[s < 0] = 0
        return np.ascontiguousarray(np.flipud(np.array(s * 255, dtype=np.uint8)))

    def score(self, audios: np.ndarray, refs: np.ndarray | None, box: adapters.Box) -> np.ndarray:
        ad, best = self.ad, np.zeros(len(audios))
        with torch.no_grad():
            for w0 in ad.windows_for(box, audios.shape[1]):
                grays = [self.gray(a, w0, None if refs is None else refs[min(j, len(refs) - 1)]) for j, a in enumerate(audios)]
                s = ad.window_score(ad.raw(ad.to_input(grays)), box, w0).float().cpu().numpy()
                best = np.maximum(best, s)
        return best

    def detections(self, audio: np.ndarray, ref: np.ndarray | None, conf: float = 0.01) -> list[dict]:
        """As YoloAdapter.detections, with the image scaled by ref's statistics."""
        from ultralytics.utils import ops
        ad, rows = self.ad, []
        with torch.no_grad():
            for w0 in ad.window_starts(len(audio)):
                raw = ad.raw(ad.to_input([self.gray(audio, w0, ref)]))
                det = ops.non_max_suppression(raw, conf, 0.7, agnostic=True, max_det=300, nc=len(ad.net.names))[0]
                for x0, y0, x1, y1, c, k in det.cpu().numpy():
                    rows.append({"window": w0, "cls": ad.net.names[int(k)], "conf": float(c),
                                 "t0": float(ad.pixel_time(x0, w0)), "t1": float(ad.pixel_time(x1, w0)),
                                 "f0": float(max(ad.pixel_freq(y1), 0)), "f1": float(min(ad.pixel_freq(y0), ad.F_TOP))})
        return rows


def load_models(a) -> dict:
    ads = {}
    for m in a.models:
        ad = adapters.load(m, a.device, a.test)
        if m == "yolo":
            ad.frozen = YoloImages(ad)
        else:
            check_front(ad)
        ads[m] = ad
    return ads


def score(ad, m: str, audio: np.ndarray, ref: np.ndarray | None, box: adapters.Box, fz: set) -> np.ndarray:
    """Event score (as adapters) of clips (B, n); fz empty and ref None gives the model's own score."""
    if m == "yolo":
        return ad.score(audio, box) if not fz else ad.frozen.score(audio, ref, box)
    p = frame_probs(ad, torch.from_numpy(np.asarray(audio, np.float32)),
                    None if ref is None else torch.from_numpy(np.asarray(ref, np.float32)), fz)
    f0, f1 = adapters.frame_span(box, p.shape[1])
    return p[:, f0:f1, box.ci].mean(1).float().cpu().numpy()


def self_check(ad, m: str, x: np.ndarray, box: adapters.Box) -> None:
    """The re-implementations reproduce the model: frozen to its own statistics = the model's own score."""
    x32 = np.asarray(x, np.float32)[None]
    if m == "yolo":
        own = ad.score(x32, box)
        imgs = [ad.frozen.gray(x32[0], w0) for w0 in ad.windows_for(box)]
        if not all(np.array_equal(g, ad.image(x32[0], w0)) for g, w0 in zip(imgs, ad.windows_for(box))):
            raise SystemExit("norm: YOLO image re-implementation differs from the baseline's")
    else:
        own = ad.score(torch.from_numpy(x32).to(ad.device), box)
        seg = torch.from_numpy(x32[:, :int(ad.seg_s * SR)]).to(ad.device)
        mine = nave_feat(ad.front, seg) if m == "nave" else wvad_feat(ad.front, seg)
        theirs = ad.features(seg, 0, seg.shape[1])
        if float((mine - theirs).abs().max()) > 1e-4:
            raise SystemExit(f"norm: {m} front-end re-implementation differs ({float((mine - theirs).abs().max()):.2e})")
    for v, fz in FREEZES[m].items():
        s = score(ad, m, x32, x32, box, fz)
        if abs(float(s[0]) - float(own[0])) > 1e-4:
            raise SystemExit(f"norm: {m} {v} frozen to its own statistics gives {float(s[0]):.5f}, the model {float(own[0]):.5f}")
    tag(f"self-check {m}: re-implementation matches (score {float(own[0]):.4f})")


# =============================================================================== W35

def hits(ev, ads):
    for r in ev.itertuples():
        hit = [m for m in ads if getattr(r, f"out_{m}", None) == "hit"]
        if hit:
            yield r, hit


def freeze(a) -> None:
    ev = events.load()
    ads = load_models(a)
    rows, checked = [], set()
    n = sum(1 for _ in hits(ev, ads))
    timer = common.Timer("freeze", 60)
    for i, (r, hit) in enumerate(hits(ev, ads), 1):
        c = events.clip(r, "orig")
        x, b, box = c["audio"], c["background"], c["box"]
        mods = np.stack([x * context.envelope(box, len(x), g) for g in LEVELS]).astype(np.float32)
        x32 = np.asarray(x, np.float32)
        for m in hit:
            ad = ads[m]
            if m not in checked:
                self_check(ad, m, x, box)
                checked.add(m)
            base = score(ad, m, np.stack([x32, np.asarray(b, np.float32)]), None, box, set())
            res = {"normal": score(ad, m, mods, None, box, set())}
            for v, fz in FREEZES[m].items():
                res[v] = score(ad, m, mods, x32[None], box, fz)
            den = base[0] - base[1]
            for v, sc in res.items():
                for g, s in zip(LEVELS, sc):
                    rows.append({"event_id": r.event_id, "model": m, "cls": r.cls, "category": r.category,
                                 "level_db": g, "variant": v, "score": float(s), "score_orig": float(base[0]),
                                 "score_bg": float(base[1]),
                                 "retention": float((s - base[1]) / den) if abs(den) > 1e-6 else np.nan})
        timer.tick(i, n, r.event_id)
    T = pd.DataFrame(rows)
    common.save_table(T, "norm_freeze")
    summary_freeze(T)


def restored(T: pd.DataFrame, m: str, v: str, level: float = 10.0) -> tuple[float, float, float]:
    med = T[(T.model == m) & (T.level_db == level)].groupby("variant").retention.median()
    n0, f = float(med.get("normal", np.nan)), float(med.get(v, np.nan))
    return n0, f, (f - n0) / (1 - n0) if 1 - n0 > 1e-6 else np.nan


def summary_freeze(T: pd.DataFrame) -> None:
    pd.set_option("display.width", 200)
    tag("W35, median retention of hits with a louder context, normal and frozen statistics:\n"
        + T.pivot_table(index=["model", "variant"], columns="level_db", values="retention", aggfunc="median").round(3).to_string()
        + "\n  hits per model: " + ", ".join(f"{m} {T[T.model == m].event_id.nunique()}" for m in MODELS if m in set(T.model)))
    msg = []
    for m, v, name in (("yolo", "input", "(a) YOLO scale"), ("whalevad", "input", "(b) Whale-VAD demean"),
                       ("nave", "input", "(c) NAVE input"), ("nave", "input+global", "(c) NAVE input+global")):
        if m in set(T.model):
            n0, f, share = restored(T, m, v)
            msg.append(f"{name}: {n0:.2f} -> {f:.2f}, restored {share:.2f}, change {f - n0:+.2f}")
    tag("W35 at +10 dB: " + "; ".join(msg))


def depth(a) -> None:
    ev = events.load()
    ads = {m: ad for m, ad in load_models(a).items() if m != "yolo"}
    rows = []
    n = sum(1 for _ in hits(ev, ads))
    timer = common.Timer("depth", 60)
    for i, (r, hit) in enumerate(hits(ev, ads), 1):
        c = events.clip(r, "orig")
        x, box = c["audio"], c["box"]
        audio = np.stack([x] + [x * context.envelope(box, len(x), g) for g in LEVELS]).astype(np.float32)
        for m in hit:
            ad = ads[m]
            feats = ad.depth_features(torch.from_numpy(audio).to(ad.device))
            for d, f in feats.items():
                f0, f1 = adapters.frame_span(box, f.shape[1])
                fo = f[0, f0:f1].double()
                for j, g in enumerate(LEVELS, 1):
                    fm = f[j, f0:f1].double()
                    rows.append({"event_id": r.event_id, "model": m, "cls": r.cls, "depth": d, "level_db": g,
                                 "rel_change": float((fm - fo).norm() / fo.norm().clamp_min(1e-12))})
        timer.tick(i, n, r.event_id)
    T = pd.DataFrame(rows)
    common.save_table(T, "norm_depth")
    pd.set_option("display.width", 200)
    order = {"whalevad": adapters.WVAD_DEPTHS, "nave": adapters.NAVE_DEPTHS}
    t = T.pivot_table(index=["model", "depth"], columns="level_db", values="rel_change", aggfunc="median")
    t = t.iloc[sorted(range(len(t)), key=lambda k: (t.index[k][0], order[t.index[k][0]].index(t.index[k][1])))]
    tag("W35 (d), change of the event frames' features (norm of the difference / norm), median over hits:\n"
        + t.round(3).to_string())


def pick_example(T: pd.DataFrame) -> str | None:
    t = T[(T.level_db == 10.0) & (T.variant == "normal")]
    per = t.pivot_table(index="event_id", columns="model", values="retention")
    cls = t.drop_duplicates("event_id").set_index("event_id").cls
    full = per.dropna()
    if full.empty:
        full = per[per.notna().sum(1) == per.notna().sum(1).max()]
    for pool in (full[cls.reindex(full.index) == "bp"], full):
        if len(pool):
            mean = pool.mean(1)
            return str((mean - mean.median()).abs().idxmin())
    return None


def example(a) -> None:
    T = common.load_table("norm_freeze")
    eid = pick_example(T)
    if eid is None:
        raise SystemExit("norm example: no event")
    ev = events.load()
    r = next(e for e in ev.itertuples() if str(e.event_id) == eid)
    ads = load_models(a)
    c = events.clip(r, "orig")
    x, box = c["audio"], c["box"]
    loud = x * context.envelope(box, len(x), 10.0)
    out = {"event_id": eid, "cls": r.cls, "t0": box.t0, "t1": box.t1, "f0": box.f0, "f1": box.f1,
           "spec_orig": common.power_db(x).astype(np.float32), "spec_loud": common.power_db(loud).astype(np.float32)}
    x32, l32 = np.asarray(x, np.float32), np.asarray(loud, np.float32)
    for m, ad in ads.items():
        if m == "yolo":
            ws = ad.windows_for(box)
            w0 = min(ws, key=lambda w: abs(box.centre - (w + ad.WIN_S / 2)))
            out.update(yolo_w0=w0, yolo_orig=ad.frozen.gray(x32, w0), yolo_loud=ad.frozen.gray(l32, w0),
                       yolo_loud_frozen=ad.frozen.gray(l32, w0, x32))
            for k, (aud, ref) in {"orig": (x32, None), "loud": (l32, None), "frozen": (l32, x32)}.items():
                tr = np.zeros(len(x32) // 5, np.float32)
                t = np.arange(len(tr)) * common.FRAME_HOP_S
                for d in (ad.frozen.detections(aud, ref) if ref is not None else ad.detections(aud)):
                    if d["cls"] == r.cls:
                        sel = (t >= d["t0"]) & (t < d["t1"])
                        tr[sel] = np.maximum(tr[sel], d["conf"])
                out[f"trace_yolo_{k}"] = tr
        else:
            fz = FREEZES[m]["input+global" if m == "nave" else "input"]
            ci = CLASSES.index(r.cls)
            p = frame_probs(ad, torch.from_numpy(np.stack([x32, l32])), None, set()).float().cpu().numpy()
            pf = frame_probs(ad, torch.from_numpy(l32[None]), torch.from_numpy(x32[None]), fz).float().cpu().numpy()
            out[f"trace_{m}_orig"], out[f"trace_{m}_loud"], out[f"trace_{m}_frozen"] = p[0, :, ci], p[1, :, ci], pf[0, :, ci]
    common.ensure(OUT)
    np.savez_compressed(OUT / "example.npz", **out)
    tag(f"example {eid} ({r.cls}) -> {OUT / 'example.npz'}")


# =============================================================================== W36 (a)

def logit(X: np.ndarray, y: np.ndarray, iters: int = 50) -> tuple[np.ndarray, np.ndarray]:
    """Logistic regression by Newton steps: coefficients and their standard errors (inverse Hessian)."""
    b = np.zeros(X.shape[1])
    for _ in range(iters):
        p = 1 / (1 + np.exp(-np.clip(X @ b, -30, 30)))
        H = X.T @ (X * (p * (1 - p))[:, None]) + 1e-8 * np.eye(X.shape[1])
        step = np.linalg.solve(H, X.T @ (y - p))
        b += step
        if np.abs(step).max() < 1e-8:
            break
    p = 1 / (1 + np.exp(-np.clip(X @ b, -30, 30)))
    H = X.T @ (X * (p * (1 - p))[:, None]) + 1e-8 * np.eye(X.shape[1])
    return b, np.sqrt(np.diag(np.linalg.inv(H)))


def bp_neighbours(lab: pd.DataFrame, lo: float = 2.0, hi: float = 15.0) -> pd.Series:
    c = (lab.start_s + lab.end_s) / 2
    out = pd.Series(0, index=lab.index)
    for _, g in lab.groupby(["dataset", "filename"]):
        v = c[g.index].to_numpy()
        d = np.abs(v[:, None] - v[None, :])
        out[g.index] = ((d >= lo) & (d <= hi)).sum(1)
    return out


def trains(a) -> None:
    W = common.load_table("labels_wide_loso", phase=1)
    b = W[W.cls == "bp"].copy()
    b["n_nb"] = bp_neighbours(b)
    b = b[np.isfinite(b.snr_db)]
    sites = sorted(b.dataset.unique())
    rows, bins = [], []
    for m in MODELS:
        col = f"hit_{m}"
        if col not in b:
            continue
        y = b[col].astype(float).to_numpy()
        X = np.column_stack([np.ones(len(b)), b.n_nb, b.snr_db] + [(b.dataset == s).astype(float) for s in sites[1:]])
        coef, se = logit(X, y)
        rows.append({"model": m, "n": len(b), "coef_n_nb": coef[1], "se_n_nb": se[1], "lo": coef[1] - 1.96 * se[1],
                     "hi": coef[1] + 1.96 * se[1], "coef_snr": coef[2], "hit_rate": float(y.mean())})
        g = b.assign(nb=np.minimum(b.n_nb, 5)).groupby("nb")
        for k, gg in g:
            bins.append({"model": m, "n_nb": int(k), "n": len(gg), "hit_rate": float(gg[col].mean()),
                         "snr_median": float(gg.snr_db.median())})
    T, B = pd.DataFrame(rows), pd.DataFrame(bins)
    common.save_table(T, "norm_trains_dev")
    common.save_table(B, "norm_trains_dev_bins")
    pd.set_option("display.width", 200)
    tag(f"W36 (a), {len(b)} dev BP labels, other BP labels 2 to 15 s away (median {b.n_nb.median():.0f}):\n"
        + T.round(4).to_string(index=False)
        + "\nhit rate by number of neighbours (5 = 5 or more):\n"
        + B.pivot_table(index="n_nb", columns="model", values="hit_rate").round(3).join(
            B.drop_duplicates("n_nb").set_index("n_nb")[["n", "snr_median"]]).to_string())
    split(b, sites)


def split(b: pd.DataFrame, sites: list) -> None:
    """Exploratory, after the W36 run (not pre-registered): neighbours 2 to 5 s and 5 to 15 s away counted
    separately, and the 5 to 15 s count among labels without another BP label within 5 s (close pulses can merge
    into one detection that misses the IoU match). Table norm_trains_dev_split."""
    b = b.assign(n_close=bp_neighbours(b, 2.0, 5.0), n_far=bp_neighbours(b, 5.0, 15.0),
                 alone=bp_neighbours(b, 0.0, 5.0) == 1)
    rows = []
    for m in MODELS:
        if f"hit_{m}" not in b:
            continue
        for name, d, cols in (("all labels", b, ["n_close", "n_far"]), ("none within 5 s", b[b.alone], ["n_far"])):
            X = np.column_stack([np.ones(len(d))] + [d[c] for c in cols] + [d.snr_db]
                                + [(d.dataset == s).astype(float) for s in sites[1:]])
            coef, se = logit(X, d[f"hit_{m}"].astype(float).to_numpy())
            for j, c in enumerate(cols, 1):
                rows.append({"model": m, "labels": name, "n": len(d), "count": c, "coef": coef[j],
                             "lo": coef[j] - 1.96 * se[j], "hi": coef[j] + 1.96 * se[j]})
    S = pd.DataFrame(rows)
    common.save_table(S, "norm_trains_dev_split")
    tag("W36 (a), exploratory split (close: 2 to 5 s, far: 5 to 15 s):\n" + S.round(3).to_string(index=False))


# =============================================================================== W36 (b, c)

def paste(x: np.ndarray, bg: np.ndarray, call, cut, p_call: float, dur: float, centre: float, ratio: float) -> None:
    """Add a cut-out (aivis.phase2.context.cutout) at call / noise `ratio` of the background's own band noise."""
    lo, hi = float(call.low_frequency), float(call.high_frequency)
    gain = np.sqrt(ratio * p1.band_noise(bg, lo, hi) / p_call)
    at = int(round((centre - dur / 2 - stimuli.PAD_S) * SR))
    s0, e0 = max(at, 0), min(at + len(cut), len(x))
    if e0 > s0:
        x[s0:e0] += gain * cut[s0 - at:e0 - at]


def make(a) -> None:
    if (OUT / "manifest.parquet").exists() and not a.force:
        tag("make: done")
        return
    calls, bgs = stimuli.calls_and_backgrounds(a)
    bp = calls[calls.cls == "bp"].reset_index(drop=True)
    pool = bp[(bp.end_s - bp.start_s) <= NB_MAX_S]
    if len(pool) < 3:
        raise SystemExit(f"norm make: only {len(pool)} BP probe calls of at most {NB_MAX_S} s")
    common.ensure(CLIPS)
    w = p1.Writer(CLIPS, CLIP_S)
    rng = np.random.default_rng(a.seed)
    cache = {}

    def cut_of(r):
        if r.label_id not in cache:
            cache[r.label_id] = context.cutout(r)
        return cache[r.label_id]

    for t in bp.itertuples():
        cand = bgs[bgs.dataset == t.dataset]
        if cand.empty:
            continue
        b = cand.iloc[int(rng.integers(len(cand)))]
        bg = p1.read(b.split, b.dataset, b.filename, float(b.t0), CLIP_S)
        others = pool[pool.label_id != t.label_id]
        nbs = list(others.sample(max(KS), replace=len(others) < max(KS), random_state=int(rng.integers(1 << 31))).itertuples())
        cut_t, _, p_t, dur_t = cut_of(t)
        for snr in TRAIN_SNRS:
            ratio = 10 ** (snr / 10)
            x0 = bg.copy()
            paste(x0, bg, t, cut_t, p_t, dur_t, CENTRE_S, ratio)
            meta = dict(call_id=int(t.label_id), cls="bp", fine=t.fine, site=t.dataset, snr=snr,
                        call_t0=CENTRE_S - dur_t / 2, call_t1=CENTRE_S + dur_t / 2)
            ref = (p1.BASE_TIME + pd.Timedelta(seconds=w.n * 1000)).strftime("%Y-%m-%dT%H-%M-%S") + "_000.wav"
            w.add(x0, k=0, nb_level="none", ref=ref, neighbours="", **meta)
            for lvl, db in NB_LEVELS.items():
                for k in KS[1:]:
                    x = bg.copy()
                    for pl, r in zip(PLACES[:k], nbs[:k]):
                        cut_n, _, p_n, dur_n = cut_of(r)
                        paste(x, bg, r, cut_n, p_n, dur_n, CENTRE_S + pl, ratio * 10 ** (db / 10))
                    x += x0 - bg                      # the target: the same samples as in the k = 0 clip
                    w.add(x, k=k, nb_level=lvl, ref=ref,
                          neighbours=",".join(f"{r.label_id}@{pl:+.1f}" for pl, r in zip(PLACES[:k], nbs[:k])), **meta)
    man = pd.DataFrame(w.rows)
    if not (man[man.k == 0].filename == man[man.k == 0].ref).all():
        raise SystemExit("norm make: reference names do not match the k = 0 clips")
    man.to_parquet(OUT / "manifest.parquet")
    tag(f"make: {len(man)} clips ({man.call_id.nunique()} targets) -> {CLIPS}")


def run(a) -> None:
    man = pd.read_parquet(OUT / "manifest.parquet")
    if a.limit:
        keep = man.call_id.drop_duplicates().head(a.limit)
        man = man[man.call_id.isin(keep)]
    runs = OUT / "runs"
    common.ensure(runs)
    ads = load_models(a)

    def load(names):
        return np.stack([sf.read(str(CLIPS / f), dtype="float32")[0] for f in names])

    for m, ad in ads.items():
        thr = stimuli.model_thresholds(m)
        for v in ("normal",) + TRAIN_FREEZES[m]:
            out = runs / f"{m}_{v.replace('+', '_')}.parquet"
            if out.exists() and not a.force:
                tag(f"run {m} {v}: done")
                continue
            sub = man if v == "normal" else man[man.k > 0]
            fz = set() if v == "normal" else FREEZES[m][v]
            rows = []
            timer = common.Timer(f"run {m} {v}", 120)
            for i in range(0, len(sub), a.batch):
                chunk = sub.iloc[i:i + a.batch]
                audio = load(chunk.filename)
                refs = None if v == "normal" else load(chunk.ref)
                if m == "yolo":
                    dets = None if refs is None else [ad.frozen.detections(x, r) for x, r in zip(audio, refs)]
                    rows += stimuli.yolo_rows(ad, audio, chunk, thr, dets)
                else:
                    P = frame_probs(ad, torch.from_numpy(audio), None if refs is None else torch.from_numpy(refs), fz)
                    rows += stimuli.frame_rows(P.float().cpu().numpy(), chunk, thr)
                timer.tick(min(i + a.batch, len(sub)), len(sub))
            t = pd.DataFrame(rows).assign(model=m, variant=v)
            t.to_parquet(out)
            tag(f"run {m} {v}: {len(t)} clips, thresholds {thr}")


def report(a) -> None:
    man = pd.read_parquet(OUT / "manifest.parquet")
    parts = [pd.read_parquet(f) for f in sorted((OUT / "runs").glob("*.parquet"))]
    if not parts:
        raise SystemExit("no model runs (python -m aivis.phase2.norm run)")
    R = man.merge(pd.concat(parts, ignore_index=True), on="filename")
    # frozen to the k = 0 clip's own statistics is the normal run for k = 0
    base = R[(R.k == 0) & (R.variant == "normal")]
    R = pd.concat([R] + [base[base.model == m].assign(variant=v) for m in MODELS if m in set(R.model)
                         for v in TRAIN_FREEZES[m]], ignore_index=True)
    R["detected"] = R.det_bp.astype(bool)
    common.save_table(R, "norm_trains")
    k0 = R[R.k == 0].groupby(["model", "variant"]).detected.mean()
    rows = []
    for (m, v, lvl, k), g in R[R.k > 0].groupby(["model", "variant", "nb_level", "k"]):
        rows.append({"model": m, "variant": v, "nb_level": lvl, "k": k, "detected": g.detected.mean(),
                     "k0": k0.get((m, v), np.nan)})
    S = pd.DataFrame(rows)
    S["change"] = S.detected - S.k0
    pd.set_option("display.width", 200)
    tag("W36 (b, c), detection of the target pooled over the SNRs, change against k = 0:\n"
        + S.pivot_table(index=["model", "variant", "nb_level"], columns="k", values="change").round(3).to_string()
        + "\n  k = 0: " + ", ".join(f"{m} {v} {d:.2f}" for (m, v), d in k0.items()))
    msg = []
    six = S[S.k == 6].set_index(["model", "variant", "nb_level"]).change
    if ("nave", "normal", "louder") in six.index:
        msg.append(f"(b) NAVE 6 louder {six[('nave', 'normal', 'louder')]:+.2f}")
    eq = S[(S.k == 6) & (S.variant == "normal") & (S.nb_level == "equal")]
    if len(eq):
        msg.append("6 equal " + ", ".join(f"{r.model} {r.change:+.2f}" for r in eq.itertuples()))
    if ("nave", "input+global", "louder") in six.index and ("nave", "normal", "louder") in six.index:
        n0, f = six[("nave", "normal", "louder")], six[("nave", "input+global", "louder")]
        msg.append(f"(c) NAVE frozen {f:+.2f} against {n0:+.2f}" + (f", loss kept {f / n0:.2f}" if n0 < 0 else ""))
    if msg:
        tag("W36: " + "; ".join(msg))


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("step", choices=["freeze", "depth", "example", "trains", "make", "run", "report", "all"])
    p.add_argument("--models", nargs="+", default=list(MODELS), choices=list(MODELS))
    p.add_argument("--calls-per-class", type=int, default=40)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--limit", type=int, help="test: at most this many targets")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="auto")
    p.add_argument("--force", action="store_true")
    p.add_argument("--test", action="store_true")
    a = p.parse_args(argv)
    a.device = common.device(a.device)
    steps = ["trains", "freeze", "depth", "example", "make", "run", "report"] if a.step == "all" else [a.step]
    fns = {"freeze": freeze, "depth": depth, "example": example, "trains": trains, "make": make, "run": run,
           "report": report}
    for s in steps:
        fns[s](a)


if __name__ == "__main__":
    main()
