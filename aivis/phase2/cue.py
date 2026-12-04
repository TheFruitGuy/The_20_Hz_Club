"""What the 26 Hz cue is (ai-interactions/preregistration.md W64 to W68, W72, 29.11.2026; W78, W79, 30.11.2026).

    python -m aivis.phase2.cue tail --device cuda         # W64: the D-call's own energy at 24 to 28 Hz?
    python -m aivis.phase2.cue ablate --device cuda       # W65: NAVE's Z-tone channels switched off
    python -m aivis.phase2.cue puzzle --device cuda       # W66: where the extra 2019/20 D detections of F2 come from
    python -m aivis.phase2.cue puzzle2 --device cuda      # W68: the part below 15 Hz, leave one band out
    python -m aivis.phase2.cue puzzle2 --models whalevad yolo --device cuda    # W72: the same for the other models
    python -m aivis.phase2.cue retrained --device cuda    # W67: NAVE retrained without the cue (aivis.phase2.train_band)
    python -m aivis.phase2.cue artefact --device cuda     # W78: does the flattened band itself raise the D output?
    python -m aivis.phase2.cue retrained --variant trans --device cuda    # W79: retrained with the band transplanted
    python -m aivis.phase2.cue artefact --rungs trans --device cuda       # W78 measure for the W79 seeds
    python -m aivis.phase2.cue sites                      # W80, W81: per site D F1, the extra D false alarms (CPU)
    python -m aivis.phase2.cue cooccur [--train]          # W82: chorus and D labels per minute (CPU)
    python -m aivis.phase2.cue lowtail                    # W83: D labels reaching into the band against the rest (CPU)
    python -m aivis.phase2.cue figures                    # slides cu1 to cu8

Clips as in W48 (60 s, call at 37.5 s); scores are the D box score of the adapters; flattening is the W48 operation.
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
import torch

from .. import paths, predict
from ..phase1 import probes as p1
from . import common, lecture, shortcut
from .common import CLASSES, CLIP_S, GRID_FREQS, say

OUT = common.ROOT / "cue"
Z_BAND, CTRL_BAND = lecture.Z_BAND, lecture.CTRL_BAND
N_TAIL, AROUND, LOW_BAND, ABOVE_BAND, FLANK_S = 300, (3.0, 8.0), (10.0, 14.0), (30.0, 34.0), 2.0
N_TONE_CH, N_RANDOM_SETS, TONE_SNR, N_BG = 8, 20, 10.0, 20
N_PUZZLE, PUZZLE_SHIFT = 1000, 0.6
PUZZLE_BANDS = {"whole": None, "35_125": (35.0, 125.0), "15_35": (15.0, 35.0)}
SEEDS = (0, 1, 42, 666, 1337)


def tag(msg):
    say("cue", msg)


def band_mask(lo: float, hi: float) -> np.ndarray:
    return (GRID_FREQS >= lo) & (GRID_FREQS <= hi)


def flatten_when(x: np.ndarray, band: tuple[float, float], spans: list[tuple[float, float]]) -> np.ndarray:
    """The W48 flattening of a band, applied only within the given time spans (clip seconds)."""
    X = common.stft(torch.from_numpy(np.asarray(x, np.float64))[None])[0]
    mag = X.abs()
    ph = X / mag.clamp_min(1e-20)
    f = torch.from_numpy(GRID_FREQS)
    t = torch.from_numpy(common.grid_times(X.shape[1]))
    lo, hi = band
    sel = (f >= lo) & (f <= hi)
    side = ((f >= lo - lecture.SIDE_HZ) & (f < lo)) | ((f > hi) & (f <= hi + lecture.SIDE_HZ))
    new = mag.clone()
    new[sel] = mag[side].median(0).values[None].expand(int(sel.sum()), -1)
    on = torch.zeros_like(t, dtype=torch.bool)
    for a, b in spans:
        on |= (t >= a) & (t <= b)
    new = torch.where(sel[:, None] & on[None], new, mag)
    return common.istft((new * ph)[None], len(x))[0].numpy()


def rel(s0: float, s: float) -> float:
    return float((s0 - s) / max(s0, 1e-6))


# =============================================================================== W64 tail

def tail(a) -> None:
    from . import adapters
    from .gallery import spray_calls
    calls = spray_calls(N_TAIL if not a.quick else 6, a.seed)
    tag(f"W64: {len(calls)} D-calls")
    ad = adapters.load("nave", a.device)
    rows, prof = [], []
    timer = common.Timer("W64", 120)
    for i, r in enumerate(calls.itertuples()):
        x, box = lecture.label_clip(r)
        P = common.power_db(x)
        t = common.grid_times(P.shape[1])
        during = (t >= box.t0) & (t <= box.t1)
        around = (((t >= box.t0 - AROUND[1]) & (t <= box.t0 - AROUND[0]))
                  | ((t >= box.t1 + AROUND[0]) & (t <= box.t1 + AROUND[1])))
        rise = P[:, during].mean(1) - P[:, around].mean(1)
        prof.append(rise.astype(np.float32))
        xs = [x, lecture.flatten(x, Z_BAND, box), flatten_when(x, Z_BAND, [(box.t0, box.t1)]),
              flatten_when(x, Z_BAND, [(box.t0 - FLANK_S, box.t0), (box.t1, box.t1 + FLANK_S)])]
        sc = shortcut.scores(ad, "nave", xs, box)
        rz, rl, ra = (float(rise[band_mask(*b)].mean()) for b in (Z_BAND, LOW_BAND, ABOVE_BAND))
        rows.append({"label_id": int(r.label_id), "dataset": r.dataset, "fine": getattr(r, "fine", ""),
                     "snr_db": float(r.snr_db), "f0": box.f0, "f1": box.f1, "duration": box.t1 - box.t0,
                     "rise_z": rz, "rise_low": rl, "rise_above": ra, "excess": rz - rl, "score": float(sc[0]),
                     "drop_full": rel(sc[0], sc[1]), "drop_during": rel(sc[0], sc[2]), "drop_flanks": rel(sc[0], sc[3])})
        timer.tick(i + 1, len(calls))
    R = pd.DataFrame(rows)
    common.ensure(OUT)
    np.savez_compressed(OUT / "tail.npz", rise=np.stack(prof), freqs=GRID_FREQS, label_id=R.label_id.to_numpy(),
                        f0=R.f0.to_numpy(), f1=R.f1.to_numpy())
    common.save_table(R, "cue_tail")
    report_tail(R)


def report_tail(R: pd.DataFrame) -> None:
    from scipy.stats import spearmanr, wilcoxon
    if R.empty:
        return
    ex = R.excess.median()
    p = float(wilcoxon(R.rise_z - R.rise_low).pvalue) if len(R) >= 5 else np.nan
    rho = float(spearmanr(R.drop_full, R.rise_z).correlation) if len(R) >= 5 else np.nan
    tag(f"W64: rise during the call, median: 24-28 Hz {R.rise_z.median():+.2f} dB, 10-14 Hz {R.rise_low.median():+.2f} dB, "
        f"30-34 Hz {R.rise_above.median():+.2f} dB; excess {ex:+.2f} dB (p {p:.2g})")
    tag(f"W64: NAVE D-score drop, median: full {R.drop_full.median():.3f}, only during the call "
        f"{R.drop_during.median():.3f}, only the 2 s flanks {R.drop_flanks.median():.3f}; Spearman drop vs rise {rho:+.2f}")
    tag(f"W64 by box low edge (below 35 Hz / 35 Hz and above): excess {R[R.f0 < 35].excess.median():+.2f} / "
        f"{R[R.f0 >= 35].excess.median():+.2f} dB, drop {R[R.f0 < 35].drop_full.median():.3f} / "
        f"{R[R.f0 >= 35].drop_full.median():.3f} (n {int((R.f0 < 35).sum())} / {int((R.f0 >= 35).sum())})")
    a_ok, b_ok = ex < 1.0, rho < 0.3
    tag(f"W64 (a) excess below 1 dB: {'supported' if a_ok else 'not supported'}; (b) Spearman below 0.3: "
        f"{'supported' if b_ok else 'not supported'}{'; refuted (the call own low end)' if (ex >= 1 and rho >= 0.3) else ''}")


# =============================================================================== W65 ablate

def block1_acts(ad, xs: list[np.ndarray]) -> np.ndarray:
    out = []
    for i in range(0, len(xs), 8):
        X = lecture.to_t(np.stack(xs[i:i + 8]), ad)
        with torch.no_grad():
            _, acts = lecture.run_layers(ad, ad.features(X, 0, X.shape[1]), grad=False)
        out.append(acts["block1"].float().cpu().numpy())
    return np.concatenate(out)


class Ablate:
    """Forward hook on NAVE's block 1 that sets the given channels to fixed values."""

    def __init__(self, ad, chans: np.ndarray, values: np.ndarray):
        self.ad, self.chans, self.values, self.h = ad, torch.as_tensor(chans), torch.as_tensor(values), None

    def __enter__(self):
        def hook(_m, _i, out):
            out = out.clone()
            out[..., self.chans.to(out.device)] = self.values.to(out.device, out.dtype)
            return out
        self.h = self.ad.net.blocks[0].register_forward_hook(hook)
        return self

    def __exit__(self, *exc):
        self.h.remove()


def ablate(a) -> None:
    from . import adapters
    ad = adapters.load("nave", a.device)
    bgs = lecture.background_pool(N_BG if not a.quick else 3, CLIP_S, a.seed)
    tones = {k: lecture.stimulus(k) for k in ("26 Hz tone", "102 Hz tone")}
    A0 = block1_acts(ad, bgs)
    T = A0.shape[1]
    mid = slice(int(T * (0.5 - lecture.TONE_S / 2 / CLIP_S)), int(T * (0.5 + lecture.TONE_S / 2 / CLIP_S)))
    A26 = block1_acts(ad, [lecture.insert(b, *tones["26 Hz tone"], TONE_SNR) for b in bgs])
    A102 = block1_acts(ad, [lecture.insert(b, *tones["102 Hz tone"], TONE_SNR) for b in bgs])
    diff = (A26[:, mid] - A102[:, mid]).mean((0, 1))
    C = len(diff)
    zch = np.argsort(-diff)[:N_TONE_CH]
    mean = A0.mean((0, 1))
    rng = np.random.default_rng(a.seed)
    others = np.setdiff1d(np.arange(C), zch)
    sets = {"none": np.array([], int), "z_tone": zch}
    for k in range(N_RANDOM_SETS if not a.quick else 3):
        sets[f"random{k:02d}"] = rng.choice(others, N_TONE_CH, replace=False)
    tag(f"W65: block 1 has {C} channels; Z-tone channels {zch.tolist()} (26 minus 102 Hz response "
        f"{np.round(diff[zch], 3).tolist()}, median channel {np.median(diff):.3f})")
    L = lecture.select_labels(lecture.N_PER_CLASS, a.seed)
    D, Z = L[L.cls == "d"], L[L.cls == "bmabz"]
    if a.quick:
        D, Z = D.head(4), Z.head(4)
    dclips = [(lambda r: (lambda xb: (xb[1], [xb[0], lecture.flatten(xb[0], Z_BAND, xb[1]),
                                               shortcut.remove_call(xb[0], xb[1])]))(lecture.label_clip(r)))(r)
              for r in D.itertuples()]
    zclips = [lecture.label_clip(r) for r in Z.itertuples()]
    rows = []
    timer = common.Timer("W65", 120)
    for j, (name, ch) in enumerate(sets.items()):
        ctx = Ablate(ad, ch, mean[ch]) if len(ch) else None
        if ctx:
            ctx.__enter__()
        try:
            for (box, xs), r in zip(dclips, D.itertuples()):
                sc = shortcut.scores(ad, "nave", xs, box)
                rows.append({"set": name, "kind": "d", "label_id": int(r.label_id), "score": float(sc[0]),
                             "score_flat": float(sc[1]), "score_nocall": float(sc[2])})
            for (x, box), r in zip(zclips, Z.itertuples()):
                sc = shortcut.scores(ad, "nave", [x], box)
                rows.append({"set": name, "kind": "bmabz", "label_id": int(r.label_id), "score": float(sc[0])})
        finally:
            if ctx:
                ctx.__exit__(None, None, None)
        timer.tick(j + 1, len(sets), name)
    R = pd.DataFrame(rows)
    R.attrs = {}
    common.ensure(OUT)
    np.savez_compressed(OUT / "ablate.npz", diff=diff, z_tone=zch, mean=mean,
                        **{f"set|{k}": v for k, v in sets.items()})
    common.save_table(R, "cue_ablate")
    report_ablate(R)


def ablate_summary(R: pd.DataFrame) -> pd.DataFrame:
    base_z = R[(R.set == "none") & (R.kind == "bmabz")].set_index("label_id").score
    rows = []
    for name, g in R.groupby("set"):
        d = g[g.kind == "d"]
        z = g[g.kind == "bmabz"].set_index("label_id").score
        zz = ((base_z - z.reindex(base_z.index)) / base_z.clip(lower=1e-6)).median() if len(z) else np.nan
        rows.append({"set": name, "chorus": float(((d.score - d.score_flat) / d.score.clip(lower=1e-6)).median()),
                     "call": float(((d.score - d.score_nocall) / d.score.clip(lower=1e-6)).median()),
                     "d_score": float(d.score.median()), "z_drop": float(zz)})
    return pd.DataFrame(rows)


def report_ablate(R: pd.DataFrame) -> None:
    S = ablate_summary(R).set_index("set")
    tag("W65 per set (median relative drops):\n" + S.round(4).to_string())
    if not {"none", "z_tone"} <= set(S.index):
        return
    n, z = S.loc["none"], S.loc["z_tone"]
    rnd = S[S.index.str.startswith("random")]
    beat = int((z.chorus < rnd.chorus).sum())
    tag(f"W65 (a) Z score lost with the Z-tone channels off: {z.z_drop:.3f} (0.20 or more): "
        f"{'supported' if z.z_drop >= 0.2 else 'not supported'}")
    tag(f"W65 (b) chorus effect {n.chorus:.3f} -> {z.chorus:.3f} (half or less), below {beat} of {len(rnd)} random sets "
        f"(19 of 20): {'supported' if (z.chorus <= 0.5 * n.chorus and beat >= 0.95 * len(rnd)) else 'not supported'}"
        f"{'; refuted' if z.chorus >= 0.75 * n.chorus else ''}")
    ch = abs(z.call - n.call) / max(abs(n.call), 1e-9)
    tag(f"W65 (c) call effect {n.call:.3f} -> {z.call:.3f} (change below a quarter): "
        f"{'supported' if ch < 0.25 else 'not supported'}")


# =============================================================================== W66 puzzle

def puzzle(a) -> None:
    from . import adapters
    ad = adapters.load("nave", a.device)
    clips = shortcut.eval_clips(N_PUZZLE if not a.quick else 2, a.seed)
    tag(f"W66: {len(clips)} clips")
    rows = []
    timer = common.Timer("W66", 120)
    for j, (site, fn, t0) in enumerate(clips):
        x = common.read("evaluation", site, fn, t0, CLIP_S)
        xs = [x] + [p1.ssb_shift(x, PUZZLE_SHIFT) if b is None else shortcut.shift_band(x, PUZZLE_SHIFT, b)
                    for b in PUZZLE_BANDS.values()]
        evs = shortcut.clip_events(ad, "nave", xs, shortcut.thresholds("nave", site))
        for cond, ev in zip(["original", *PUZZLE_BANDS], evs):
            for c in CLASSES:
                rows.append({"clip": j, "dataset": site, "condition": cond, "cls": c,
                             "events": int(sum(e[2] == c for e in ev))})
        timer.tick(j + 1, len(clips))
    R = pd.DataFrame(rows)
    common.save_table(R, "cue_puzzle")
    report_puzzle(R, a.seed)


def puzzle_gains(R: pd.DataFrame, cls: str, seed: int = 0) -> dict:
    g = R[R.cls == cls].pivot_table(index="clip", columns="condition", values="events", aggfunc="sum").fillna(0)
    conds = [c for c in PUZZLE_BANDS if c in g]

    def gains(t):
        o = float(t["original"].sum())
        return {k: (t[k].sum() - o) / o if o > 0 else np.nan for k in conds}
    out = {"n_clips": len(g), "original": int(g["original"].sum()), **{f"n_{k}": int(g[k].sum()) for k in conds}, **gains(g)}
    rng = np.random.default_rng(seed)
    boots = [gains(g.iloc[rng.integers(0, len(g), len(g))]) for _ in range(1000)]
    for k in conds:
        v = np.array([b[k] for b in boots], float)
        out[f"{k}_lo"], out[f"{k}_hi"] = (np.nanpercentile(v, [2.5, 97.5]) if np.isfinite(v).any() else (np.nan, np.nan))
    return out


def report_puzzle(R: pd.DataFrame, seed: int = 0) -> None:
    if R.empty:
        return
    for c in CLASSES:
        g = puzzle_gains(R, c, seed)
        tag(f"W66 {c}: {g['original']} events in {g['n_clips']} clips; "
            + ", ".join(f"{k} {g.get(k, np.nan):+.2f} [{g.get(k + '_lo', np.nan):+.2f}, {g.get(k + '_hi', np.nan):+.2f}]"
                        for k in PUZZLE_BANDS))
    g = puzzle_gains(R, "d", seed)
    w, b = g.get("whole", np.nan), g.get("35_125", np.nan)
    tag(f"W66 D: 35-125 Hz only {b:+.2f} against the whole clip {w:+.2f} (half or more): "
        f"{'supported' if (w > 0 and b >= 0.5 * w) else 'not supported'}{'; refuted' if (w > 0 and b < 0.25 * w) else ''}")


# =============================================================================== W68 puzzle2

P2_BANDS = {"0_2": (0.0, 2.0), "2_15": (2.0, 15.0), "15_35": (15.0, 35.0), "35_125": (35.0, 125.01)}
P2_CONDS = {"whole": ("0_2", "2_15", "15_35", "35_125"), "only_0_15": ("0_2", "2_15"),
            "without_0_15": ("15_35", "35_125"),
            **{f"only_{b}": (b,) for b in P2_BANDS},
            **{f"without_{b}": tuple(c for c in P2_BANDS if c != b) for b in P2_BANDS}}


def shift_bands(x: np.ndarray, hz: float, bands: tuple[str, ...]) -> np.ndarray:
    """x with the given half-open bands moved by hz (single sideband); all four bands = the whole clip."""
    X = np.fft.rfft(x)
    f = np.fft.rfftfreq(len(x), 1.0 / common.SR)
    m = np.zeros(len(f), bool)
    for b in bands:
        lo, hi = P2_BANDS[b]
        m |= (f >= lo) & (f < hi)
    xb = np.fft.irfft(X * m, len(x))
    return x - xb + p1.ssb_shift(xb, hz)


def puzzle2_table(model: str) -> str:
    return "cue_puzzle2" if model == "nave" else f"cue_puzzle2_{model}"


def puzzle2(a) -> None:
    for m in a.models:
        puzzle2_model(a, m)


def puzzle2_model(a, model: str) -> None:
    from . import adapters
    ad = adapters.load(model, a.device)
    clips = shortcut.eval_clips(N_PUZZLE if not a.quick else 2, a.seed)
    tag(f"{'W68' if model == 'nave' else 'W72'} {model}: {len(clips)} clips, {len(P2_CONDS)} shifted conditions")
    rows, dc = [], []
    timer = common.Timer(f"puzzle2 {model}", 120)
    for j, (site, fn, t0) in enumerate(clips):
        x = common.read("evaluation", site, fn, t0, CLIP_S)
        dc.append({"clip": j, "dataset": site, "dc_over_rms": float(abs(x.mean()) / max(x.std(), 1e-12))})
        xs = [x] + [shift_bands(x, PUZZLE_SHIFT, bands) for bands in P2_CONDS.values()]
        evs = []
        for k in range(0, len(xs), 6):
            evs += shortcut.clip_events(ad, model, xs[k:k + 6], shortcut.thresholds(model, site))
        for cond, ev in zip(["original", *P2_CONDS], evs):
            for c in CLASSES:
                rows.append({"clip": j, "dataset": site, "condition": cond, "cls": c,
                             "events": int(sum(e[2] == c for e in ev))})
        timer.tick(j + 1, len(clips))
    R = pd.DataFrame(rows)
    common.save_table(R, puzzle2_table(model))
    if model == "nave":
        common.save_table(pd.DataFrame(dc), "cue_puzzle2_dc")
        report_puzzle2(R, pd.DataFrame(dc), a.seed)
    else:
        report_w72(R, model, a.seed)


def report_w72(R: pd.DataFrame, model: str, seed: int = 0) -> None:
    if R.empty:
        return
    pd.set_option("display.width", 200)
    G = pd.concat([gains_for(R, c, P2_CONDS, seed) for c in CLASSES], ignore_index=True)
    tag(f"W72 {model} gains per condition (events over the original):\n" + G.round(3).to_string(index=False))
    z = G[G.cls == "bmabz"].set_index("condition").gain
    if not {"whole", "only_0_2", "without_0_2"} <= set(z.index):
        return
    w, o, x = z["whole"], z["only_0_2"], z["without_0_2"]
    if model == "whalevad":
        ok = w > 0 and o >= 0.5 * w
        tag(f"W72 Whale-VAD Z/A/B: only 0-2 Hz {o:+.2f}, everything but 0-2 Hz {x:+.2f}, whole {w:+.2f}, only 15-35 Hz "
            f"{z.get('only_15_35', np.nan):+.2f}: {'supported' if ok else 'not supported'}"
            f"{'; refuted' if (w > 0 and o < 0.25 * w) else ''}")
    elif model == "yolo":
        ok = abs(o) < 0.05 and w > 0 and x >= 0.75 * w
        tag(f"W72 YOLO Z/A/B: only 0-2 Hz {o:+.3f} (below 0.05: {'yes' if abs(o) < 0.05 else 'no'}), everything but "
            f"0-2 Hz {x:+.2f} against the whole clip {w:+.2f} (three quarters or more: "
            f"{'yes' if w > 0 and x >= 0.75 * w else 'no'}): {'supported' if ok else 'not supported'}")


def gains_for(R: pd.DataFrame, cls: str, conds, seed: int = 0, n_boot: int = 1000) -> pd.DataFrame:
    g = R[R.cls == cls].pivot_table(index="clip", columns="condition", values="events", aggfunc="sum").fillna(0)
    conds = [c for c in conds if c in g]
    o = float(g["original"].sum())
    rng = np.random.default_rng(seed)
    idx = [rng.integers(0, len(g), len(g)) for _ in range(n_boot)]
    rows = []
    for k in conds:
        v = (g[k].sum() - o) / o if o > 0 else np.nan
        b = [(g[k].iloc[i].sum() - g["original"].iloc[i].sum()) / max(g["original"].iloc[i].sum(), 1e-9) for i in idx]
        rows.append({"cls": cls, "condition": k, "events": int(g[k].sum()), "original": int(o), "gain": v,
                     "lo": float(np.percentile(b, 2.5)), "hi": float(np.percentile(b, 97.5))})
    return pd.DataFrame(rows)


def report_puzzle2(R: pd.DataFrame, DC: pd.DataFrame, seed: int = 0) -> None:
    if R.empty:
        return
    pd.set_option("display.width", 200)
    G = pd.concat([gains_for(R, c, P2_CONDS, seed) for c in CLASSES], ignore_index=True)
    tag("W68 gains per condition (events over the original):\n" + G.round(3).to_string(index=False))
    if not DC.empty:
        tag(f"W68: |mean| over RMS per clip, median {DC.dc_over_rms.median():.4f}, 90th percentile "
            f"{DC.dc_over_rms.quantile(0.9):.4f}, by site " + ", ".join(
                f"{s} {v:.4f}" for s, v in DC.groupby("dataset").dc_over_rms.median().items()))
    d = G[G.cls == "d"].set_index("condition").gain
    if {"whole", "only_0_15", "without_0_15"} <= set(d.index):
        w, o, x = d["whole"], d["only_0_15"], d["without_0_15"]
        ok = w > 0 and o >= 0.5 * w and x < 0.25 * w
        tag(f"W68 D: only 0-15 Hz {o:+.2f}, everything but 0-15 Hz {x:+.2f}, whole {w:+.2f}: "
            f"{'supported' if ok else 'not supported'}{'; refuted' if (w > 0 and o < 0.25 * w) else ''}")


# =============================================================================== W67 retrained

VARIANT_TAG = {"band": "band2428", "trans": "trans2428"}
VARIANT_W = {"band": "W67", "trans": "W79"}


def band_ckpt(seed: int, variant: str = "band"):
    from .train_band import BAND_ROOT
    runs = sorted(BAND_ROOT.glob(f"nave_s{seed}_*{VARIANT_TAG[variant]}*"))
    runs = [r for r in runs if (r / "nave_best.pt").exists() and (r / "nave_epoch_40.pt").exists()]
    return runs[-1] / "nave_best.pt" if runs else None


def dev_counts(prob_root, gt: pd.DataFrame) -> pd.DataFrame:
    """Per class and site: tp, fp, fn at LOSO thresholds (Phase I sweep and tuning) from saved frame probabilities,
    and at the site's own best threshold (no transfer between sites; the check added after W73)."""
    from ..phase1 import core, seeds
    val = paths.SITES["validation"]
    evs = {s: seeds.grid_events(prob_root / s / "frame_probs" / s, s) for s in val}
    sw = seeds.sweep(evs, gt)
    loso, _ = seeds.tune(sw)
    rows = []
    for s in val:
        ev = seeds.at(evs[s], loso[s])
        g = gt[gt.dataset == s]
        for c, thr in zip(CLASSES, loso[s]):
            pm, gm = core.official_match(ev[ev.cls == c].reset_index(drop=True), g[g.cls == c].reset_index(drop=True), 0.3)
            b = sw[(sw.site == s) & (sw.cls == c)]
            f = 2 * b.tp / (2 * b.tp + b.fp + b.fn).clip(lower=1)
            b = b.loc[pd.DataFrame({"f": f.round(12), "fp": b.fp}).sort_values(["f", "fp"], ascending=[False, True]).index[0]]
            rows.append({"site": s, "cls": c, "thr": thr, "tp": int((gm >= 0).sum()), "fp": int((pm < 0).sum()),
                         "fn": int((gm < 0).sum()), "thr_best": float(b.thr), "tp_best": int(b.tp),
                         "fp_best": int(b.fp), "fn_best": int(b.fn)})
    return pd.DataFrame(rows)


def effects(w, device: str, D: pd.DataFrame) -> tuple[float, float]:
    from . import adapters
    ad = adapters.load("nave", device, weights=w)
    ch, ca = [], []
    for r in D.itertuples():
        x, box = lecture.label_clip(r)
        sc = shortcut.scores(ad, "nave", [x, lecture.flatten(x, Z_BAND, box), shortcut.remove_call(x, box)], box)
        ch.append(rel(sc[0], sc[1]))
        ca.append(rel(sc[0], sc[2]))
    return float(np.median(ch)), float(np.median(ca))


def base_ckpt(seed: int):
    from ..phase1 import seeds
    try:
        return seeds.ckpt(seed)
    except (FileNotFoundError, RuntimeError, KeyError, SystemExit) as e:
        tag(f"no base checkpoint for seed {seed} ({e})")
        return None


def retrained(a) -> None:
    from ..phase1 import core, seeds
    v, W = a.variant, VARIANT_W[a.variant]
    gt = core.load_labels("validation")
    D = shortcut.d_calls(a.seed, a.quick)
    rows = []
    for seed in SEEDS:
        for rung, w in (("base", base_ckpt(seed)), (v, band_ckpt(seed, v))):
            if w is None:
                tag(f"{W}: {rung} seed {seed} not there (yet), skipped")
                continue
            root = OUT / f"{rung}_seed{seed}"
            if rung == "base" and all((seeds.run_dirs(seed)["2s"] / s / "frame_probs" / s).exists()
                                      for s in paths.SITES["validation"]):
                root = seeds.run_dirs(seed)["2s"]
            for s in paths.SITES["validation"]:
                if not (root / s / "run.json").exists():
                    tag(f"{W}: predict {rung} seed {seed} {s}")
                    predict.main(["nave", "--weights", str(w), "--device", a.device, "--split", "validation", "--sites", s,
                                  "--out", str(root / s), "--overwrite", "--tag", "cue"]
                                 + (["--limit-files", "2"] if a.quick else []))
            C = dev_counts(root, gt)
            chorus, call = effects(w, a.device, D)
            for c in CLASSES:
                g = C[C.cls == c]
                tp, fp, fn = int(g.tp.sum()), int(g.fp.sum()), int(g.fn.sum())
                tb, fb, nb = int(g.tp_best.sum()), int(g.fp_best.sum()), int(g.fn_best.sum())
                rows.append({"rung": rung, "seed": seed, "cls": c, "tp": tp, "fp": fp, "fn": fn,
                             "precision": tp / max(tp + fp, 1), "recall": tp / max(tp + fn, 1),
                             "f1": 2 * tp / max(2 * tp + fp + fn, 1), "f1_best": 2 * tb / max(2 * tb + fb + nb, 1),
                             "chorus": chorus, "call": call,
                             "thr": ";".join(f"{r.site}:{r.thr:g}" for r in g.itertuples())})
            tag(f"{W} {rung} seed {seed}: D F1 {rows[-2]['f1']:.3f}, chorus {chorus:.3f}, call {call:.3f}")
    R = pd.DataFrame(rows)
    common.save_table(R, retrained_table(v))
    report_retrained(R, v)


def retrained_table(variant: str) -> str:
    return "cue_retrained" if variant == "band" else f"cue_retrained_{variant}"


def report_retrained(R: pd.DataFrame, variant: str = "band") -> None:
    if variant != "band":
        return report_w79(R, variant)
    if R.empty or not {"base", "band"} <= set(R.rung):
        tag("W67: base and band runs needed for the report")
        return
    pd.set_option("display.width", 200)
    both = set(R[R.rung == "base"].seed) & set(R[R.rung == "band"].seed)
    R = R[R.seed.isin(both)]
    tag(f"W67: seeds with both runs {sorted(both)}")
    tag("W67 per seed:\n" + R.pivot_table(index=["rung", "seed"], columns="cls", values="f1").round(3).to_string()
        + "\n" + R[R.cls == "d"][["rung", "seed", "precision", "recall", "f1", "fp", "chorus", "call"]].round(3).to_string(index=False))
    M = R.groupby(["rung", "cls"])[["f1", "chorus", "call", "fp"]].mean()
    tag("W67 means:\n" + M.round(4).to_string())
    cb, cn = M.loc[("band", "d"), "chorus"], M.loc[("base", "d"), "chorus"]
    dd = M.loc[("band", "d"), "f1"] - M.loc[("base", "d"), "f1"]
    other = {c: M.loc[("band", c), "f1"] - M.loc[("base", c), "f1"] for c in ("bmabz", "bp")}
    tag(f"W67 (a) chorus effect {cn:.3f} -> {cb:.3f} (a third or less): {'supported' if cb <= cn / 3 else 'not supported'}")
    tag(f"W67 (b) D F1 change {dd:+.3f} (within 0.02): {'supported' if abs(dd) <= 0.02 else 'not supported'}"
        f"{'; refuted' if dd < -0.03 else ''}")
    tag(f"W67 (c) BMABZ {other['bmabz']:+.3f}, BP {other['bp']:+.3f} (within 0.02): "
        f"{'supported' if all(abs(v) <= 0.02 for v in other.values()) else 'not supported'}")
    if "f1_best" in R:
        B = R.pivot_table(index=["rung", "seed"], columns="cls", values="f1_best")
        mb = R.groupby(["rung", "cls"]).f1_best.mean()
        tag("W67 check, F1 with each site's best threshold (not registered):\n" + B.round(3).to_string() + "\n" +
            "change band minus base: " + ", ".join(f"{c} {mb[('band', c)] - mb[('base', c)]:+.3f}" for c in CLASSES))


def report_w79(R: pd.DataFrame, v: str) -> None:
    if R.empty or not {"base", v} <= set(R.rung):
        tag("W79: base and transplant runs needed for the report")
        return
    pd.set_option("display.width", 200)
    both = set(R[R.rung == "base"].seed) & set(R[R.rung == v].seed)
    R = R[R.seed.isin(both)]
    tag(f"W79: seeds with both runs {sorted(both)}")
    tag("W79 per seed, F1 with each site's best threshold:\n"
        + R.pivot_table(index=["rung", "seed"], columns="cls", values="f1_best").round(3).to_string()
        + "\nLOSO F1:\n" + R.pivot_table(index=["rung", "seed"], columns="cls", values="f1").round(3).to_string()
        + "\n" + R[R.cls == "d"][["rung", "seed", "precision", "recall", "f1", "f1_best", "fp", "chorus", "call"]]
        .round(3).to_string(index=False))
    M = R.groupby(["rung", "cls"])[["f1", "f1_best", "chorus", "call", "fp"]].mean()
    tag("W79 means:\n" + M.round(4).to_string())
    cb, cn = M.loc[(v, "d"), "chorus"], M.loc[("base", "d"), "chorus"]
    tag(f"W79 (a) chorus effect {cn:.3f} -> {cb:.3f} (between -0.02 and {cn / 3:.3f}): "
        f"{'supported' if -0.02 <= cb <= cn / 3 else 'not supported'}")
    P = R[R.cls == "d"].pivot_table(index="seed", columns="rung", values="f1_best")
    dd = M.loc[(v, "d"), "f1_best"] - M.loc[("base", "d"), "f1_best"]
    lower = int((P[v] < P["base"]).sum())
    dl = M.loc[(v, "d"), "f1"] - M.loc[("base", "d"), "f1"]
    tag(f"W79 (b) D F1, each site's best threshold, change {dd:+.3f} (within 0.02), lower in {lower} of {len(P)} seeds; "
        f"LOSO change {dl:+.3f}: {'supported' if abs(dd) <= 0.02 else 'not supported'}"
        f"{'; refuted' if (dd < -0.03 and lower >= 4) else ''}")
    other = {c: M.loc[(v, c), "f1_best"] - M.loc[("base", c), "f1_best"] for c in ("bmabz", "bp")}
    tag(f"W79 (c) Z/A/B {other['bmabz']:+.3f}, BP {other['bp']:+.3f} (best thresholds, within 0.02): "
        f"{'supported' if all(abs(x) <= 0.02 for x in other.values()) else 'not supported'}")


# =============================================================================== W78 the flattening as a cue

N_ART = 60
ART_BANDS = {"24_28": (24.0, 28.0), "100_104": (100.0, 104.0)}
W78_RISE, W78_BASE = 0.10, 0.02


def d_mean(ad, X: torch.Tensor, batch: int = 16) -> np.ndarray:
    """Clip-mean D probability of each clip (no gradients)."""
    di = CLASSES.index("d")
    out = []
    with torch.no_grad():
        for i in range(0, len(X), batch):
            p = ad.probs(X[i:i + batch].to(ad.device))
            out.append(p[..., di].float().mean(1).cpu().numpy())
    return np.concatenate(out)


def artefact_clips(a) -> dict[str, list[np.ndarray]]:
    from ..phase1 import core
    gt = core.load_labels("validation")
    gd = gt[gt.cls == "d"]
    sets = {"background": lecture.background_pool(3 if a.quick else N_ART, CLIP_S, a.seed)}
    L = lecture.select_labels(lecture.N_PER_CLASS, a.seed)
    calls, dropped = [], 0
    for r in L[L.cls.isin(["bmabz", "bp"])].itertuples():
        t0 = float(r.centre) - common.CENTRE_S
        g = gd[(gd.dataset == r.dataset) & (gd.filename == r.filename)]
        if ((g.end_s > t0) & (g.start_s < t0 + CLIP_S)).any():
            dropped += 1
            continue
        calls.append(lecture.label_clip(r)[0])
    sets["calls"] = calls[:6] if a.quick else calls
    tag(f"W78: {len(sets['background'])} backgrounds, {len(sets['calls'])} Z/A/B and fin-pulse clips "
        f"({dropped} dropped for a D label)")
    return sets


def artefact(a) -> None:
    from . import adapters
    from .train_band import flatten_band
    sets = artefact_clips(a)
    V = {}
    for k, xs in sets.items():
        x = torch.from_numpy(np.stack(xs).astype(np.float32))
        V[(k, "original")] = x
        for b, band in ART_BANDS.items():
            V[(k, f"flat_{b}")] = flatten_band(x, band=band)
    rows = []
    for seed in SEEDS:
        for rung in a.rungs:
            w = base_ckpt(seed) if rung == "base" else band_ckpt(seed, rung)
            if w is None:
                tag(f"W78: {rung} seed {seed} not there (yet), skipped")
                continue
            ad = adapters.load("nave", a.device, weights=w)
            for (k, v), x in V.items():
                for i, val in enumerate(d_mean(ad, x)):
                    rows.append({"rung": rung, "seed": seed, "set": k, "variant": v, "clip": i, "d_mean": float(val)})
            tag(f"W78 {rung} seed {seed} done")
    R = pd.DataFrame(rows)
    old = common.load_table("cue_artefact") if (common.TABLES / "cue_artefact.parquet").exists() else None
    if old is not None and not R.empty:
        R = pd.concat([old[~old.rung.isin(R.rung.unique())], R], ignore_index=True)
    common.save_table(R, "cue_artefact")
    report_artefact(R)


def artefact_rise(R: pd.DataFrame) -> pd.DataFrame:
    M = R.groupby(["rung", "seed", "set", "variant"]).d_mean.mean().unstack("variant")
    out = M[[c for c in M.columns if c != "original"]].div(M["original"].clip(lower=1e-9), axis=0) - 1
    out["d_mean"] = M["original"]
    return out.reset_index()


def report_artefact(R: pd.DataFrame) -> None:
    if R.empty:
        return
    pd.set_option("display.width", 200)
    S = artefact_rise(R)
    tag("W78 rise of the clip-mean D probability with the band flattened (per seed):\n" + S.round(3).to_string(index=False))
    tag("W78 mean over seeds:\n" + S.groupby(["rung", "set"])[["flat_24_28", "flat_100_104", "d_mean"]].mean()
        .round(3).to_string())
    if not {"base", "band"} <= set(S.rung):
        return
    for part, st in (("(a)", "background"), ("(b)", "calls")):
        g = S[S.set == st]
        rb, r0 = g[g.rung == "band"].flat_24_28, g[g.rung == "base"].flat_24_28
        nb, n0 = int((rb >= W78_RISE).sum()), int((r0 <= W78_BASE).sum())
        ok = nb >= 4 and n0 >= 4
        tag(f"W78 {part} {st}: retrained seeds rising by +10 % or more {nb} of {len(rb)} (mean {rb.mean():+.3f}), "
            f"base seeds +2 % or less {n0} of {len(r0)} (mean {r0.mean():+.3f}): {'supported' if ok else 'not supported'}"
            f"{'; refuted' if (st == 'background' and rb.mean() <= r0.mean()) else ''}")


# =============================================================================== W80, W81 sites and false alarms

CHORUS_HZ, CHORUS_SIDE = (24.0, 28.0), 4.0
W56_ORDER = ("casey2017", "kerguelen2014", "kerguelen2015")      # chorus group share 78, about 63, 33 %
RUNG_ORDER = ("base", "band", "trans")


def chorus_index(quick: bool = False, split: str = "validation") -> pd.DataFrame:
    """Per file and minute: median over 0.2 s frames of the 24 to 28 Hz power over its side bands (dB)."""
    import soundfile as sf
    from scipy.signal import stft
    name = "cue_chorus_index" if split == "validation" else f"cue_chorus_index_{split}"
    f = common.TABLES / f"{name}.parquet"
    if f.exists() and not quick:
        return pd.read_parquet(f)
    lo, hi = CHORUS_HZ
    rows = []
    for s in paths.SITES[split]:
        files = sorted((paths.audio_dir(split) / s).glob("*.wav"))
        for w in files[:2] if quick else files:
            x, sr = sf.read(str(w), dtype="float32", always_2d=True)
            fr, t, Z = stft(x[:, 0], sr, nperseg=256, noverlap=256 - int(0.2 * sr), boundary=None, padded=False)
            P = np.abs(Z) ** 2
            band = (fr >= lo) & (fr <= hi)
            side = ((fr >= lo - CHORUS_SIDE) & (fr < lo)) | ((fr > hi) & (fr <= hi + CHORUS_SIDE))
            r = 10 * np.log10(P[band].mean(0) + 1e-20) - 10 * np.log10(P[side].mean(0) + 1e-20)
            m = (t // 60).astype(int)
            for k in np.unique(m):
                rows.append({"dataset": s, "filename": w.name, "minute": int(k), "chorus_db": float(np.median(r[m == k]))})
        tag(f"W81: chorus index {s} done")
    C = pd.DataFrame(rows)
    if not quick:
        common.save_table(C, name)
    return C


def rung_root(seed: int, rung: str):
    from ..phase1 import seeds
    val = paths.SITES["validation"]
    roots = ([seeds.run_dirs(seed)["2s"]] if rung == "base" else []) + [OUT / f"{rung}_seed{seed}"]
    for r in roots:
        if all((r / s / "frame_probs" / s).exists() for s in val):
            return r
    return None


def overlaps(F: pd.DataFrame, g: pd.DataFrame) -> list[str]:
    """What each false alarm overlaps in time: a D label (missed by IoU), a Z/A/B label, a fin-pulse label, nothing."""
    out = []
    by = {k: v for k, v in g.groupby("filename")}
    for r in F.itertuples():
        h = by.get(r.filename)
        hit = set() if h is None else set(h[(h.t0 < r.t1) & (h.t1 > r.t0)].cls)
        out.append("d_label" if "d" in hit else "zab_label" if "bmabz" in hit else "bp_label" if "bp" in hit else "none")
    return out


def site_detail(root, gt: pd.DataFrame, chor: pd.DataFrame) -> tuple[list, list]:
    from ..phase1 import core, seeds
    val = paths.SITES["validation"]
    evs = {s: seeds.grid_events(root / s / "frame_probs" / s, s) for s in val}
    labels = {"all": gt, "no_copies": gt[~((gt.dataset == "kerguelen2015") & (gt.fine == "bpd"))]}
    counts, fps = [], []
    for name, G in labels.items():
        sw = seeds.sweep(evs, G)
        loso, _ = seeds.tune(sw)
        for s in val:
            g = G[G.dataset == s]
            gd = g[g.cls == "d"].reset_index(drop=True)
            b = sw[(sw.site == s) & (sw.cls == "d")]
            f = 2 * b.tp / (2 * b.tp + b.fp + b.fn).clip(lower=1)
            b = b.loc[pd.DataFrame({"f": f.round(12), "fp": b.fp}).sort_values(["f", "fp"], ascending=[False, True]).index[0]]
            for which, thr in (("loso", loso[s][1]), ("best", float(b.thr))):
                ev = evs[s]
                ed = ev[(ev.cls == "d") & np.isclose(ev.thr, thr)].reset_index(drop=True)
                pm, gm = core.official_match(ed, gd, 0.3)
                tp, fp, fn = int((gm >= 0).sum()), int((pm < 0).sum()), int((gm < 0).sum())
                counts.append({"labels": name, "site": s, "thresholds": which, "thr": float(thr), "tp": tp, "fp": fp,
                               "fn": fn, "f1": 2 * tp / max(2 * tp + fp + fn, 1)})
                if name != "all":
                    continue
                F = ed[pm < 0][["dataset", "filename", "start_s", "end_s", "t0", "t1"]].copy()
                F["overlap"] = overlaps(F, g)
                F["minute"] = (F.start_s // 60).astype(int)
                F["thresholds"] = which
                fps.append(F)
    F = pd.concat(fps, ignore_index=True) if fps else pd.DataFrame()
    if not F.empty:
        F = F.merge(chor, on=["dataset", "filename", "minute"], how="left")
    return counts, F


def sites(a) -> None:
    from ..phase1 import core
    gt = core.load_labels("validation")
    chor = chorus_index(a.quick)
    rows, fps = [], []
    for seed in SEEDS:
        for rung in RUNG_ORDER:
            root = rung_root(seed, rung)
            if root is None:
                tag(f"W80: {rung} seed {seed} has no saved dev probabilities, skipped")
                continue
            c, F = site_detail(root, gt, chor)
            rows += [{"rung": rung, "seed": seed, **r} for r in c]
            if not F.empty:
                F["rung"], F["seed"] = rung, seed
                fps.append(F)
            tag(f"W80 {rung} seed {seed} done")
    S = pd.DataFrame(rows)
    F = pd.concat(fps, ignore_index=True) if fps else pd.DataFrame()
    common.save_table(S, "cue_sites")
    common.save_table(F, "cue_fp")
    report_sites(S, F, chor)


def report_sites(S: pd.DataFrame, F: pd.DataFrame, chor: pd.DataFrame) -> None:
    pd.set_option("display.width", 200)
    if S.empty:
        return
    for lab in ("all", "no_copies"):
        for th in ("best", "loso"):
            M = S[(S.labels == lab) & (S.thresholds == th)].pivot_table(index="site", columns="rung", values="f1")
            if "trans" in M and "base" in M:
                M["trans_minus_base"] = M["trans"] - M["base"]
            if "band" in M and "base" in M:
                M["band_minus_base"] = M["band"] - M["base"]
            tag(f"W80 D F1 per site, mean of the seeds ({th} thresholds, labels {lab}):\n" + M.round(3).to_string())
    B = S[(S.labels == "all") & (S.thresholds == "best")]
    if {"base", "trans"} <= set(B.rung):
        P = B.pivot_table(index=["site", "seed"], columns="rung", values="f1")
        P["drop"] = P["base"] - P["trans"]
        tag("W80 per seed, best thresholds:\n" + P.round(3).to_string())
        d = P.groupby("site")["drop"].mean()
        order = tuple(d.sort_values(ascending=False).index)
        tag(f"W80 mean drop per site {d.round(3).to_dict()}; order {order} against the W56 order {W56_ORDER}: "
            f"{'supported' if order == W56_ORDER else ('casey2017 drops most, order differs: not supported' if order[0] == 'casey2017' else 'not supported')}"
            f"{'; refuted' if order[-1] == 'casey2017' else ''}")
    if F.empty:
        return
    med = float(chor.chorus_db.median())
    F = F.copy()
    F["low"] = F.chorus_db < med
    for th in ("loso", "best"):
        G = F[F.thresholds == th]
        n = G.groupby(["rung", "seed"]).size().groupby("rung").mean()
        low = G.groupby("rung").low.mean()
        comp = (G.groupby(["rung", "seed", "overlap"]).size().groupby(["rung", "overlap"]).mean().unstack(fill_value=0))
        tag(f"W81 D false alarms ({th} thresholds), mean per seed:\n" + pd.concat([n.rename("n"), low.rename("share_low_chorus")], axis=1)
            .round(3).to_string() + "\nwhat they overlap (mean per seed):\n" + comp.round(1).to_string()
            + f"\n(dev median chorus index {med:.2f} dB)")
        site_comp = G.groupby(["rung", "seed", "dataset"]).size().groupby(["rung", "dataset"]).mean().unstack(fill_value=0)
        tag(f"W81 D false alarms per site ({th}), mean per seed:\n" + site_comp.round(1).to_string())
        if th == "loso" and {"base", "trans"} <= set(low.index):
            dl = low["trans"] - low["base"]
            extra = comp.loc["trans"] - comp.loc["base"]
            tag(f"W81 extra false alarms of the transplant seeds by overlap: {extra.round(1).to_dict()}")
            tag(f"W81 share in low-chorus minutes {low['base']:.3f} -> {low['trans']:.3f} ({100 * dl:+.1f} points; "
                f"at least +10): {'supported' if dl >= 0.10 else 'not supported'}{'; refuted' if dl <= 0 else ''}")
            q = G.groupby("rung").chorus_db.describe()[["25%", "50%", "75%"]]
            tag("W81 chorus index of the false alarms (dB):\n" + q.round(2).to_string())


# =============================================================================== W82 chorus and D in the labels

def minute_table(split: str, chor: pd.DataFrame) -> pd.DataFrame:
    """Every minute of audio with its chorus index and how many D labels (bmd, bpd) start in it. kerguelen2015 without
    its copied fin downsweep labels (W77)."""
    from ..phase1 import core
    gt = core.load_labels(split)
    gt = gt[(gt.cls == "d") & ~((gt.dataset == "kerguelen2015") & (gt.fine == "bpd"))].copy()
    gt["minute"] = (gt.start_s // 60).astype(int)
    M = chor.copy()
    for fine in ("bmd", "bpd"):
        n = gt[gt.fine == fine].groupby(["dataset", "filename", "minute"]).size().rename(fine)
        M = M.merge(n, left_on=["dataset", "filename", "minute"], right_index=True, how="left")
        M[fine] = M[fine].fillna(0).astype(int)
    M["d"] = M.bmd + M.bpd
    M["split"] = split
    return M


def cooccur(a) -> None:
    from scipy.stats import spearmanr
    dev = chorus_index(a.quick, "validation")
    med = float(dev.chorus_db.median())
    parts = [minute_table("validation", dev)]
    if a.train:
        parts.append(minute_table("train", chorus_index(a.quick, "train")))
    M = pd.concat(parts, ignore_index=True)
    M["high"] = M.chorus_db >= med
    rows = []
    for (sp, site), g in M.groupby(["split", "dataset"], sort=False):
        r = {"split": sp, "site": site, "minutes": len(g), "share_high": g.high.mean()}
        for k in ("d", "bmd", "bpd"):
            hi, lo = (g[g.high][k] > 0).mean(), (g[~g.high][k] > 0).mean()
            r[f"{k}_high"], r[f"{k}_low"] = hi, lo
            r[f"{k}_ratio"] = hi / lo if lo > 0 else np.nan
        r["rho"] = spearmanr(g.chorus_db, g.d).statistic if g.d.nunique() > 1 else np.nan
        rows.append(r)
    for sp, g in M.groupby("split"):
        hi, lo = (g[g.high].d > 0).mean(), (g[~g.high].d > 0).mean()
        rows.append({"split": sp, "site": "pooled", "minutes": len(g), "share_high": g.high.mean(), "d_high": hi,
                     "d_low": lo, "d_ratio": hi / lo if lo > 0 else np.nan})
    R = pd.DataFrame(rows)
    if not a.quick:
        common.save_table(R, "cue_cooccur")
    report_cooccur(R, med)


def report_cooccur(R: pd.DataFrame, med: float) -> None:
    pd.set_option("display.width", 220)
    tag(f"W82 share of minutes with a D label, chorus index at or above the dev median ({med:.2f} dB) against below:\n"
        + R.round(4).to_string(index=False))
    d = R[(R.split == "validation") & (R.site != "pooled")].set_index("site").d_ratio
    if len(d):
        ok = bool((d > 1).all()) and d.idxmax() == "casey2017"
        tag(f"W82 (a) dev ratios {d.round(2).to_dict()}: {'supported' if ok else 'not supported'}"
            f"{'; refuted' if d.get('casey2017', 2) <= 1 else ''}")
    t = R[(R.split == "train") & (R.site != "pooled")]
    if len(t):
        pooled = float(R[(R.split == "train") & (R.site == "pooled")].d_ratio.iloc[0])
        n = int((t.d_ratio > 1).sum())
        tag(f"W82 (b) training sites: pooled ratio {pooled:.2f}, above 1 at {n} of {len(t)}: "
            f"{'supported' if pooled > 1 and n >= 6 else 'not supported'}")


# =============================================================================== W83 the call's own low end

LOW_REACH_HZ = 28.0


def lowtail(a) -> None:
    """D labels that reach down into the 24 to 28 Hz band against the rest: hits per rung, seed, site and threshold
    choice (thresholds and matching as in W80: all labels)."""
    from ..phase1 import core, seeds
    gt = core.load_labels("validation")
    val = paths.SITES["validation"]
    rows = []
    for seed in SEEDS:
        for rung in RUNG_ORDER:
            root = rung_root(seed, rung)
            if root is None:
                tag(f"W83: {rung} seed {seed} has no saved dev probabilities, skipped")
                continue
            evs = {s: seeds.grid_events(root / s / "frame_probs" / s, s) for s in val}
            sw = seeds.sweep(evs, gt)
            loso, _ = seeds.tune(sw)
            for s in val:
                gd = gt[(gt.dataset == s) & (gt.cls == "d")].reset_index(drop=True)
                low = (gd.low_frequency <= LOW_REACH_HZ).to_numpy()
                copy = ((gd.dataset == "kerguelen2015") & (gd.fine == "bpd")).to_numpy()
                b = sw[(sw.site == s) & (sw.cls == "d")]
                f = 2 * b.tp / (2 * b.tp + b.fp + b.fn).clip(lower=1)
                b = b.loc[pd.DataFrame({"f": f.round(12), "fp": b.fp}).sort_values(["f", "fp"], ascending=[False, True]).index[0]]
                for which, thr in (("loso", loso[s][1]), ("best", float(b.thr))):
                    ev = evs[s]
                    ed = ev[(ev.cls == "d") & np.isclose(ev.thr, thr)].reset_index(drop=True)
                    pm, gm = core.official_match(ed, gd, 0.3)
                    hit = gm >= 0
                    for grp, m in (("low", low & ~copy), ("rest", ~low & ~copy), ("copies", copy)):
                        rows.append({"rung": rung, "seed": seed, "site": s, "thresholds": which, "thr": float(thr),
                                     "group": grp, "n": int(m.sum()), "hits": int(hit[m].sum()),
                                     "fp": int((pm < 0).sum())})
            tag(f"W83 {rung} seed {seed} done")
    R = pd.DataFrame(rows)
    common.save_table(R, "cue_lowtail")
    report_lowtail(R)


def lowtail_f1(R: pd.DataFrame, drop_low: bool) -> pd.DataFrame:
    g = R[R.group != "low"] if drop_low else R
    t = g.groupby(["thresholds", "rung", "seed", "site"]).agg(tp=("hits", "sum"), n=("n", "sum"), fp=("fp", "first"))
    t["f1"] = 2 * t.tp / (t.tp + t.n + t.fp).clip(lower=1)
    return t.f1.groupby(["thresholds", "rung", "site"]).mean().unstack("rung")


def report_lowtail(R: pd.DataFrame) -> None:
    pd.set_option("display.width", 200)
    if R.empty:
        return
    R = R[R.n > 0]
    rec = R.assign(recall=R.hits / R.n).groupby(["thresholds", "site", "group", "rung"]).agg(recall=("recall", "mean"), n=("n", "first"))
    T = rec.recall.unstack("rung")
    T["n"] = rec.n.groupby(["thresholds", "site", "group"]).first()
    if {"base", "trans"} <= set(T.columns):
        T["trans_minus_base"] = T["trans"] - T["base"]
    tag("W83 D recall by label group (mean of the seeds):\n" + T.round(3).to_string())
    full, wo = lowtail_f1(R, False), lowtail_f1(R, True)
    if not {"base", "trans"} <= set(full.columns):
        return
    F = pd.DataFrame({"loss_all": full["trans"] - full["base"], "loss_without_low": wo["trans"] - wo["base"]})
    F["share_left"] = F.loss_without_low / F.loss_all
    tag("W83 D F1 change, transplant minus base, with all labels and without the low-reaching ones:\n" + F.round(3).to_string())
    k = ("best", "casey2017")
    if k in F.index:
        sh = float(F.loc[k, "share_left"])
        tag(f"W83 (a) casey2017, best thresholds: loss {F.loc[k, 'loss_all']:+.3f}, without the low-reaching labels "
            f"{F.loc[k, 'loss_without_low']:+.3f} ({100 * sh:.0f} % left; at least two thirds): "
            f"{'supported' if sh >= 2 / 3 else 'not supported'}{'; refuted' if sh < 0.5 else ''}")
    try:
        lo, re = float(T.loc[("best", "casey2017", "low"), "trans_minus_base"]), float(T.loc[("best", "casey2017", "rest"), "trans_minus_base"])
        tag(f"W83 (b) casey2017, best thresholds: recall change low-reaching {100 * lo:+.1f} points, rest {100 * re:+.1f} "
            f"(at least 5 points more for the low-reaching): {'supported' if lo <= re - 0.05 else 'not supported'}"
            f"{'; refuted' if lo >= re else ''}")
    except KeyError:
        tag("W83 (b): no low-reaching labels at casey2017 in these files")


# =============================================================================== figures

def figures(a=None) -> None:
    from . import slides as sl
    plt = sl.plt
    R = sl.table("cue_tail")
    f = OUT / "tail.npz"
    if R is not None and not R.empty and f.exists():
        z = np.load(f)
        fig, (ax, bx) = plt.subplots(1, 2, figsize=(sl.W + 2, sl.H), gridspec_kw={"width_ratios": [1.5, 1], "wspace": 0.28})
        fr, rise = z["freqs"], z["rise"]
        sel = (fr >= 3) & (fr <= 120)
        q1, med, q3 = np.percentile(rise[:, sel], [25, 50, 75], axis=0)
        ax.axvspan(np.median(z["f0"]), np.median(z["f1"]), color=sl.LIGHT, zorder=0)
        ax.text(0.5 * (np.median(z["f0"]) + np.median(z["f1"])), 0.97, "median D box", transform=ax.get_xaxis_transform(),
                ha="center", va="top", fontsize=12, color=sl.GREY)
        ax.axvspan(*Z_BAND, color=sl.ORANGE, alpha=0.2, zorder=0)
        ax.fill_between(fr[sel], q1, q3, color=sl.CLASS_COL["d"], alpha=0.18, lw=0)
        ax.plot(fr[sel], med, color=sl.CLASS_COL["d"], lw=2.6)
        ax.axhline(0, color=sl.PALE, lw=1)
        ax.set_xlabel("frequency (Hz)")
        ax.set_ylabel("level during the call minus 3 to 8 s around (dB)")
        ax.set_title(f"{len(R)} D-calls: the call itself does not reach 24 to 28 Hz")
        bx.scatter(R.rise_z, 100 * R.drop_full, s=14, color=sl.COLOURS["nave"], alpha=0.6, lw=0)
        bx.axhline(0, color=sl.PALE, lw=1)
        bx.axvline(0, color=sl.PALE, lw=1)
        bx.set_xlabel("24 to 28 Hz during the call minus around (dB)")
        bx.set_ylabel("NAVE D score lost without 24 to 28 Hz (%)")
        bx.set_title("per call: the need for the band does not follow it", fontsize=14)
        sl.save(fig, "cu1_tail")
    R = sl.table("cue_ablate")
    if R is not None and not R.empty:
        S = ablate_summary(R).set_index("set")
        rnd = S[S.index.str.startswith("random")]
        fig, axs = plt.subplots(1, 3, figsize=(sl.W + 3, sl.H * 0.9), gridspec_kw={"wspace": 0.35})
        for ax, key, title in zip(axs, ("z_drop", "chorus", "call"),
                                  ("Z score lost on Z-calls", "D score lost without 24-28 Hz", "D score lost without the call")):
            vals = [S.loc["none", key] if key != "z_drop" else 0.0, S.loc["z_tone", key]] if "z_tone" in S.index else []
            ax.bar([0, 1][:len(vals)], 100 * np.array(vals), 0.6, color=[sl.MID, sl.ORANGE][:len(vals)])
            ax.scatter(2 + np.random.default_rng(0).uniform(-0.2, 0.2, len(rnd)), 100 * rnd[key], s=18, color=sl.GREY)
            ax.set_xticks([0, 1, 2], ["nothing off", "8 Z-tone\nchannels off", "8 random\nchannels off"], fontsize=11)
            ax.set_ylabel("%")
            ax.set_title(title, fontsize=14)
            ax.grid(axis="x", visible=False)
        sl.save(fig, "cu2_ablate")
    R = sl.table("cue_puzzle")
    if R is not None and not R.empty:
        fig, ax = plt.subplots(figsize=(sl.W, sl.H * 0.9))
        labs = {"whole": "whole clip", "35_125": "35 to 125 Hz only", "15_35": "15 to 35 Hz only"}
        w = 0.26
        for j, c in enumerate(CLASSES):
            g = puzzle_gains(R, c)
            for i, k in enumerate(labs):
                v = 100 * g.get(k, np.nan)
                lo, hi = 100 * g.get(f"{k}_lo", np.nan), 100 * g.get(f"{k}_hi", np.nan)
                ax.bar(j + (i - 1) * w, v, w * 0.92, color=sl.CLASS_COL[c], alpha=[1.0, 0.65, 0.35][i])
                ax.errorbar(j + (i - 1) * w, v, yerr=[[v - lo], [hi - v]], color=sl.INK, lw=1, capsize=2)
        ax.set_xticks(range(3), [sl.CLASS_SHORT[c] for c in CLASSES])
        ax.axhline(0, color=sl.PALE, lw=1)
        ax.set_ylabel("NAVE events at Kerguelen 2019/20 (% change)")
        ax.set_title("Moved up 0.6 Hz: whole clip (dark), 35-125 Hz only, 15-35 Hz only (light)")
        ax.grid(axis="x", visible=False)
        sl.save(fig, "cu3_puzzle")
    R = sl.table("cue_puzzle2")
    if R is not None and not R.empty:
        order = ["whole", "only_0_15", "without_0_15", "only_0_2", "only_2_15", "only_15_35", "only_35_125",
                 "without_0_2", "without_2_15", "without_15_35", "without_35_125"]
        names = {"whole": "whole clip", "only_0_15": "only 0-15 Hz", "without_0_15": "all but 0-15 Hz",
                 "only_0_2": "only 0-2 Hz", "only_2_15": "only 2-15 Hz", "only_15_35": "only 15-35 Hz",
                 "only_35_125": "only 35-125 Hz", "without_0_2": "all but 0-2 Hz", "without_2_15": "all but 2-15 Hz",
                 "without_15_35": "all but 15-35 Hz", "without_35_125": "all but 35-125 Hz"}
        fig, ax = plt.subplots(figsize=(sl.W + 2, sl.H))
        w = 0.27
        for j, c in enumerate(CLASSES):
            G = gains_for(R, c, order, n_boot=300).set_index("condition")
            for i, k in enumerate(order):
                if k not in G.index:
                    continue
                r = G.loc[k]
                y = i + (j - 1) * w
                ax.barh(y, 100 * r.gain, w * 0.92, color=sl.CLASS_COL[c])
                ax.errorbar(100 * r.gain, y, xerr=[[100 * (r.gain - r.lo)], [100 * (r.hi - r.gain)]], color=sl.INK,
                            lw=0.8, capsize=1.5)
        ax.set_yticks(range(len(order)), [names[k] for k in order])
        ax.invert_yaxis()
        ax.axvline(0, color=sl.PALE, lw=1)
        ax.set_xlabel("NAVE events at Kerguelen 2019/20, moved up 0.6 Hz (% change)")
        ax.set_title("The F2 gains: D and fin from below 2 Hz (the DC offset), Z from 15 to 35 Hz")
        from matplotlib.patches import Patch
        ax.legend(handles=[Patch(color=sl.CLASS_COL[c], label=sl.CLASS_SHORT[c]) for c in CLASSES], loc="lower right")
        ax.grid(axis="y", visible=False)
        sl.save(fig, "cu5_puzzle2")
    from matplotlib.patches import Patch
    tabs = {m: sl.table(puzzle2_table(m)) for m in ("nave", "whalevad", "yolo")}
    tabs = {m: t for m, t in tabs.items() if t is not None and not t.empty}
    if len(tabs) > 1:
        order = ["whole", "only_0_2", "without_0_2", "only_15_35"]
        names = {"whole": "whole clip", "only_0_2": "only 0-2 Hz", "without_0_2": "all but 0-2 Hz",
                 "only_15_35": "only 15-35 Hz"}
        fig, axes = plt.subplots(1, len(tabs), figsize=(sl.W + 3, sl.H), sharey=True, gridspec_kw={"wspace": 0.12})
        w = 0.27
        for ax, (m, R) in zip(np.atleast_1d(axes), tabs.items()):
            for j, c in enumerate(CLASSES):
                G = gains_for(R, c, order, n_boot=300).set_index("condition")
                for i, k in enumerate(order):
                    if k not in G.index:
                        continue
                    r = G.loc[k]
                    y = i + (j - 1) * w
                    ax.barh(y, 100 * r.gain, w * 0.92, color=sl.CLASS_COL[c])
                    ax.errorbar(100 * r.gain, y, xerr=[[max(100 * (r.gain - r.lo), 0)], [max(100 * (r.hi - r.gain), 0)]],
                                color=sl.INK, lw=0.8, capsize=1.5)
            ax.axvline(0, color=sl.PALE, lw=1)
            ax.set_title(sl.MODEL_NAMES[m], fontsize=15, color=sl.COLOURS[m])
            ax.set_xlabel("events, % change")
            ax.grid(axis="y", visible=False)
        axes = np.atleast_1d(axes)
        axes[0].set_yticks(range(len(order)), [names[k] for k in order])
        axes[0].invert_yaxis()
        axes[-1].legend(handles=[Patch(color=sl.CLASS_COL[c], label=sl.CLASS_SHORT[c]) for c in CLASSES],
                        loc="lower right", fontsize=11)
        fig.suptitle("F2 again, by band: Kerguelen 2019/20 clips moved up 0.6 Hz", fontsize=16, y=1.02)
        sl.save(fig, "cu6_puzzle_models")
    R = sl.table("cue_retrained")
    if R is not None and not R.empty and {"base", "band"} <= set(R.rung):
        from matplotlib.lines import Line2D
        from matplotlib.patches import Patch
        fig, (ax, bx) = plt.subplots(1, 2, figsize=(sl.W + 2, sl.H), gridspec_kw={"wspace": 0.3, "width_ratios": [1.6, 1]})
        best = "f1_best" in R
        for j, c in enumerate(CLASSES):
            for i, rung in enumerate(("base", "band")):
                g = R[(R.rung == rung) & (R.cls == c)]
                x = j + (i - 0.5) * 0.36
                ax.bar(x, g.f1.mean(), 0.33, color=sl.CLASS_COL[c], alpha=0.4 if rung == "base" else 1.0)
                ax.scatter(np.full(len(g), x), g.f1, s=14, color=sl.INK, zorder=3)
                if best:
                    ax.plot([x - 0.15, x + 0.15], [g.f1_best.mean()] * 2, color=sl.INK, lw=2.2, zorder=4)
        ax.set_xticks(range(3), [sl.CLASS_SHORT[c] for c in CLASSES])
        ax.set_ylabel("dev F1")
        ax.set_ylim(0, 0.75)
        ax.set_title("dev F1, five seeds each", fontsize=14)
        hs = [Patch(color="#999999", alpha=0.4, label="base seeds"), Patch(color="#555555", label="retrained")]
        hs.append(Line2D([], [], marker="o", ls="", color=sl.INK, ms=4, label="one seed, thresholds from the other sites"))
        if best:
            hs.append(Line2D([], [], color=sl.INK, lw=2.2, label="mean, each site's own best threshold"))
        ax.legend(handles=hs, loc="upper right", fontsize=10, ncol=2, frameon=False)
        ax.grid(axis="x", visible=False)
        d = R[R.cls == "d"]
        for i, rung in enumerate(("base", "band")):
            v = d[d.rung == rung].chorus
            bx.bar(i, 100 * v.mean(), 0.6, color=sl.ORANGE, alpha=0.4 if rung == "base" else 1.0)
            bx.scatter(np.full(len(v), i), 100 * v, s=14, color=sl.INK, zorder=3)
        bx.axhline(0, color=sl.INK, lw=0.8)
        bx.set_xticks([0, 1], ["base seeds", "retrained"])
        bx.set_ylabel("D score lost when 24-28 Hz is flattened (%)")
        bx.set_title("the cue on 60 D-calls", fontsize=14)
        bx.grid(axis="x", visible=False)
        fig.suptitle("NAVE retrained with 24-28 Hz flattened in 80 % of the training segments with D and no Z",
                     fontsize=15, y=1.01)
        sl.save(fig, "cu4_retrained")
    figure_w79(sl)
    figure_w78(sl)


RUNG_LOOK = {"base": ("base seeds", 0.35, None), "band": ("trained with the band flattened (W67)", 0.75, "//"),
             "trans": ("trained with the band transplanted (W79)", 1.0, None)}


def figure_w79(sl) -> None:
    from matplotlib.lines import Line2D
    plt = sl.plt
    R, T = sl.table("cue_retrained"), sl.table("cue_retrained_trans")
    if T is None or T.empty or "trans" not in set(T.rung):
        return
    R = pd.concat([T, R[R.rung == "band"]] if R is not None else [T], ignore_index=True)
    rungs = [r for r in ("base", "band", "trans") if r in set(R.rung)]
    D = R[R.cls == "d"]
    red, grey = sl.CLASS_COL["d"], "#9AA3AA"
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(sl.W + 2, sl.H), gridspec_kw={"wspace": 0.34, "width_ratios": [1, 1.7]})
    ax.axis("off")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.text(0, 1.02, "The cue", fontsize=14, fontweight="bold", color=sl.INK, va="bottom")
    ax.text(0, 1.0, "D score lost when 24-28 Hz is flattened", fontsize=11.5, color=sl.GREY, va="top")
    words = {"base": ("base seeds", "rides on the chorus band"),
             "band": ("trained with the band flattened (W67)", "the flat band became a D cue"),
             "trans": ("trained with the band transplanted (W79)", "cue gone")}
    for k, rung in enumerate(rungs):
        y = 0.75 - k * 0.27
        v = 100 * D[D.rung == rung].chorus.mean()
        ax.text(0, y + 0.06, words[rung][0], fontsize=11.5, color=sl.GREY, va="bottom")
        ax.text(0, y, f"{v:+.1f} %", fontsize=30, fontweight="bold", va="center",
                color=grey if rung == "base" else (sl.ORANGE if rung == "band" else red))
        ax.text(0.55, y, words[rung][1], fontsize=12, color=sl.INK, va="center")
    P = D.pivot_table(index="seed", columns="rung", values="f1_best")
    seeds = list(P.index)
    rows = seeds + ["mean"]
    P.loc["mean"] = P.mean()
    look = {"base": dict(color=grey, marker="o", s=70, label="base seeds"),
            "band": dict(facecolor="white", edgecolor=sl.ORANGE, marker="o", s=60, lw=1.6, label="band flattened (W67)"),
            "trans": dict(color=red, marker="o", s=70, label="band transplanted (W79)")}
    for i, row in enumerate(rows):
        y = len(rows) - 1 - i + (-0.4 if row == "mean" else 0)
        b0, t1 = P.loc[row, "base"], P.loc[row, "trans"]
        bx.annotate("", xy=(t1 + 0.002, y), xytext=(b0 - 0.002, y),
                    arrowprops=dict(arrowstyle="-|>", color=red, lw=2.2 if row == "mean" else 1.2, alpha=0.8))
        for rung in rungs:
            bx.scatter(P.loc[row, rung], y, zorder=3, **{k: v for k, v in look[rung].items() if k != "label"})
        if row == "mean":
            bx.text(b0 + 0.006, y, f"{t1 - b0:+.3f}", va="center", ha="left", fontsize=14, fontweight="bold", color=red)
    lower = int((P.loc[seeds, "trans"] < P.loc[seeds, "base"]).sum())
    bx.set_yticks([len(rows) - 1 - i + (-0.4 if r == "mean" else 0) for i, r in enumerate(rows)],
                  [f"seed {r}" if r != "mean" else "mean" for r in rows])
    for lab in bx.get_yticklabels():
        if lab.get_text() == "mean":
            lab.set_fontweight("bold")
    bx.set_xlabel("dev D F1, each site's own best threshold")
    bx.set_title(f"Without the cue, D gets worse in {lower} of {len(seeds)} seeds", fontsize=14, loc="left", fontweight="bold",
                 pad=34)
    bx.grid(axis="y", visible=False)
    bx.spines["left"].set_visible(False)
    bx.tick_params(axis="y", length=0)
    bx.legend(handles=[Line2D([], [], ls="", marker="o", ms=8, markerfacecolor=look[r].get("color", "white"),
                              markeredgecolor=look[r].get("edgecolor", look[r].get("color")), label=look[r]["label"])
                       for r in rungs], loc="lower left", bbox_to_anchor=(0, 1.0), fontsize=10.5, frameon=False,
              ncol=len(rungs), handletextpad=0.2, columnspacing=1.2)
    M = T.groupby(["rung", "cls"]).f1_best.mean()
    oth = ", ".join(f"{sl.CLASS_SHORT[c]} {M.loc[('trans', c)] - M.loc[('base', c)]:+.3f}" for c in ("bmabz", "bp"))
    bx.text(1.0, -0.16, f"W79 for the other classes: {oth}", transform=bx.transAxes, ha="right", fontsize=10.5, color=sl.GREY)
    sl.save(fig, "cu7_transplant")

def figure_w78(sl) -> None:
    from matplotlib.lines import Line2D
    plt = sl.plt
    R = sl.table("cue_artefact")
    if R is None or R.empty:
        return
    S = artefact_rise(R)
    rungs = [r for r in ("base", "band", "trans") if r in set(S.rung)]
    w = 0.8 / len(rungs)
    col = {"base": "#B9A9A9", "band": sl.CLASS_COL["d"], "trans": sl.ORANGE}
    short = {"base": "base seeds", "band": "trained with the band flattened (W67)",
             "trans": "trained with the band transplanted (W79)"}
    fig, ax = plt.subplots(figsize=(sl.W, sl.H))
    groups = [("background", "24_28", "call-free audio,\n24-28 Hz flattened"),
              ("calls", "24_28", "Z/A/B and fin-pulse clips,\n24-28 Hz flattened"),
              ("background", "100_104", "call-free audio,\n100-104 Hz flattened (control)")]
    for j, (st, b, _) in enumerate(groups):
        for i, rung in enumerate(rungs):
            v = 1 + S[(S.rung == rung) & (S.set == st)][f"flat_{b}"].to_numpy()
            x = j + (i - (len(rungs) - 1) / 2) * w
            ax.scatter(x + np.linspace(-0.04, 0.04, len(v)), v, s=34, color=col[rung], zorder=3, edgecolor="white", lw=0.6)
            m = v.mean()
            ax.plot([x - 0.09, x + 0.09], [m, m], color=col[rung], lw=2.5, zorder=4)
            ax.text(x + 0.11, m, f"\u00d7{m:.1f}", va="center", ha="left", fontsize=15 if m >= 2 else 12,
                    fontweight="bold" if m >= 2 else "normal", color=col[rung] if m >= 2 else sl.INK)
    ax.set_yscale("log")
    ticks = [0.5, 1, 2, 5, 10, 20]
    ax.set_yticks(ticks, [f"\u00d7{t:g}" for t in ticks])
    ax.minorticks_off()
    ax.set_ylim(0.5, 25)
    ax.axhline(1, color=sl.INK, lw=0.8)
    ax.set_xlim(-0.5, len(groups) - 0.3)
    ax.set_xticks(range(len(groups)), [g[2] for g in groups])
    ax.set_ylabel("NAVE's D output, band flattened \u00f7 original")
    ax.set_title("No D-call in the clip: a flat 24-28 Hz band alone makes the retrained seeds say D", fontsize=15)
    ax.legend(handles=[Line2D([], [], marker="o", ls="", color=col[r], ms=7, label=short[r]) for r in rungs]
              + [Line2D([], [], color=sl.INK, lw=2.5, label="mean of the five seeds")],
              loc="upper right", fontsize=10.5, frameon=False)
    ax.grid(axis="x", visible=False)
    sl.save(fig, "cu8_artefact")

STEPS = {"tail": tail, "ablate": ablate, "puzzle": puzzle, "puzzle2": puzzle2, "retrained": retrained,
         "artefact": artefact, "sites": sites, "cooccur": cooccur, "lowtail": lowtail, "figures": figures}


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("what", nargs="+", choices=list(STEPS) + ["all"], metavar="step")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="auto")
    p.add_argument("--quick", action="store_true", help="tiny sizes, for the synthetic test data")
    p.add_argument("--models", nargs="+", default=["nave"], choices=["nave", "whalevad", "yolo"],
                   help="puzzle2: models (W68 nave, W72 whalevad and yolo)")
    p.add_argument("--train", action="store_true", help="cooccur: also the 8 training sites (W82 b, CPU over the training audio)")
    p.add_argument("--variant", default="band", choices=list(VARIANT_TAG),
                   help="retrained: band flattened (W67) or transplanted (W79)")
    p.add_argument("--rungs", nargs="+", default=["base", "band"], choices=["base"] + list(VARIANT_TAG),
                   help="artefact: which checkpoints (W78 base and band; the W79 seeds as trans)")
    a = p.parse_args(argv)
    a.device = common.device(a.device)
    for s in (list(STEPS) if "all" in a.what else a.what):
        STEPS[s](a)


if __name__ == "__main__":
    main()
