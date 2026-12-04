"""What does Whale-VAD's BiLSTM do? Its weights (W29), how long its units remember and which units carry the calls
(W30). ai-interactions/preregistration.md, 14.11.2026.

    python -m aivis.phase2.lstm weights            # CPU, the released checkpoint only
    python -m aivis.phase2.lstm gates [--device cuda]   # the dev event clips of the event set
    python -m aivis.phase2.lstm ablate             # W31: units of the last layer set to their background mean
    python -m aivis.phase2.lstm all

weights: L2 norm of every tensor of the released Whale-VAD (table wvad_weights) and, per LSTM layer, direction
and gate (input, forget, cell, output), the norms of the input and recurrent weights and the mean bias (table
wvad_gates). readout: share of the classifier's absolute weight on the forward half of the last BiLSTM layer
(PyTorch puts the forward direction first), per raw output and per class (table wvad_readout; BMABZ = outputs
0 to 2, D = 3 and 4, BP = 5 and 6, as aivis.models.whalevad).

gates: every dev event clip of the event set whose box is a label (source label), Whale-VAD's own 30 s tiles.
The LSTM input (feat_proj) is taken from the model, then both layers are run again step by step with the same
weights so the gates can be read; the re-run must reproduce the model's own last-layer output (largest
difference printed, W30 asks for 1e-4). Per unit (layer, direction, 128 units):
    tau      time constant of the forget gate, -0.02 s / ln f (frames are 20 ms), median over all frames,
             from a histogram with log-spaced bins between 1 ms and 1000 s
    sd       standard deviation of the unit's output over all frames (dead below 0.01, W29)
    d_<cls>  separation of call frames (inside label boxes of that class) from background frames (more than
             5 s from the box) in the same clips: (mean call - mean background) / pooled sd
Tables wvad_units (one row per unit) and wvad_memory (per layer and direction: median tau, share of units
with tau above 5 s, dead units, units with abs d above 1 per class); fig 14b.

ablate (W31): the dev labels of the W25 item set (aivis.phase2.readout items) that Whale-VAD hits. Unit sets of
the last layer: the backward units with abs d'(BP) above 1 (wvad_units) and the 10 forward units with the
largest estimated contribution to BP (classifier weight, mean of the two BP outputs, x d'(BP) x sd), plus 200
random sets of the same size and direction. A set is replaced by its mean over background frames (as W8); the
classifier is applied to the stored last-layer output, so one forward pass per label serves every set. Score:
the event score of the label's class (mean probability inside the box), relative to the unablated score.
Table wvad_ablate (per label and set) and the summary printed.
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
import torch

from .. import paths
from . import adapters, common, events
from .common import CLASSES, say

GROUPS = {"bmabz": [0, 1, 2], "d": [3, 4], "bp": [5, 6]}
HOP_S = 0.02
TAU_BINS = np.logspace(-3, 3, 601)
GATES = ("input", "forget", "cell", "output")


def tag(msg):
    say("lstm", msg)


def lstm_module(ad) -> torch.nn.LSTM:
    return ad.net.lstm


def weights(a) -> None:
    sd = torch.load(paths.weights("whalevad"), map_location="cpu", weights_only=True)
    rows = [{"tensor": k, "shape": "x".join(map(str, v.shape)), "norm": float(v.float().norm()),
             "max_abs": float(v.float().abs().max())} for k, v in sd.items() if v.dtype.is_floating_point]
    W = pd.DataFrame(rows)
    common.save_table(W, "wvad_weights")
    g = []
    for layer in (0, 1):
        for d, suf in (("forward", ""), ("backward", "_reverse")):
            wi, wh = sd[f"lstm.weight_ih_l{layer}{suf}"], sd[f"lstm.weight_hh_l{layer}{suf}"]
            b = sd[f"lstm.bias_ih_l{layer}{suf}"] + sd[f"lstm.bias_hh_l{layer}{suf}"]
            H = wh.shape[1]
            for k, name in enumerate(GATES):
                sl = slice(k * H, (k + 1) * H)
                g.append({"layer": layer + 1, "direction": d, "gate": name, "w_in": float(wi[sl].norm()),
                          "w_rec": float(wh[sl].norm()), "bias_mean": float(b[sl].mean())})
    G = pd.DataFrame(g)
    common.save_table(G, "wvad_gates")
    C = sd["classifier.weight"].abs()
    H2 = C.shape[1] // 2
    ro = [{"output": k, "cls": next(c for c, ks in GROUPS.items() if k in ks),
           "forward_share": float(C[k, :H2].sum() / C[k].sum())} for k in range(C.shape[0])]
    for c, ks in GROUPS.items():
        ro.append({"output": -1, "cls": c, "forward_share": float(C[ks, :H2].sum() / C[ks].sum())})
    R = pd.DataFrame(ro)
    common.save_table(R, "wvad_readout")
    small = W[W.norm < 0.01]
    pd.set_option("display.width", 200)
    tag(f"{len(W)} tensors, {len(small)} with norm below 0.01" + (":\n" + small.to_string(index=False) if len(small) else ""))
    tag("smallest norms:\n" + W.nsmallest(8, "norm").round(4).to_string(index=False))
    tag("LSTM gates (norms of input and recurrent weights, mean bias):\n" + G.round(3).to_string(index=False))
    tag("W30 (b), share of the classifier's absolute weight on the forward half:\n"
        + R[R.output < 0].round(3).to_string(index=False))


def run_lstm(lstm: torch.nn.LSTM, x: torch.Tensor):
    """Both layers and directions step by step. x (B, T, 64). Returns the last layer's output (B, T, 256), and
    per (layer, direction): forget gates and outputs, each (B, T, H)."""
    H = lstm.hidden_size
    out = {}
    inp = x
    for layer in range(lstm.num_layers):
        hs = []
        for d, suf in (("forward", ""), ("backward", "_reverse")):
            wi = getattr(lstm, f"weight_ih_l{layer}{suf}")
            wh = getattr(lstm, f"weight_hh_l{layer}{suf}")
            b = getattr(lstm, f"bias_ih_l{layer}{suf}") + getattr(lstm, f"bias_hh_l{layer}{suf}")
            xs = inp if d == "forward" else inp.flip(1)
            pre = xs @ wi.T + b
            B, T, _ = pre.shape
            h = pre.new_zeros(B, H)
            c = pre.new_zeros(B, H)
            hseq, fseq = [], []
            for t in range(T):
                z = pre[:, t] + h @ wh.T
                i_, f_, g_, o_ = z.split(H, dim=1)
                i_, f_, o_ = torch.sigmoid(i_), torch.sigmoid(f_), torch.sigmoid(o_)
                c = f_ * c + i_ * torch.tanh(g_)
                h = o_ * torch.tanh(c)
                hseq.append(h)
                fseq.append(f_)
            hseq, fseq = torch.stack(hseq, 1), torch.stack(fseq, 1)
            if d == "backward":
                hseq, fseq = hseq.flip(1), fseq.flip(1)
            out[(layer + 1, d)] = (fseq, hseq)
            hs.append(hseq)
        inp = torch.cat(hs, dim=-1)
    return inp, out


class Acc:
    """Per-unit running statistics for one (layer, direction)."""

    def __init__(self, H: int):
        self.hist = np.zeros((H, len(TAU_BINS) + 1))
        self.n = 0
        self.s = np.zeros(H)
        self.s2 = np.zeros(H)
        self.cls = {c: {k: [0, np.zeros(H), np.zeros(H)] for k in ("call", "bg")} for c in CLASSES}

    def add(self, f: np.ndarray, h: np.ndarray, call: dict, bg: dict):
        tau = -HOP_S / np.log(np.clip(f, 1e-12, 1 - 1e-12))          # (T, H)
        idx = np.digitize(tau, TAU_BINS)
        for u in range(f.shape[1]):
            self.hist[u] += np.bincount(idx[:, u], minlength=len(TAU_BINS) + 1)
        self.n += h.shape[0]
        self.s += h.sum(0)
        self.s2 += (h ** 2).sum(0)
        for c in CLASSES:
            for k, sel in (("call", call.get(c)), ("bg", bg.get(c))):
                if sel is not None and sel.any():
                    e = self.cls[c][k]
                    e[0] += int(sel.sum())
                    e[1] += h[sel].sum(0)
                    e[2] += (h[sel] ** 2).sum(0)

    def units(self) -> pd.DataFrame:
        cum = np.cumsum(self.hist, axis=1)
        med = np.array([TAU_BINS[min(np.searchsorted(c, c[-1] / 2), len(TAU_BINS) - 1)] for c in cum])
        mean = self.s / max(self.n, 1)
        sd = np.sqrt(np.maximum(self.s2 / max(self.n, 1) - mean ** 2, 0))
        t = pd.DataFrame({"unit": np.arange(len(mean)), "tau": med, "sd": sd})
        for c in CLASSES:
            (n1, s1, q1), (n0, s0, q0) = self.cls[c]["call"], self.cls[c]["bg"]
            if n1 and n0:
                m1, m0 = s1 / n1, s0 / n0
                v1, v0 = np.maximum(q1 / n1 - m1 ** 2, 0), np.maximum(q0 / n0 - m0 ** 2, 0)
                t[f"d_{c}"] = (m1 - m0) / np.sqrt((v1 + v0) / 2 + 1e-12)
            else:
                t[f"d_{c}"] = np.nan
        return t


def gates(a) -> None:
    ad = adapters.load("whalevad", a.device)
    lstm = lstm_module(ad)
    ev = events.load()
    ev = ev[(ev.source == "label") & (ev.split == "validation")]
    if a.limit:
        ev = ev.head(a.limit)
    accs: dict = {}
    worst = 0.0
    got: dict = {}
    hooks = [ad.net.feat_proj.register_forward_hook(lambda _m, _i, o: got.__setitem__("proj", o)),
             ad.net.classifier.register_forward_pre_hook(lambda _m, inp: got.__setitem__("lstm2", inp[0]))]
    timer = common.Timer("gates", 60)
    try:
        for k, r in enumerate(ev.itertuples()):
            x = torch.from_numpy(events.clip(r)["audio"][None].astype(np.float32))
            box = events.event_box(r)
            for s, e in ad.tiles(x.shape[1]):
                with torch.no_grad():
                    feat = ad.features(x, s, e)
                    ad.net(feat)
                    last, per = run_lstm(lstm, got["proj"])
                    worst = max(worst, float((last - got["lstm2"]).abs().max()))
                T = last.shape[1]
                t = s / common.SR + np.arange(T) * HOP_S + 128 / common.SR
                call = {box.cls: (t >= box.t0) & (t <= box.t1)}
                bg = {box.cls: (t < box.t0 - 5) | (t > box.t1 + 5)}
                for key, (f, h) in per.items():
                    if key not in accs:
                        accs[key] = Acc(h.shape[-1])
                    accs[key].add(f[0].cpu().numpy(), h[0].cpu().numpy(), call, bg)
            timer.tick(k + 1, len(ev))
    finally:
        for hk in hooks:
            hk.remove()
    tag(f"{len(ev)} event clips; largest difference of the re-run LSTM to the model's own output: {worst:.2e}")
    U = pd.concat([acc.units().assign(layer=l, direction=d) for (l, d), acc in sorted(accs.items())], ignore_index=True)
    common.save_table(U, "wvad_units")
    M = []
    for (l, d), g in U.groupby(["layer", "direction"]):
        row = {"layer": l, "direction": d, "median_tau": float(g.tau.median()), "tau_above_5s": float((g.tau > 5).mean()),
               "dead": float((g.sd < 0.01).mean()), "check_max_diff": worst}
        for c in CLASSES:
            row[f"units_d_{c}"] = int((g[f"d_{c}"].abs() > 1).sum())
        M.append(row)
    M = pd.DataFrame(M)
    common.save_table(M, "wvad_memory")
    pd.set_option("display.width", 200)
    tag("per layer and direction (tau in s):\n" + M.round(3).to_string(index=False))


def unit_sets(seed: int = 0, n_random: int = 200) -> dict[str, np.ndarray]:
    """Columns of the last layer's output (forward 0 to 127, backward 128 to 255) for every set."""
    U = common.load_table("wvad_units")
    sd = torch.load(paths.weights("whalevad"), map_location="cpu", weights_only=True)
    w_bp = sd["classifier.weight"][GROUPS["bp"]].mean(0).numpy()
    L2 = U[U.layer == 2].copy()
    L2["col"] = np.where(L2.direction == "forward", 0, 128) + L2.unit.to_numpy()
    L2["contrib"] = w_bp[L2.col.to_numpy()] * L2.d_bp * L2.sd
    bwd = L2[(L2.direction == "backward") & (L2.d_bp.abs() > 1)].col.to_numpy()
    fwd = L2[L2.direction == "forward"].nlargest(10, "contrib").col.to_numpy()
    rng = np.random.default_rng(seed)
    sets = {"backward BP-selective": bwd, "forward top contributors": fwd}
    pool_b = np.setdiff1d(np.arange(128, 256), bwd)
    pool_f = np.setdiff1d(np.arange(0, 128), fwd)
    for k in range(n_random):
        sets[f"random backward {k}"] = rng.choice(pool_b, len(bwd), replace=False)
        sets[f"random forward {k}"] = rng.choice(pool_f, len(fwd), replace=False)
    return sets


def ablate(a) -> None:
    from . import readout, represent
    from .span import background_mean_lstm
    ad = adapters.load("whalevad", a.device)
    it = pd.read_parquet(readout.OUT / "items.parquet")
    it = it[(it.kind == "label") & (it.hit_whalevad == True)]          # noqa: E712
    if a.limit:
        it = it.groupby("cls", group_keys=False).head(a.limit)
    sets = unit_sets()
    names = list(sets)
    mean = background_mean_lstm(ad, events.load(), n=40).float().cpu().numpy()
    W = ad.net.classifier.weight.detach().float().cpu().numpy()
    b = ad.net.classifier.bias.detach().float().cpu().numpy()
    got = {}
    hk = ad.net.classifier.register_forward_pre_hook(lambda _m, inp: got.__setitem__("z", inp[0]))
    rows, worst = [], 0.0
    timer = common.Timer("ablate", 60)
    try:
        for n, r in enumerate(it.itertuples()):
            x = torch.from_numpy(represent.item_audio(r)[None].astype(np.float32))
            box = represent.item_box(r)
            parts = {k: [] for k in ["orig"] + names}
            for s, e in ad.tiles(x.shape[1]):
                with torch.no_grad():
                    _, p7_model, _ = ad.net(ad.features(x, s, e))
                z = got["z"][0].float().cpu().numpy()                      # (T, 256)
                base = z @ W.T + b
                worst = max(worst, float(np.abs(1 / (1 + np.exp(-base)) - p7_model[0].float().cpu().numpy()).max()))
                for k in ["orig"] + names:
                    if k == "orig":
                        lg = base
                    else:
                        c = sets[k]
                        lg = base - (z[:, c] - mean[c]) @ W[:, c].T
                    p7 = 1 / (1 + np.exp(-lg))
                    p3 = np.stack([p7[:, g].max(1) for g in GROUPS.values()], axis=1)
                    parts[k].append((s, torch.from_numpy(p3[None])))
            sc = {}
            for k, v in parts.items():
                p = ad.stitch(v)[0].numpy()
                f0, f1 = adapters.frame_span(box, p.shape[0])
                sc[k] = float(p[f0:f1, box.ci].mean())
            for k in names:
                rows.append({"item_id": int(r.item_id), "label_id": int(r.label_id), "cls": r.cls, "set": k,
                             "kind": "random backward" if k.startswith("random backward") else
                             "random forward" if k.startswith("random forward") else k,
                             "score_orig": sc["orig"], "score": sc[k],
                             "rel": sc[k] / sc["orig"] if sc["orig"] > 1e-6 else np.nan})
            timer.tick(n + 1, len(it))
    finally:
        hk.remove()
    tag(f"{len(it)} labels; classifier re-applied to the stored output matches the model to {worst:.1e}")
    T = pd.DataFrame(rows)
    common.save_table(T, "wvad_ablate")
    cost = T.assign(cost=1 - T.rel).groupby(["cls", "set", "kind"]).cost.median().reset_index()
    pd.set_option("display.width", 200)
    for c in CLASSES:
        g = cost[cost.cls == c]
        if not len(g):
            continue
        rb, rf = g[g.kind == "random backward"].cost, g[g.kind == "random forward"].cost
        named = g[~g.kind.str.startswith("random")].set_index("set").cost
        line = ", ".join(f"{k} {v:.3f}" for k, v in named.items())
        tag(f"{c} (n = {T[T.cls == c].item_id.nunique()}): median cost {line}; random backward 95th percentile "
            f"{rb.quantile(0.95):.3f} (median {rb.median():.3f}), random forward 95th percentile {rf.quantile(0.95):.3f} "
            f"(median {rf.median():.3f})")


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("step", choices=["weights", "gates", "ablate", "all"])
    p.add_argument("--device", default="cpu")
    p.add_argument("--limit", type=int, help="test: only the first n event clips")
    a = p.parse_args(argv)
    a.device = common.device(a.device)
    for s in (["weights", "gates", "ablate"] if a.step == "all" else [a.step]):
        {"weights": weights, "gates": gates, "ablate": ablate}[s](a)


if __name__ == "__main__":
    main()
