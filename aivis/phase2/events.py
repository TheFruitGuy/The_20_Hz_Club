"""The common Phase II event set: the events every Phase II analysis explains.

    python -m aivis.phase2.events build      # draft from the Phase I tables (fixed seed)
    python -m aivis.phase2.events show       # counts per category, class and site
    python -m aivis.phase2.events freeze     # copy the draft to results/phase2/event_set.csv (12 Nov)

The draft is rebuilt from the Phase I tables whenever they change. On 12 November both pairs agree on
the categories and the quotas, then `freeze` writes results/phase2/event_set.csv with its sha256 into
logs/decisions.md; from then on every analysis reads the frozen set and nobody edits it.

Categories (theme = hypothesis of the plan; quotas per class unless noted):
    ref_hit_all        hit by all three, clearer half of the SNR range              8   reference   C2
    miss_all_clear     missed by all three, clearer half                            8   labels      C11
    miss_all_faint     missed by all three, fainter half                            5   SNR         C4, C5
    only_<model>       hit by this model only                                       5   per model   C2 to C9
    d_lowsnr_miss      D, lowest SNR quarter, missed by at least two models         10  total       H4
    tile_edge          centre within 3 s of a NAVE tile edge, missed by NAVE        10  total       C8 (E2)
    kerg_z_drift       Kerguelen 2014/15 Z-calls (bmz) hit by NAVE, clear           10  total       C6 (F1)
    transient_near     a burst > 10 dB above the call elsewhere in its NAVE tile    10  total       C4
    merged_bp          BP pulses that NAVE merges with a neighbour                  10  total       C2, C7
    yolo_duplicate     YOLO boxes that repeat a box already matched to the label    10  total       C2 (C1)
    fa_shared          false alarm of two or more models (dev sites)                8              C11
    fa_only_<model>    false alarm of this model only (dev sites)                   3   per model   C9, C11
    eval_ddu_d_all     DDU, D detections of all three models                        10  total       C9
    eval_ddu_yolo_only DDU, detections of YOLO only                                 10  total       C9
    eval_kerg_z_all    Kerguelen 2019/20, Z-call detections of all three            10  total       C6
Variants (built on the fly by clip()):
    orig        the 60 s around the event, centre at 37.5 s
    transient   orig plus a 0.5 s burst 30 dB above the call's band power, 10 s before it (ref_hit_all)
    level+20    orig x 10 (ref_hit_all; the magnitude-channel finding of H1, H2)
    paste<hz>   the cut-out call shifted by hz (0, -0.6, -1.0, +0.6) and pasted into the event's own
                background at its own SNR (kerg_z_drift; paste0 is the reference)
    native      the real NAVE tile that contains the call, so the call keeps its edge position (tile_edge)
"""
from __future__ import annotations

import argparse
import hashlib
import zlib
from datetime import date

import numpy as np
import pandas as pd

from .. import paths
from ..phase1 import probes as p1probes
from . import common
from .adapters import Box
from .common import CENTRE_S, CLASSES, CLIP_S, MODELS, P1_TABLES, RESULTS, SR, say

SEED = 2026
DRAFT = RESULTS / "event_set_draft.csv"
FROZEN = RESULTS / "event_set.csv"
NAVE_STEP_S, NAVE_TILE_S = 58.0, 60.0

VARIANTS = {"ref_hit_all": ["orig", "transient", "level+20"],
            "kerg_z_drift": ["orig", "paste0", "paste-0.6", "paste-1.0", "paste+0.6"],
            "tile_edge": ["orig", "native"]}
THEMES = {"ref_hit_all": "C2", "miss_all_clear": "C11", "miss_all_faint": "C4 C5", "d_lowsnr_miss": "H4",
          "tile_edge": "C8", "kerg_z_drift": "C6", "transient_near": "C4", "merged_bp": "C2 C7",
          "yolo_duplicate": "C2", "fa_shared": "C11", "eval_ddu_d_all": "C9", "eval_ddu_yolo_only": "C9",
          "eval_kerg_z_all": "C6"}


def tag(msg: str) -> None:
    say("events", msg)


# ------------------------------------------------------------------------------ inputs

def _p1(name: str) -> pd.DataFrame | None:
    f = P1_TABLES / f"{name}.parquet"
    return pd.read_parquet(f) if f.exists() else None


def file_durations() -> dict[tuple[str, str], float]:
    st = _p1("site_stats")
    if st is not None and "duration_s" in st:
        return {(r.dataset, r.filename): float(r.duration_s) for r in st.itertuples()}
    return {}


def class_bands(lab: pd.DataFrame) -> dict[str, tuple[float, float]]:
    """Typical band of each class (median low and high frequency of the dev labels), used for events
    that come without a band (frame-model detections)."""
    g = lab.groupby("cls")[["low_frequency", "high_frequency"]].median()
    return {c: (float(g.loc[c, "low_frequency"]), float(g.loc[c, "high_frequency"])) for c in g.index}


def fits(centre: np.ndarray, dur: np.ndarray) -> np.ndarray:
    return (centre - CENTRE_S >= 0) & (centre + (CLIP_S - CENTRE_S) <= dur)


def _sample(df: pd.DataFrame, n: int, rng: np.random.Generator, by: str | None = None) -> pd.DataFrame:
    """n rows, spread as evenly as possible over the values of `by` (sites, for example)."""
    if df.empty or n <= 0:
        return df.iloc[:0]
    if by is None or df[by].nunique() <= 1:
        return df.sample(min(n, len(df)), random_state=int(rng.integers(1 << 31)))
    groups = [g.sample(frac=1, random_state=int(rng.integers(1 << 31))) for _, g in df.groupby(by)]
    out, i = [], 0
    while len(out) < n and any(i < len(g) for g in groups):
        for g in groups:
            if i < len(g) and len(out) < n:
                out.append(g.iloc[i])
        i += 1
    return pd.DataFrame(out)


# ------------------------------------------------------------------------------- build

def build(seed: int = SEED) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    w = _p1("labels_wide_loso")
    if w is None:
        raise FileNotFoundError(f"{P1_TABLES / 'labels_wide_loso.parquet'} is missing (Phase I anatomy first)")
    durs = file_durations()
    w = w.copy()
    w["centre"] = (w.start_s + w.end_s) / 2
    w["file_dur"] = [durs.get((d, f), 3600.0) for d, f in zip(w.dataset, w.filename)]
    w = w[fits(w.centre.to_numpy(), w.file_dur.to_numpy()) & (w.duration <= 25)]
    snr_med = w.groupby("cls").snr_db.transform("median")
    out = []

    def add(rows: pd.DataFrame, category: str, source: str = "label"):
        if rows.empty:
            tag(f"{category}: no candidates")
            return
        r = rows.copy()
        r["category"] = category
        r["source"] = source
        out.append(r)

    hit = {m: w[f"hit_{m}"].astype(bool) for m in MODELS}
    n_hit = sum(hit[m].astype(int) for m in MODELS)
    for c in CLASSES:
        wc = w.cls == c
        add(_sample(w[wc & (n_hit == 3) & (w.snr_db >= snr_med)], 8, rng, "dataset"), "ref_hit_all")
        add(_sample(w[wc & (n_hit == 0) & (w.snr_db >= snr_med)], 8, rng, "dataset"), "miss_all_clear")
        add(_sample(w[wc & (n_hit == 0) & (w.snr_db < snr_med)], 5, rng, "dataset"), "miss_all_faint")
        for m in MODELS:
            add(_sample(w[wc & hit[m] & (n_hit == 1)], 5, rng, "dataset"), f"only_{m}")
    d = w[w.cls == "d"]
    add(_sample(d[(d.snr_db <= d.snr_db.quantile(0.25)) & (n_hit[d.index] <= 1)], 10, rng, "dataset"), "d_lowsnr_miss")
    # tile edges: distance of the centre to the nearest edge of the NAVE tile that NAVE's averaging uses
    edge = tile_edge_distance(w.centre.to_numpy())
    add(_sample(w[(edge <= 3) & ~hit["nave"]], 10, rng, "cls"), "tile_edge")
    kz = w[w.dataset.isin(["kerguelen2014", "kerguelen2015"]) & (w.fine == "bmz") & hit["nave"] & (w.snr_db >= snr_med)]
    add(_sample(kz, 10, rng, "dataset"), "kerg_z_drift")
    tr = _p1("transient_vs_recall")
    if tr is not None:
        loud = set(tr.loc[tr.burst_vs_call > 10, "label_id"])
        add(_sample(w[w.label_id.isin(loud)], 10, rng, "cls"), "transient_near")
    if "out_nave" in w:
        add(_sample(w[(w.cls == "bp") & (w.out_nave == "merged")], 10, rng, "dataset"), "merged_bp")
    labels = pd.concat(out, ignore_index=True) if out else pd.DataFrame()

    # events and regions of the models
    ev_rows = []
    eo = _p1("event_outcomes_loso")
    bands = class_bands(w)
    if eo is not None:
        eo = eo.copy()
        eo["centre"] = (eo.start_s + eo.end_s) / 2
        eo["file_dur"] = [durs.get((d_, f), 3600.0) for d_, f in zip(eo.dataset, eo.filename)]
        eo = eo[fits(eo.centre.to_numpy(), eo.file_dur.to_numpy()) & ((eo.end_s - eo.start_s) <= 25)]
        dup = eo[(eo.model == "yolo") & (eo.outcome == "duplicate")]
        ev_rows.append(_sample(dup, 10, rng, "cls").assign(category="yolo_duplicate", source="event"))
    reg = _p1("regions_loso")
    lab_all = _p1("labels_validation")
    if reg is not None:
        reg = reg.copy()
        reg["start_s"] = reg.t0 - common_epochs(reg.filename)
        reg["end_s"] = reg.t1 - common_epochs(reg.filename)
        reg["centre"] = (reg.start_s + reg.end_s) / 2
        reg["file_dur"] = [durs.get((d_, f), 3600.0) for d_, f in zip(reg.dataset, reg.filename)]
        reg = reg[fits(reg.centre.to_numpy(), reg.file_dur.to_numpy()) & (reg.duration <= 25)]
        n_models = reg[list(MODELS)].sum(axis=1)
        fa = reg[reg.kind == "false_alarm"]
        fa = fa[~near_label(fa, w if lab_all is None else lab_all, 2.0)]
        nfa = n_models[fa.index]
        for c in CLASSES:
            fc = fa[fa.cls == c]
            ev_rows.append(_sample(fc[nfa[fc.index] >= 2], 8, rng, "dataset").assign(category="fa_shared", source="region"))
            for m in MODELS:
                only = fc[fc[m] & (nfa[fc.index] == 1)]
                ev_rows.append(_sample(only, 3, rng, "dataset").assign(category=f"fa_only_{m}", source="region"))
        ev_ = reg[reg.kind == "any"]
        ddu = ev_[ev_.dataset.str.startswith("ddu")]
        nm = n_models[ddu.index]
        ev_rows.append(_sample(ddu[(ddu.cls == "d") & (nm == 3)], 10, rng, "dataset").assign(category="eval_ddu_d_all", source="region"))
        ev_rows.append(_sample(ddu[ddu.yolo & (nm == 1)], 10, rng, "cls").assign(category="eval_ddu_yolo_only", source="region"))
        kg = ev_[ev_.dataset.isin(["kerguelen2019", "kerguelen2020"]) & (ev_.cls == "bmabz") & (n_models[ev_.index] == 3)]
        ev_rows.append(_sample(kg, 10, rng, "dataset").assign(category="eval_kerg_z_all", source="region"))
    events = pd.concat([e for e in ev_rows if len(e)], ignore_index=True) if ev_rows else pd.DataFrame()
    return finish(labels, events, bands, durs, rng)


def tile_edge_distance(centre: np.ndarray) -> np.ndarray:
    """Seconds from a file position to the nearest edge of NAVE's 60 s tiles (every 58 s)."""
    k = np.floor(centre / NAVE_STEP_S)
    edges = np.stack([k * NAVE_STEP_S, (k + 1) * NAVE_STEP_S, k * NAVE_STEP_S + NAVE_TILE_S,
                      (k - 1) * NAVE_STEP_S + NAVE_TILE_S])
    return np.abs(edges - centre[None, :]).min(axis=0)


def near_label(reg: pd.DataFrame, lab: pd.DataFrame, margin: float) -> np.ndarray:
    """True for regions that overlap a dev label of any class (with a margin in seconds)."""
    out = np.zeros(len(reg), bool)
    by_file = {k: g for k, g in lab.groupby(["dataset", "filename"])}
    for i, r in enumerate(reg.itertuples()):
        g = by_file.get((r.dataset, r.filename))
        if g is not None:
            out[i] = bool(((g.start_s < r.end_s + margin) & (g.end_s > r.start_s - margin)).any())
    return out


def common_epochs(filenames: pd.Series) -> np.ndarray:
    from ..phase1.core import epochs
    return epochs(filenames)


def finish(labels: pd.DataFrame, events: pd.DataFrame, bands: dict, durs: dict, rng) -> pd.DataFrame:
    cols = ["category", "source", "dataset", "filename", "cls", "fine", "label_id", "p1_event_id", "p1_model",
            "start_s", "end_s", "low_frequency", "high_frequency", "snr_db", "out_yolo", "out_whalevad", "out_nave",
            "fired_yolo", "fired_whalevad", "fired_nave"]
    parts = []
    if len(labels):
        L = labels.assign(p1_event_id=-1, p1_model="", fired_yolo=np.nan, fired_whalevad=np.nan, fired_nave=np.nan)
        for m in MODELS:
            if f"out_{m}" not in L:
                L[f"out_{m}"] = ""
        parts.append(L.reindex(columns=cols))
    if len(events):
        E = events.copy()
        E["label_id"] = E.get("gt_match", pd.Series(-1, index=E.index)).fillna(-1)
        E["p1_event_id"] = E.get("event_id", pd.Series(-1, index=E.index)).fillna(-1)
        E["p1_model"] = E.get("model", pd.Series("", index=E.index)).fillna("")
        E["fine"] = ""
        E["snr_db"] = np.nan
        for m in MODELS:
            E[f"out_{m}"] = ""
            E[f"fired_{m}"] = E[m].astype(float) if m in E else np.nan
        lo = E.get("low_frequency", pd.Series(np.nan, index=E.index))
        hi = E.get("high_frequency", pd.Series(np.nan, index=E.index))
        E["low_frequency"] = lo.where(lo.notna(), E.cls.map(lambda c: bands.get(c, (5, 120))[0]))
        E["high_frequency"] = hi.where(hi.notna(), E.cls.map(lambda c: bands.get(c, (5, 120))[1]))
        parts.append(E.reindex(columns=cols))
    ev = pd.concat(parts, ignore_index=True)
    ev = ev.drop_duplicates(["dataset", "filename", "cls", "start_s", "end_s"]).reset_index(drop=True)
    ev["split"] = ev.dataset.map(paths.split_of_site)
    ev["theme"] = ev.category.map(lambda c: THEMES.get(c, THEMES.get(c.rsplit("_", 1)[0], "")))
    ev["theme"] = np.where(ev.category.str.startswith("only_"), "C2 C9", ev.theme)
    ev["theme"] = np.where(ev.category.str.startswith("fa_only_"), "C9 C11", ev.theme)
    ev["clip_start_s"] = (ev.start_s + ev.end_s) / 2 - CENTRE_S
    k = np.floor(((ev.start_s + ev.end_s) / 2) / NAVE_STEP_S)
    ev["native_clip_start_s"] = k * NAVE_STEP_S
    ev["variants"] = ev.category.map(lambda c: " ".join(VARIANTS.get(c, ["orig"])))
    bg = backgrounds(ev, durs, rng)
    ev = ev.join(bg)
    ev.insert(0, "event_id", [f"E{i:03d}" for i in range(len(ev))])
    return ev


def busy_intervals() -> pd.DataFrame:
    """Everything that is not background: dev labels and the events of all models (Phase I, LOSO)."""
    parts = []
    lab = _p1("labels_validation")
    if lab is not None:
        parts.append(lab[["dataset", "filename", "start_s", "end_s"]])
    for m in MODELS:
        e = _p1(f"events_{m}_loso")
        if e is not None:
            parts.append(e[["dataset", "filename", "start_s", "end_s"]])
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=["dataset", "filename", "start_s", "end_s"])


def backgrounds(ev: pd.DataFrame, durs: dict, rng) -> pd.DataFrame:
    """For every event a 60 s stretch of the same file (else the same site) with no label within 5 s and no
    event of any model: the background that the masking in idea 7 puts in place of the covered cells."""
    busy = busy_intervals()
    by_file = {k: g for k, g in busy.groupby(["dataset", "filename"])}
    rows = []
    for r in ev.itertuples():
        dur = durs.get((r.dataset, r.filename), 3600.0)
        b = by_file.get((r.dataset, r.filename))
        cand = np.arange(0, max(dur - CLIP_S, 0) + 1e-9, 1.0)
        ok = np.ones(len(cand), bool)
        if b is not None:
            for s, e in zip(b.start_s.to_numpy(), b.end_s.to_numpy()):
                ok &= ~((cand < e + 5) & (cand + CLIP_S > s - 5))
        if ok.any():
            c = cand[ok]
            best = c[np.argmin(np.abs(c - r.clip_start_s))]
            rows.append({"bg_filename": r.filename, "bg_start_s": float(best), "bg_same_file": True})
            continue
        site_files = [f for (d, f) in durs if d == r.dataset] or [r.filename]
        found = None
        for _ in range(200):
            f = site_files[int(rng.integers(len(site_files)))]
            dur_f = durs.get((r.dataset, f), 3600.0)
            if dur_f < CLIP_S + 10:
                continue
            t0 = float(rng.uniform(0, dur_f - CLIP_S))
            bf = by_file.get((r.dataset, f))
            if bf is None or not ((bf.start_s < t0 + CLIP_S + 5) & (bf.end_s > t0 - 5)).any():
                found = (f, t0)
                break
        f, t0 = found or (r.filename, 0.0)
        rows.append({"bg_filename": f, "bg_start_s": t0, "bg_same_file": False})
    return pd.DataFrame(rows, index=ev.index)


# ------------------------------------------------------------------------------- read

def load(frozen_only: bool = False) -> pd.DataFrame:
    """The frozen set if it exists, else the draft (with a warning)."""
    if FROZEN.exists():
        return pd.read_csv(FROZEN, keep_default_na=False, na_values=[""])
    if frozen_only:
        raise FileNotFoundError(f"{FROZEN} does not exist yet (python -m aivis.phase2.events freeze)")
    if not DRAFT.exists():
        raise FileNotFoundError(f"{DRAFT} is missing (python -m aivis.phase2.events build)")
    tag("using the DRAFT event set (not frozen yet)")
    return pd.read_csv(DRAFT, keep_default_na=False, na_values=[""])


def event_box(ev, variant: str = "orig") -> Box:
    start = ev.native_clip_start_s if variant == "native" else ev.clip_start_s
    return Box(float(ev.start_s - start), float(ev.end_s - start),
               float(ev.low_frequency), float(ev.high_frequency), str(ev.cls))


def variants_of(ev) -> list[str]:
    return str(ev.variants).split()


def background(ev) -> np.ndarray:
    return common.read(ev.split, ev.dataset, ev.bg_filename, float(ev.bg_start_s), CLIP_S)


def clip(ev, variant: str = "orig") -> dict:
    """Audio of one event variant: {'audio', 'background', 'box', 'variant'} (60 s each)."""
    bg = background(ev)
    if variant == "native":
        x = common.read(ev.split, ev.dataset, ev.filename, float(ev.native_clip_start_s), CLIP_S)
        return {"audio": x, "background": bg, "box": event_box(ev, "native"), "variant": variant}
    box = event_box(ev)
    x = common.read(ev.split, ev.dataset, ev.filename, float(ev.clip_start_s), CLIP_S)
    if variant == "orig":
        pass
    elif variant == "level+20":
        x = x * 10.0
    elif variant == "transient":
        lo, hi = box.f0, box.f1
        call_bp = p1probes.band_power(x[int(box.t0 * SR):max(int(box.t1 * SR), int(box.t0 * SR) + 2)], lo, hi)
        rng = np.random.default_rng(zlib.crc32(str(ev.event_id).encode()))
        burst = rng.standard_normal(int(0.5 * SR)) * np.exp(-np.linspace(0, 5, int(0.5 * SR)))
        burst *= np.sqrt(call_bp * 10 ** 3 / max(p1probes.band_power(burst, lo, hi), 1e-30))
        s = int((box.centre - 10 - 0.25) * SR)
        x = x.copy()
        x[s:s + len(burst)] += burst
    elif variant.startswith("paste"):
        x = paste_shifted(ev, box, bg, float(variant[5:] or 0))
    else:
        raise ValueError(f"unknown variant {variant!r}")
    return {"audio": x, "background": bg, "box": box, "variant": variant}


def paste_shifted(ev, box: Box, bg: np.ndarray, hz: float) -> np.ndarray:
    """Cut the call out (band-pass, 0.5 s margins, tapered), shift it by hz (single sideband) and paste it
    into the background at its own SNR, at the same clip position (as the Phase I shift probe)."""
    pad = 0.5
    dur = float(ev.end_s - ev.start_s)
    lo, hi = float(ev.low_frequency), float(ev.high_frequency)
    seg = common.read(ev.split, ev.dataset, ev.filename, float(ev.start_s) - pad, dur + 2 * pad)
    cut = p1probes.bandpass(seg, lo, hi) * p1probes.taper(len(seg), int(0.3 * SR))
    noise_ctx = common.read(ev.split, ev.dataset, ev.filename, float(ev.start_s) - 20, 15)
    n_noise = p1probes.band_noise(noise_ctx, lo, hi)
    core = cut[int(pad * SR):-int(pad * SR) or None]
    p_call = max(p1probes.band_power(core, lo, hi) - n_noise, 1e-30)
    snr = float(ev.snr_db) if pd.notna(ev.snr_db) else 6.0
    ratio = p1probes.snr_to_call_ratio(snr)
    nb = p1probes.band_noise(bg, lo, hi)
    gain = np.sqrt(ratio * nb / p_call)
    sig = p1probes.ssb_shift(cut, hz)
    x = bg.copy()
    s = int(round((box.t0 - pad) * SR))
    e = min(s + len(sig), len(x))
    x[max(s, 0):e] += gain * sig[max(0, -s):e - s]
    return x


# -------------------------------------------------------------------------------- cli

def cmd_build(a) -> None:
    ev = build(a.seed)
    DRAFT.parent.mkdir(parents=True, exist_ok=True)
    ev.to_csv(DRAFT, index=False, float_format="%.4f")
    tag(f"draft: {len(ev)} events -> {DRAFT}")
    show(ev)


def show(ev: pd.DataFrame | None = None) -> None:
    ev = load() if ev is None else ev
    pd.set_option("display.width", 200)
    tab = ev.pivot_table(index="category", columns="cls", values="event_id", aggfunc="count", fill_value=0)
    tab["total"] = tab.sum(axis=1)
    print(tab.to_string())
    print(ev.groupby("dataset").size().rename("events").to_string())
    print(f"{len(ev)} events, {sum(len(variants_of(r)) for r in ev.itertuples())} clips with the variants, "
          f"{int((~ev.bg_same_file.astype(bool)).sum())} with a background from another file")


def cmd_freeze(a) -> None:
    if FROZEN.exists() and not a.force:
        raise SystemExit(f"{FROZEN} exists; it is frozen. Use --force only if the group decided to redo it.")
    if not DRAFT.exists():
        raise SystemExit("no draft (python -m aivis.phase2.events build)")
    FROZEN.write_bytes(DRAFT.read_bytes())
    sha = hashlib.sha256(FROZEN.read_bytes()).hexdigest()[:16]
    line = (f"| {date.today().strftime('%d.%m.%Y')} | Phase II event set frozen: results/phase2/event_set.csv "
            f"(sha256 {sha}, {len(pd.read_csv(FROZEN))} events) | common ground for both pairs; no edits after "
            f"this date | {a.who} |\n")
    with open(paths.LOGS / "decisions.md", "a", encoding="utf-8") as f:
        f.write(line)
    tag(f"frozen -> {FROZEN} (sha256 {sha}); line added to logs/decisions.md, commit both")


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("step", choices=["build", "show", "freeze"])
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--force", action="store_true")
    p.add_argument("--who", default="group")
    a = p.parse_args(argv)
    {"build": cmd_build, "show": lambda a: show(), "freeze": cmd_freeze}[a.step](a)


if __name__ == "__main__":
    main()
