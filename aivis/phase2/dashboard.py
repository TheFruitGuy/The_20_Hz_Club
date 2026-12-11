"""Interactive results dashboard, for the course repo or for the homepage.

    python -m aivis.phase2.dashboard [--outputs outputs] [--out docs/index.html]
    python -m aivis.phase2.dashboard --target homepage --homepage ../homepage

course (default): one self-contained HTML page (docs/index.html), light, in the style of the slides.
homepage: the same views in the dark Fjord style of matthiasnagl.dev, split into a page body
(src/pages/whale-detectors.html), a stylesheet, a script, a data script and one audio file per example minute,
because the homepage allows no inline scripts, inline styles or data: audio. Its build.py does the rest.

Reads outputs/ and, where that is missing (a fresh clone), the copy of the needed files in results/phase2/dashboard.

Four linked views on the tables and maps the slide figures are drawn from: example minutes with every model's
scores, the Phase I probes as ICE curves (one line per call), the chorus cue (saliency, band removal, retraining per
seed and site) and the missed calls (saliency on misses, matched pairs, copied labels). Code next to this file:
dashboard.js (all views, colours from the theme below), dashboard_course.html and .css, dashboard_home.html and .css.
Models and call types never share a colour, and the task view colours only the call types.

Example minutes: every outputs/phase2/lecture/minute_<key>.npz that dashboard_minutes wrote (they hold the audio).
Without them the page shows the two older files, example.npz (the slide minute) and hero.npz. The slide minute then
takes its sound from the slide 2 video (deck_options example_video); its Google Slides version
(slide2_example_minute.mp4) starts with 2 s of silence, use --audio-lead 2 with it. Without ffmpeg there is no sound.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
import subprocess
import tempfile
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
MODELS = ["yolo", "whalevad", "nave"]
CLASSES = ["bmabz", "d", "bp"]
SR, NFFT, HOP = 250, 256, 25
FREQS = np.arange(NFFT // 2 + 1) * SR / NFFT
F_LO, F_HI = 5.0, 110.0
FSEL = (FREQS >= F_LO) & (FREQS <= F_HI)
SITES = ["casey2017", "kerguelen2014", "kerguelen2015"]
SPEED = 8
MINUTES = [  # key of minute_<key>.npz, older file with the same window, note in the list
    ("slide", "example", "the minute on the slides"),
    ("d", "hero", None),
    ("bp", None, None),
    ("z", None, None),
    ("casey", None, None),
]
OLD_FILES = {"example": "2015-03-30T03-00-00_000.wav", "hero": "2014-03-25T01-00-00_000.wav"}

THEMES = {
    "course": {  # light, models as on the slides
        "models": {"yolo": "#8A949C", "whalevad": "#026E97", "nave": "#E8702A"},
        "classes": {"bmabz": "#5A8F29", "d": "#9B4DCA", "bp": "#6D4C1F"},
        "ink": "#1F2327", "grey": "#5B6770", "grid": "#E3E7EA", "bg": "#FFFFFF", "panel": "#F6F7F8",
        "frame": "#C9D0D5", "tick": "#AAB2B8", "axis": "#8A949C", "track": "#FFFFFF", "neutral": "#4F5B64",
        "play": "#1F2327", "band": "#B8860B", "bandFill": "#FBF3DF", "ctrl": "#1F2327", "ctrlFill": "#F1F3F5",
        "ctrlDot": "#C3CACF",
        "pitch": {"fill": "#FDF0E7", "line": "#E8702A", "old": "#A9B8A0", "new": "#5A8F29", "newText": "#3E6B17",
                  "oldOp": 0.6, "newOp": 0.9},
        "ret": {"normal": "#5B6770", "flat": "#B8860B", "trans": "#E8702A"},
        "spec": {"lo": [255, 255, 255], "hi": [25, 25, 25]},
        "over": {"lo": [255, 255, 255], "hi": [97, 97, 97], "tint": [192, 40, 40]},
        "sal": {"a": [255, 255, 255], "b": [205, 52, 44], "c": [92, 14, 10], "k": 0.55},
        "txt": {"more": "Darker", "sal": "Red", "flat": "gold", "trans": "Orange"},
    },
    "homepage": {  # Fjord dark, palette 1 "meadow calls": fjord tones for the models, yellow, green, sage for the calls
        "models": {"yolo": "#E6EEF2", "whalevad": "#B8925A", "nave": "#5E9FD6"},
        "classes": {"bmabz": "#F5E27A", "d": "#4CAF6E", "bp": "#A9CBBB"},
        "ink": "#E6EEF2", "grey": "#A3B4C0", "grid": "#1C3242", "bg": "#0B1620", "panel": "#10202D",
        "frame": "#2A4255", "tick": "#3B5468", "axis": "#7F95A4", "track": "#15293A", "neutral": "#7F95A4",
        "play": "#E6EEF2", "band": "#F5E27A", "bandFill": "#2A2816", "ctrl": "#7F95A4", "ctrlFill": "#15293A",
        "ctrlDot": "#4A6274",
        "pitch": {"fill": "#15324A", "line": "#5E9FD6", "old": "#8FA3B2", "new": "#FF9F80", "newText": "#FF9F80",
                  "oldOp": 0.3, "newOp": 0.55},
        "ret": {"normal": "#7F95A4", "flat": "#5E9FD6", "trans": "#5E9FD6"},
        "spec": {"lo": [7, 17, 26], "hi": [214, 228, 238], "gamma": 1.7},
        "over": {"lo": [7, 17, 26], "hi": [120, 140, 156], "tint": [226, 178, 64], "gamma": 1.6},
        "sal": {"a": [11, 22, 32], "b": [217, 169, 58], "c": [255, 241, 184], "k": 0.55},
        "txt": {"more": "Brighter", "sal": "Gold", "flat": "blue", "trans": "Filled blue"},
    },
}

PROBES = {  # probe -> (title, axis label, value shown for the unchanged call or None)
    "shift": ("pitch shift", "pitch shift of the call (Hz)", None),
    "level": ("loudness of the whole clip", "level change of the whole clip (dB)", 0.0),
    "snr": ("call level against the background", "call over background in its band (dB)", None),
    "transient": ("loud burst near the call", "burst level above the call (dB), mean of 5 positions", 0.0),
    "context": ("original audio kept around the call", "seconds of original audio kept on each side", 30.0),
    "position": ("position in the model window", "call centre in a 120 s clip (s)", None),
    "trunc_start": ("call cut short, start kept", "share of the call kept", 1.0),
    "trunc_end": ("call cut short, end kept", "share of the call kept", 1.0),
}


def b64(a: np.ndarray) -> str:
    return base64.b64encode(np.ascontiguousarray(a).tobytes()).decode()


def u8(a: np.ndarray, lo: float, hi: float) -> np.ndarray:
    return np.clip(255 * (a.astype(np.float32) - lo) / max(hi - lo, 1e-9), 0, 255).astype(np.uint8)


def img(a: np.ndarray, lo=None, hi=None) -> dict:
    """A map on the common grid, cut to F_LO..F_HI, as 8 bit with the low frequencies in the last row."""
    a = np.asarray(a, dtype=np.float32)[FSEL][::-1]
    lo = float(np.nanpercentile(a, 20)) if lo is None else lo
    hi = float(np.nanpercentile(a, 99.7)) if hi is None else hi
    return {"w": int(a.shape[1]), "h": int(a.shape[0]), "d": b64(u8(a, lo, hi))}


def rnd(x, n=3):
    return None if x is None or (isinstance(x, float) and np.isnan(x)) else round(float(x), n)


def sound(x=None, video: Path | None = None, lead: float = 0.0) -> bytes | None:
    """The minute SPEED times faster as AAC (m4a bytes), from its samples x (at SR) or from the slide 2 video."""
    import wave
    with tempfile.TemporaryDirectory() as d:
        f = Path(d) / "a.m4a"
        if x is not None:
            x = np.asarray(x, dtype=np.float64)
            x = x - x.mean()
            x = x / max(float(np.abs(x).max()), 1e-12) * 0.9
            ramp = np.linspace(0, 1, int(0.05 * SR))
            x[:len(ramp)] *= ramp
            x[-len(ramp):] *= ramp[::-1]
            w = Path(d) / "a.wav"
            with wave.open(str(w), "wb") as h:
                h.setnchannels(1)
                h.setsampwidth(2)
                h.setframerate(SR * SPEED)
                h.writeframes((x * 32767).astype("<i2").tobytes())
            src = ["-i", str(w)]
        elif video is not None and video.exists():
            src = ["-ss", f"{lead:g}", "-i", str(video), "-vn", "-t", f"{60 / SPEED:g}"]
        else:
            return None
        try:
            r = subprocess.run(["ffmpeg", "-v", "error", "-y", *src, "-ar", "44100", "-c:a", "aac", "-b:a", "96k", str(f)],
                               capture_output=True)
        except FileNotFoundError:
            return None
        if r.returncode != 0 or not f.exists():
            return None
        return f.read_bytes()


def when(filename: str | None, t0: float) -> str | None:
    """Start of the minute by the clock of the recording, from the file name and the offset."""
    try:
        d = datetime.strptime(filename[:19], "%Y-%m-%dT%H-%M-%S") + timedelta(seconds=t0)
    except (TypeError, ValueError):
        return None
    return f"{d.day} {d:%B %Y}, from {d:%H:%M}"


def minute(f: Path, key: str, note: str | None, W: pd.DataFrame, video: Path | None, lead: float) -> dict:
    """One 60 s window as lecture example or dashboard_minutes saved it."""
    z = np.load(f, allow_pickle=True)
    site, t0 = str(z["dataset"]), float(z["t0"])
    fn = str(z["filename"]) if "filename" in z.files else OLD_FILES.get(f.stem)
    out = {"key": key, "note": note, "site": site, "when": when(fn, t0), "spec": img(z["spec"]), "fine": None,
           "labels": [[rnd(v, 2) for v in r[:4]] + [CLASSES[int(r[4])]] for r in z["labels"]],
           "found": {m: [bool(v) for v in z[f"found_{m}"]] for m in MODELS}, "tracks": {}}
    if fn is not None:  # the kind of each label, by the same selection that wrote the file
        L = W[(W.dataset == site) & (W.filename == fn) & (W.end_s > t0) & (W.start_s < t0 + 60)]
        if len(L) == len(out["labels"]) and np.allclose(L.start_s.to_numpy() - t0, z["labels"][:, 0], atol=0.02):
            out["fine"] = ["copy" if (k == "bpd" and site == "kerguelen2015") else k for k in L.fine]
    for m in MODELS:
        t = np.asarray(z[f"track_{m}"], dtype=np.float32)
        n = 600
        edges = np.linspace(0, len(t), n + 1).astype(int)
        pooled = np.stack([t[a:max(b, a + 1)].max(axis=0) for a, b in zip(edges[:-1], edges[1:])])
        out["tracks"][m] = {c: [rnd(v) for v in pooled[:, i]] for i, c in enumerate(CLASSES)}
    if "audio" in z.files:
        out["audio"] = sound(x=z["audio"])
    else:
        out["audio"] = sound(video=video, lead=lead) if key == "slide" else None
    return out


def minutes(root: Path, video: Path | None, lead: float) -> list:
    """Every example minute there is: minute_<key>.npz of dashboard_minutes, else the older file of the same window."""
    W = pd.read_parquet(root / "phase1" / "tables" / "labels_wide_loso.parquet")[["dataset", "filename", "start_s", "end_s", "fine"]]
    L = root / "phase2" / "lecture"
    out, used = [], set()
    for key, old, note in MINUTES:
        f = L / f"minute_{key}.npz"
        if not f.exists() and old is not None:
            f = L / f"{old}.npz"
        if f.exists():
            out.append(minute(f, key, note, W, video, lead))
            used.add(f.name)
    for f in sorted(L.glob("minute_*.npz")):
        if f.name not in used:
            out.append(minute(f, f.stem[len("minute_"):], None, W, video, lead))
    return out


def probes(root: Path) -> dict:
    P = pd.read_parquet(root / "phase1" / "tables" / "probe_results.parquet")
    base = P[P.probe == "base"]
    out = {}
    for p, (title, xlabel, base_at) in PROBES.items():
        g = P[P.probe == p]
        if base_at is not None:
            g = pd.concat([g, base.assign(value=base_at)])
        out[p] = {"title": title, "xlabel": xlabel, "base": base_at, "cls": {}}
        for c in CLASSES:
            gc = g[g.cls == c]
            if gc.empty:
                continue
            vals = sorted(gc.value.unique())
            calls = gc.drop_duplicates("call_id").sort_values("call_id")
            ids = list(calls.call_id)
            peak = gc.groupby(["model", "call_id", "value"]).peak.mean()
            det = gc.groupby(["model", "call_id", "value"]).detected.mean()
            e = {"values": [float(v) for v in vals],
                 "calls": [{"id": int(r.call_id), "site": r.site, "fine": r.fine, "snr": rnd(r.orig_snr_db, 1)}
                           for r in calls.itertuples()], "peak": {}, "det": {}}
            for m in MODELS:
                e["peak"][m] = [[rnd(peak.get((m, i, v), np.nan)) for v in vals] for i in ids]
                e["det"][m] = [[rnd(det.get((m, i, v), np.nan), 2) for v in vals] for i in ids]
            out[p]["cls"][c] = e
    return out


def thresholds(root: Path) -> dict:
    t = json.loads((root / "phase1" / "tables" / "thresholds.json").read_text())
    return {m: dict(zip(CLASSES, t[m].get("insample_iou0.3", t[m]["default"]))) for m in MODELS}


def chorus(root: Path) -> dict:
    from scipy.ndimage import gaussian_filter
    T = root / "phase2" / "tables"
    z = np.load(root / "phase2" / "lecture" / "saliency.npz")
    zy = np.load(root / "phase2" / "lecture" / "saliency_yolo.npz")
    out = {"maps": {}, "profile": {}, "flatten": {}, "tone": {}}
    for m in MODELS:
        for c in CLASSES:
            a = gaussian_filter(np.asarray((zy if m == "yolo" else z)[f"avg_sal|{m}|{c}"], dtype=np.float32), 0.8)
            out["maps"][f"{m}|{c}"] = img(a, lo=0.0, hi=float(a[FSEL].max()))
    prof = pd.concat([pd.read_parquet(T / "lecture_saliency_profile.parquet"),
                      pd.read_parquet(T / "lecture_saliency_profile_yolo.parquet")])
    prof = prof[(prof.freq >= F_LO) & (prof.freq <= F_HI)].groupby(["model", "cls", "freq"]).rel.mean()
    out["freqs"] = [rnd(f, 2) for f in FREQS[FSEL]]
    for m in MODELS:
        for c in CLASSES:
            out["profile"][f"{m}|{c}"] = [rnd(prof.get((m, c, f), np.nan)) for f in FREQS[FSEL]]
    F = pd.concat([pd.read_parquet(T / "lecture_flatten.parquet"), pd.read_parquet(T / "lecture_flatten_yolo.parquet")])
    for (m, c), g in F.groupby(["model", "cls"]):
        out["flatten"][f"{m}|{c}"] = {"z": [rnd(100 * v, 2) for v in g.drop_z], "ctrl": [rnd(100 * v, 2) for v in g.drop_ctrl],
                                      "site": list(g.dataset), "id": [int(v) for v in g.label_id]}
    tone = pd.concat([pd.read_parquet(T / "lecture_tone.parquet"), pd.read_parquet(T / "lecture_tone_yolo.parquet")])
    for (m, o), g in tone.groupby(["model", "output"]):
        out["tone"][f"{m}|{o}"] = {k: rnd(g[k].median(), 4) for k in ("none", "tone_26", "tone_102")}
    S = pd.read_parquet(T / "cue_sites.parquet")
    S = S[S.labels == "all"]
    out["sites"] = [{"rung": r.rung, "seed": int(r.seed), "site": r.site, "thr": r.thresholds, "tp": int(r.tp),
                     "fp": int(r.fp), "fn": int(r.fn)} for r in S.itertuples()]
    return out


def misses(root: Path) -> dict:
    T = root / "phase2" / "tables"
    z = np.load(root / "phase2" / "lecture" / "misses.npz", allow_pickle=True)
    out = {"examples": [], "pairs": {}}
    for key, title in (("pick|miss_all", "a D-call all three models missed"), ("pick|hit_all", "a D-call all three models found")):
        i = str(int(z[key]))
        e = {"title": title, "meta": str(z[f"{i}|meta"][0]), "box": [rnd(v, 2) for v in z[f"{i}|box"]],
             "spec": img(z[f"{i}|spec"]), "maps": {}}
        for m in MODELS:
            for k in ("sal", "cam_last", "cam_first"):
                a = np.asarray(z[f"{i}|{m}|{k}"], dtype=np.float32)
                a = np.abs(a)
                e["maps"][f"{m}|{k}"] = img(a, lo=0.0, hi=float(np.nanpercentile(a[FSEL], 99.8)))
        out["examples"].append(e)
    M = pd.read_parquet(T / "lecture_misses.parquet")
    S = pd.read_parquet(T / "lecture_misses_sets.parquet")
    W = pd.read_parquet(root / "phase1" / "tables" / "labels_wide_loso.parquet")[["label_id", "fine", "dataset", "duration"]]
    for m in MODELS:
        s = S[S.owner == m].merge(M[M.model == m], on="label_id").merge(W, on="label_id", suffixes=("", "_w"))
        s["focus"] = s.share_box / s.area_box
        s["copy"] = (s.fine == "bpd") & (s.dataset == "kerguelen2015")
        rows = []
        for p, g in s.groupby("pair"):
            a, b = g[g.set == "pair_miss"], g[g.set == "pair_hit"]
            if len(a) != 1 or len(b) != 1:
                continue
            a, b = a.iloc[0], b.iloc[0]
            rows.append({"miss": rnd(a.focus, 2), "hit": rnd(b.focus, 2), "site": [a.dataset, b.dataset],
                         "snr": [rnd(a.snr_db, 1), rnd(b.snr_db, 1)], "id": [int(a.label_id), int(b.label_id)],
                         "dur": [rnd(a.duration, 1), rnd(b.duration, 1)], "copy": bool(a["copy"] or b["copy"]),
                         "bmd": bool(a.fine == "bmd" and b.fine == "bmd")})
        out["pairs"][m] = rows
    D = pd.read_parquet(T / "thr_dclass_missed.parquet")
    out["missed_by_all"] = [{"labels": r.labels, "cls": r.cls, "n": int(r.n), "all": rnd(r.missed_by_all_7),
                             **{m: rnd(getattr(r, f"recall_{m}")) for m in MODELS}} for r in D.itertuples()]
    K = pd.read_parquet(T / "thr_dclass_kinds.parquet")
    out["kinds"] = [{"kind": r.kind, "n": int(r.labels), "dur": rnd(r.median_duration_s, 2), "snr": rnd(r.median_snr_db, 1),
                     **{m: rnd(getattr(r, f"recall_{m}")) for m in MODELS}} for r in K.itertuples()]
    return out


def pitch(root: Path) -> list:
    Z = pd.read_parquet(root / "phase1" / "tables" / "zcall_peak_by_year.parquet")
    return [[int(r.year), rnd(r.hz, 2)] for r in Z.itertuples()]


def overview(root: Path) -> dict:
    W = pd.read_parquet(root / "phase1" / "tables" / "labels_wide_loso.parquet")
    rows = []
    for site in ["all"] + SITES:
        g = W if site == "all" else W[W.dataset == site]
        for c in ["all"] + CLASSES:
            gc = g if c == "all" else g[g.cls == c]
            rows.append({"site": site, "cls": c, "n": int(len(gc)), **{m: rnd(gc[f"hit_{m}"].mean()) for m in MODELS}})
    return {"found": rows}


def default_outputs() -> Path:
    """outputs/ where the runs wrote it, else the copy of the files this page needs in results/phase2/dashboard."""
    o = REPO / "outputs"
    return o if (o / "phase2" / "lecture").exists() else REPO / "results" / "phase2" / "dashboard"


def fill(text: str, values: dict) -> str:
    for k, v in values.items():
        text = text.replace("{{" + k + "}}", v)
    return text


def write_course(data: dict, out: Path) -> None:
    for m in data["minutes"]:
        m["audio"] = None if m["audio"] is None else "data:audio/mp4;base64," + base64.b64encode(m["audio"]).decode()
    html = fill((HERE / "dashboard_course.html").read_text(encoding="utf-8"), {
        **data["theme"]["models"], "CSS": (HERE / "dashboard_course.css").read_text(encoding="utf-8").strip(),
        "JS": (HERE / "dashboard.js").read_text(encoding="utf-8"),
        "DATA": json.dumps(data, separators=(",", ":"), ensure_ascii=False)})
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html, encoding="utf-8")
    print(f"wrote {out} ({out.stat().st_size / 1e6:.1f} MB)")


def write_homepage(data: dict, home: Path) -> None:
    """Page body, stylesheet, scripts and audio files in the homepage repo (src/), named whale-detectors / whales."""
    src = home / "src"
    if not (src / "build.py").exists():
        raise SystemExit(f"{home} is not the homepage repo (no src/build.py)")
    assets = src / "static" / "assets"
    audio = assets / "audio"
    audio.mkdir(parents=True, exist_ok=True)
    for old in audio.glob("whales-*.m4a"):
        old.unlink()
    for m in data["minutes"]:
        if m["audio"] is not None:
            name = f"whales-{m['key']}-{hashlib.sha256(m['audio']).hexdigest()[:8]}.m4a"
            (audio / name).write_bytes(m["audio"])
            m["audio"] = "/assets/audio/" + name
    (assets / "js").mkdir(parents=True, exist_ok=True)
    (assets / "css").mkdir(parents=True, exist_ok=True)
    (assets / "js" / "whales-data.js").write_text(
        "window.WD=" + json.dumps(data, separators=(",", ":"), ensure_ascii=False) + ";\n", encoding="utf-8")
    (assets / "js" / "whales.js").write_text((HERE / "dashboard.js").read_text(encoding="utf-8"), encoding="utf-8")
    (assets / "css" / "whales.css").write_text((HERE / "dashboard_home.css").read_text(encoding="utf-8"), encoding="utf-8")
    page = fill((HERE / "dashboard_home.html").read_text(encoding="utf-8"), data["theme"]["models"])
    (src / "pages" / "whale-detectors.html").write_text(page, encoding="utf-8")
    size = (assets / "js" / "whales-data.js").stat().st_size / 1e6
    print(f"wrote the dashboard into {src} (data {size:.1f} MB, {len(list(audio.glob('whales-*.m4a')))} audio files)")


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--target", choices=list(THEMES), default="course")
    p.add_argument("--outputs", default=str(default_outputs()))
    p.add_argument("--out", default=str(REPO / "docs" / "index.html"), help="course page")
    p.add_argument("--homepage", default=str(REPO.parent / "homepage"), help="homepage repo (target homepage)")
    p.add_argument("--audio", default=str(REPO / "results" / "phase2" / "slides" / "deck_opt_example_video.mp4"))
    p.add_argument("--audio-lead", type=float, default=0.0, help="seconds of silence before the minute starts")
    a = p.parse_args(argv)
    root = Path(a.outputs)
    data = {"theme": THEMES[a.target], "grid": {"flo": F_LO, "fhi": F_HI}, "thr": thresholds(root),
            "minutes": minutes(root, Path(a.audio), a.audio_lead), "probes": probes(root), "chorus": chorus(root),
            "misses": misses(root), "pitch": pitch(root), "overview": overview(root)}
    n = sum(m["audio"] is not None for m in data["minutes"])
    print(f"{len(data['minutes'])} example minutes, {n} with sound")
    if a.target == "course":
        write_course(data, Path(a.out))
    else:
        write_homepage(data, Path(a.homepage))


if __name__ == "__main__":
    main()
