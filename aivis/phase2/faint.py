"""Are the calls every NAVE seed misses simply too faint? (W24, ai-interactions/preregistration.md)

    python -m aivis.phase2.faint [--bg dev|all]      # CPU, Phase I tables only, a few seconds

Every dev label gets a predicted detection probability from its SNR. The label table's snr_db is
(call + noise) / noise, the Phase I probes use call / noise, so the label SNR is converted first
(aivis.phase1.probes.snr_to_call_ratio, floor -10 dB). The curve of a model and class is its Phase I snr
probe: the 40 probe calls of the class pasted at -12 to +12 dB, mean detection per 3 dB step over the probe
calls in the two dev backgrounds (casey2017, kerguelen2015), linear in dB between the steps and constant
beyond them. --bg all takes all four probe backgrounds (a check, not the registered curve). The probe calls
are clear calls, so the curve is if anything optimistic for real faint calls.

Tables (outputs/phase2/tables):
    faint_labels    one row per dev label: SNR on both scales, Phase I group, hit and predicted probability
                    per model (hit_<m>, pred_<m>)
    faint_summary   per model, class and group: n, observed recall, mean predicted probability. Groups: all
                    labels, missed by the model, missed by all five NAVE seeds, missed by all seven models
    faint_bins      per model, class and SNR bin (call / noise): n, observed and predicted recall (fig 13a)
    faint_curves    the curves (model, cls, snr_db, detection)
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from . import common
from .common import CLASSES, MODELS

DEV_BG = ("casey2017", "kerguelen2015")
BIN_EDGES = [-np.inf, -6, -3, 0, 3, 6, 9, np.inf]
BIN_NAMES = ["below -6", "-6 to -3", "-3 to 0", "0 to 3", "3 to 6", "6 to 9", "9 and above"]
GROUPS = ["all labels", "missed by the model", "missed by all 5 NAVE seeds", "missed by all 7 models"]


def tag(msg):
    common.say("faint", msg)


def call_db(snr_db: np.ndarray) -> np.ndarray:
    """Label SNR ((call + noise) / noise, dB) -> call / noise in dB, as snr_to_call_ratio (floor 0.1)."""
    r = np.maximum(10 ** (np.asarray(snr_db, float) / 10) - 1, 0.1)
    return 10 * np.log10(r)


def curves(bg: str = "dev") -> pd.DataFrame:
    pr = common.load_table("probe_results", phase=1)
    s = pr[(pr.probe == "snr") & pr.model.isin(MODELS)]
    if bg == "dev":
        s = s[s.bg_site.isin(DEV_BG)]
    if s.empty:
        raise SystemExit("no snr probe rows in probe_results (aivis.phase1.probes collect)")
    c = (s.groupby(["model", "cls", "value"]).detected.agg(detection="mean", n="size").reset_index()
         .rename(columns={"value": "snr_db"}))
    return c


def predict(cv: pd.DataFrame, model: str, cls: str, x_db: np.ndarray) -> np.ndarray:
    g = cv[(cv.model == model) & (cv.cls == cls)].sort_values("snr_db")
    if g.empty:
        return np.full(len(x_db), np.nan)
    return np.interp(x_db, g.snr_db.to_numpy(float), g.detection.to_numpy(float))   # constant beyond the ends


def labels() -> pd.DataFrame:
    w = common.load_table("labels_wide_loso", phase=1)
    keep = ["label_id", "dataset", "filename", "cls", "fine", "snr_db"] + [f"hit_{m}" for m in MODELS]
    lab = w[keep].copy()
    try:
        sa = common.load_table("seed_agree_labels", phase=1)
        lab = lab.merge(sa[["label_id", "n_seeds_hit"]], on="label_id", how="left")
    except FileNotFoundError:
        tag("seed_agree_labels missing: the NAVE seed groups are left out")
        lab["n_seeds_hit"] = np.nan
    lab = lab[np.isfinite(lab.snr_db.to_numpy(float))].reset_index(drop=True)
    for m in MODELS:
        lab[f"hit_{m}"] = lab[f"hit_{m}"].astype(bool)
    lab["snr_call_db"] = call_db(lab.snr_db.to_numpy())
    lab["snr_bin"] = pd.cut(lab.snr_call_db, BIN_EDGES, labels=BIN_NAMES, right=False).astype(str)
    lab["missed_all_seeds"] = lab.n_seeds_hit.eq(0)
    lab["missed_all_7"] = lab.missed_all_seeds & ~lab.hit_yolo & ~lab.hit_whalevad
    return lab


def summarise(lab: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows, bins = [], []
    for m in MODELS:
        for c in CLASSES:
            g = lab[lab.cls == c]
            sets = {"all labels": g, "missed by the model": g[~g[f"hit_{m}"]],
                    "missed by all 5 NAVE seeds": g[g.missed_all_seeds], "missed by all 7 models": g[g.missed_all_7]}
            for name, s in sets.items():
                if len(s):
                    rows.append({"model": m, "cls": c, "group": name, "n": len(s), "observed": float(s[f"hit_{m}"].mean()),
                                 "predicted": float(s[f"pred_{m}"].mean()),
                                 "median_snr_call_db": float(s.snr_call_db.median())})
            for b in BIN_NAMES:
                s = g[g.snr_bin == b]
                if len(s):
                    bins.append({"model": m, "cls": c, "snr_bin": b, "bin_index": BIN_NAMES.index(b), "n": len(s),
                                 "observed": float(s[f"hit_{m}"].mean()), "predicted": float(s[f"pred_{m}"].mean())})
    return pd.DataFrame(rows), pd.DataFrame(bins)


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--bg", choices=["dev", "all"], default="dev", help="probe backgrounds of the curve")
    a = p.parse_args(argv)
    cv = curves(a.bg)
    lab = labels()
    for m in MODELS:
        lab[f"pred_{m}"] = np.nan
        for c in CLASSES:
            sel = (lab.cls == c).to_numpy()
            lab.loc[sel, f"pred_{m}"] = predict(cv, m, c, lab.loc[sel, "snr_call_db"].to_numpy())
    S, B = summarise(lab)
    suffix = "" if a.bg == "dev" else "_allbg"
    common.save_table(cv, f"faint_curves{suffix}")
    common.save_table(lab, f"faint_labels{suffix}")
    common.save_table(S, f"faint_summary{suffix}")
    common.save_table(B, f"faint_bins{suffix}")
    pd.set_option("display.width", 200)
    snr50 = []
    for (m, c), g in cv.groupby(["model", "cls"]):
        g = g.sort_values("snr_db")
        d = g.detection.to_numpy()
        x = g.snr_db.to_numpy()
        k = np.flatnonzero(d >= 0.5)
        if len(k) == 0:
            v = np.nan
        elif k[0] == 0:
            v = x[0]
        else:
            i = k[0]
            v = x[i - 1] + (0.5 - d[i - 1]) / (d[i] - d[i - 1]) * (x[i] - x[i - 1])
        snr50.append({"model": m, "cls": c, "snr50": v})
    tag(f"curves from the snr probe ({'dev backgrounds ' + ', '.join(DEV_BG) if a.bg == 'dev' else 'all four backgrounds'}), "
        "SNR where half the probe calls are found (call / noise, dB):\n"
        + pd.DataFrame(snr50).pivot(index="cls", columns="model", values="snr50").reindex(CLASSES).round(1).to_string())
    miss = S[S.group == "missed by all 5 NAVE seeds"]
    if len(miss):
        tag("W24, labels all five NAVE seeds miss: n, median SNR (call / noise) and the detection probability "
            "each model's curve predicts (mean):\n"
            + miss.pivot_table(index="cls", columns="model", values="predicted").reindex(CLASSES).round(3).to_string()
            + "\n  n: " + ", ".join(f"{c} {int(miss[(miss.cls == c) & (miss.model == 'nave')].n.iloc[0])}"
                                    for c in CLASSES if len(miss[(miss.cls == c) & (miss.model == 'nave')]))
            + "\n  median SNR: " + ", ".join(f"{c} {miss[(miss.cls == c) & (miss.model == 'nave')].median_snr_call_db.iloc[0]:.1f} dB"
                                            for c in CLASSES if len(miss[(miss.cls == c) & (miss.model == 'nave')])))
    allr = S[S.group == "all labels"]
    tag("all dev labels, observed recall (LOSO) against the recall the SNR curve predicts:\n"
        + allr.pivot_table(index="cls", columns="model", values=["observed", "predicted"]).reindex(CLASSES).round(3).to_string())
    tag("per SNR bin (call / noise), NAVE observed / predicted:\n"
        + B[B.model == "nave"].pivot_table(index="snr_bin", columns="cls", values=["observed", "predicted"])
        .reindex(BIN_NAMES).round(2).to_string())


if __name__ == "__main__":
    main()
