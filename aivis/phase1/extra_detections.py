import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.ndimage import median_filter
from scipy.stats import ks_2samp, spearmanr
from tqdm import tqdm

try:
    import tomllib
except ModuleNotFoundError:
    import tomli
    sys.modules["tomllib"] = tomli

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "aivis-whale-detectors"))

from aivis.phase1 import core
from decode_sweep import CLS
from seed_agreement import events, hit, load_p
from shift_max_dev import pass_path, r3

QS = [0.1, 0.25, 0.5, 0.75, 0.9]
GROUPS = ["dev labelled calls", "plain events", "TTA events that plain also has", "TTA extra events"]
COL = dict(zip(GROUPS, ["#222222", "#0077BB", "#009988", "#EE7733"]))


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=666)
    p.add_argument("--real-sites", nargs="+", default=["kerguelen2019", "kerguelen2020"])
    p.add_argument("--real-files-per-site", type=int, default=40)
    p.add_argument("--dev-sites", nargs="+", default=["casey2017", "kerguelen2014", "kerguelen2015"])
    p.add_argument("--tta-shifts", nargs="+", type=float, default=[0.0, 0.5, 1.0])
    p.add_argument("--thr-plain", nargs=3, type=float, default=[0.85, 0.70, 0.30])
    p.add_argument("--thr-tta", nargs=3, type=float, default=[0.85, 0.80, 0.50])
    p.add_argument("--overlap-iou", type=float, default=0.001)
    p.add_argument("--smoke", action="store_true")
    return p.parse_args()


def main():
    a = parse_args()
    out = HERE / "extra_detections_outputs"
    out.mkdir(exist_ok=True)
    from aivis.recordings import list_recordings
    real = []
    for s in a.real_sites:
        rs = list_recordings(split="evaluation", sites=[s])
        step = max(1, int(np.ceil(len(rs) / a.real_files_per_site)))
        real += rs[::step][:a.real_files_per_site]
    if a.smoke:
        real = real[:3] + real[-3:]
    dev = list_recordings(split="validation", sites=a.dev_sites)
    ts = [r3(t) for t in a.tta_shifts]
    gt = core.load_labels("validation", a.dev_sites)
    fe_real = core.epochs(pd.Series([r.filename for r in real]))
    fe_dev = core.epochs(pd.Series([r.filename for r in dev]))
    m_real = pd.to_datetime(fe_real, unit="s", utc=True).month.to_numpy()
    m_dev = pd.to_datetime(fe_dev, unit="s", utc=True).month.to_numpy()
    h_real = np.array([r.duration_s for r in real]) / 3600
    h_dev = np.array([r.duration_s for r in dev]) / 3600
    hours = h_real.sum()
    print(f"seed {a.seed} | {len(real)} real files ({hours:.0f} h) from {a.real_sites} | TTA = max over shifts {ts} Hz | "
          f"thresholds plain {a.thr_plain}, TTA {a.thr_tta} (bmabz, d, bp) | an event counts as extra when it has no temporal overlap (IoU >= {a.overlap_iou}) with a plain event")
    rows = []
    for i, r in enumerate(tqdm(real, desc="events", unit="file")):
        pp = load_p(pass_path(a.seed, r, 0.0))
        pt = np.max([load_p(pass_path(a.seed, r, t)) for t in ts], axis=0)
        for ci, c in enumerate(CLS):
            ps, pe = events(median_filter(pp[:, ci], size=25), np.float64(a.thr_plain[ci]))
            ts_, te_ = events(median_filter(pt[:, ci], size=25), np.float64(a.thr_tta[ci]))
            extra = ~hit(ts_, te_, ps, pe, a.overlap_iou)
            lost = ~hit(ps, pe, ts_, te_, a.overlap_iou)
            rows += [{"kind": "tta", "file": i, "cls": c, "s": s, "e": e, "unmatched": bool(x)} for s, e, x in zip(ts_, te_, extra)]
            rows += [{"kind": "plain", "file": i, "cls": c, "s": s, "e": e, "unmatched": bool(x)} for s, e, x in zip(ps, pe, lost)]
    E = pd.DataFrame(rows)
    E["duration"] = E.e - E.s
    E["month"] = m_real[E.file.to_numpy()]
    E.to_csv(out / "extra_detections_events.csv", index=False)

    srows = []
    for c in CLS:
        pl = E[(E.cls == c) & (E.kind == "plain")]
        tt = E[(E.cls == c) & (E.kind == "tta")]
        srows.append({"cls": c, "plain_per_h": len(pl) / hours, "tta_per_h": len(tt) / hours, "tta_over_plain": len(tt) / max(len(pl), 1),
                      "extra_per_h": tt.unmatched.sum() / hours, "share_of_tta_events_that_are_extra": tt.unmatched.mean(),
                      "plain_events_lost_per_h": pl.unmatched.sum() / hours})
    S = pd.DataFrame(srows)
    S.to_csv(out / "extra_detections_summary.csv", index=False)
    print("\nevents per hour on the real 2019/20 files: plain NAVE, with TTA, and how many TTA events have no plain counterpart")
    print(S.round(3).to_string(index=False))

    drows, dur = [], {}
    for c in CLS:
        g = {GROUPS[0]: gt[gt.cls == c].duration.to_numpy(),
             GROUPS[1]: E[(E.cls == c) & (E.kind == "plain")].duration.to_numpy(),
             GROUPS[2]: E[(E.cls == c) & (E.kind == "tta") & (~E.unmatched)].duration.to_numpy(),
             GROUPS[3]: E[(E.cls == c) & (E.kind == "tta") & E.unmatched].duration.to_numpy()}
        dur[c] = g
        for k, v in g.items():
            q = np.quantile(v, QS) if len(v) else [np.nan] * len(QS)
            ks = ks_2samp(v, g[GROUPS[0]]).statistic if len(v) and k != GROUPS[0] else np.nan
            drows.append({"cls": c, "group": k, "n": len(v), **{f"q{int(x * 100)}_s": y for x, y in zip(QS, q)}, "ks_vs_dev_labels": ks})
    D = pd.DataFrame(drows)
    D.to_csv(out / "extra_detections_durations.csv", index=False)
    print("\nduration in seconds (quantiles); ks_vs_dev_labels is the distance to the duration distribution of the labelled dev calls (0 = identical)")
    print(D.round(2).to_string(index=False))

    mrows = []
    for c in CLS:
        for m in range(1, 13):
            hr, hd = h_real[m_real == m].sum(), h_dev[m_dev == m].sum()
            if hr == 0 and hd == 0:
                continue
            sel = E[(E.cls == c) & (E.month == m)]
            mrows.append({"cls": c, "month": m, "real_files": int((m_real == m).sum()), "real_h": hr, "dev_h": hd,
                          "plain_per_h": (sel.kind == "plain").sum() / hr if hr else np.nan,
                          "tta_extra_per_h": ((sel.kind == "tta") & sel.unmatched).sum() / hr if hr else np.nan,
                          "dev_labels_per_h": ((gt.cls == c) & (gt.month == m)).sum() / hd if hd else np.nan})
    Mo = pd.DataFrame(mrows)
    Mo.to_csv(out / "extra_detections_months.csv", index=False)
    print("\nper calendar month: hours of real audio, plain events per hour, extra TTA events per hour, and labelled dev calls per hour")
    for c in CLS:
        print(f"\n{c}")
        print(Mo[Mo.cls == c].drop(columns="cls").round(2).to_string(index=False))
        sub = Mo[(Mo.cls == c) & (Mo.real_h >= 2) & (Mo.dev_h >= 10)]
        if len(sub) >= 4:
            print(f"Spearman over {len(sub)} months with at least 2 h real and 10 h dev audio: extra vs dev labels {spearmanr(sub.tta_extra_per_h, sub.dev_labels_per_h)[0]:.2f}, "
                  f"plain vs dev labels {spearmanr(sub.plain_per_h, sub.dev_labels_per_h)[0]:.2f}")
        else:
            print(f"only {len(sub)} months with at least 2 h real and 10 h dev audio, too few for a rank correlation")

    fig, ax = plt.subplots(2, 3, figsize=(15, 8))
    for i, c in enumerate(CLS):
        for k in GROUPS:
            v = np.sort(dur[c][k])
            if len(v):
                ax[0, i].plot(v, np.arange(1, len(v) + 1) / len(v), color=COL[k], label=f"{k} (n={len(v)})")
        ax[0, i].set_xlim(0, 30)
        ax[0, i].set_xlabel("event duration (s)")
        ax[0, i].set_ylabel("cumulative share")
        ax[0, i].set_title(f"{c}: durations")
        ax[0, i].legend(fontsize=7)
        sub = Mo[Mo.cls == c]
        for col, k in [("plain_per_h", GROUPS[1]), ("tta_extra_per_h", GROUPS[3]), ("dev_labels_per_h", GROUPS[0])]:
            v = sub[col].to_numpy(dtype=float)
            if np.nanmax(v) > 0:
                ax[1, i].plot(sub.month, v / np.nanmax(v), marker="o", color=COL[k], label=col)
        ax[1, i].set_xlabel("month")
        ax[1, i].set_ylabel("rate, scaled to its own maximum")
        ax[1, i].set_title(f"{c}: month profile")
        ax[1, i].legend(fontsize=7)
    fig.suptitle(f"Extra detections from shift+max on real 2019/20 audio, seed {a.seed}")
    fig.tight_layout()
    fig.savefig(out / "extra_detections.png", dpi=130, bbox_inches="tight")
    plt.close(fig)
    print(f"\nresults in {out}")


if __name__ == "__main__":
    main()
