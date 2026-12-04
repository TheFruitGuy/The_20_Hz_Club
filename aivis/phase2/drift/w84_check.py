"""W84: does the chained shift+max recover the Z-call drift in the other NAVE seeds too?

Reads outputs/phase2/drift/tta_drift_checks_outputs/tta_drift_checks_scores_seed<N>.csv (written by
drift_dc_offset_chained_shift.py), takes BMABZ recall and F1 on the joined dev sites at threshold step 0.05,
and checks each seed against the registration in ai-interactions/preregistration.md:

    holds    plain recall below 0.35 at 0.5 Hz and below 0.20 at 0.75 Hz drift, shift+max recall at least 0.50 at
             both, and shift+max F1 under drift within 0.03 of the plain undrifted F1
    fails    shift+max recall below 0.45 at either drift, or shift+max F1 more than 0.05 below the undrifted F1
    neither  anything in between

    python aivis/phase2/drift/w84_check.py                  seeds 0 1 42 1337 (and 666 if its table is there)
    python aivis/phase2/drift/w84_check.py --seeds 0 1      some seeds
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

OUT = Path(__file__).resolve().parents[3] / "outputs" / "phase2" / "drift" / "tta_drift_checks_outputs"
GRID = "0.05"
DRIFTS = ("0.5", "0.75")
PLAIN_BELOW = {"0.5": 0.35, "0.75": 0.20}
REC_HOLD, REC_FAIL, F1_HOLD, F1_FAIL = 0.50, 0.45, 0.03, 0.05


def values(seed: int) -> dict | None:
    f = OUT / f"tta_drift_checks_scores_seed{seed}.csv"
    if not f.exists():
        return None
    R = pd.read_csv(f, dtype={"grid": str})
    R = R[R.grid.astype(float).round(4) == float(GRID)]
    q = R.quantity.str.lower()

    def get(system: str, m: str) -> float:
        r = R[(R.system == system) & (q == f"{m}_bmabz")]
        if len(r) != 1:
            raise SystemExit(f"seed {seed}: no single row for {system!r} {m}_BMABZ at grid {GRID} in {f.name}")
        return float(r.estimate.iloc[0])

    v = {"R nd": get("no drift plain", "r"), "F1 nd": get("no drift plain", "f1")}
    for d in DRIFTS:
        v[f"R {d} plain"] = get(f"drift {d} Hz plain", "r")
        v[f"R {d} s+m"] = get(f"drift {d} Hz BMABZ-only TTA on drifted audio", "r")
        v[f"F1 {d} s+m"] = get(f"drift {d} Hz BMABZ-only TTA on drifted audio", "f1")
    return v


def verdict(v: dict) -> tuple[str, list[str]]:
    why_not, fail = [], []
    for d in DRIFTS:
        if v[f"R {d} plain"] >= PLAIN_BELOW[d]:
            why_not.append(f"plain recall at {d} Hz {v[f'R {d} plain']:.2f}, not below {PLAIN_BELOW[d]}")
        if v[f"R {d} s+m"] < REC_HOLD:
            why_not.append(f"shift+max recall at {d} Hz {v[f'R {d} s+m']:.2f} < {REC_HOLD}")
        if v[f"R {d} s+m"] < REC_FAIL:
            fail.append(f"shift+max recall at {d} Hz below {REC_FAIL}")
        gap = v[f"F1 {d} s+m"] - v["F1 nd"]
        if abs(gap) > F1_HOLD:
            why_not.append(f"F1 at {d} Hz {gap:+.3f} from undrifted")
        if gap < -F1_FAIL:
            fail.append(f"F1 at {d} Hz more than {F1_FAIL} below undrifted")
    if fail:
        return "fails", fail
    return ("holds", []) if not why_not else ("neither", why_not)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 42, 1337, 666])
    a = ap.parse_args()
    rows, notes = [], []
    for s in a.seeds:
        v = values(s)
        if v is None:
            if s != 666:
                print(f"seed {s}: no table in {OUT}")
            continue
        verd, why = verdict(v)
        rows.append({"seed": s, **{k: round(x, 3) for k, x in v.items()}, "W84": verd})
        notes += [f"seed {s}: {w}" for w in why]
    if not rows:
        return
    T = pd.DataFrame(rows).set_index("seed")
    print(f"BMABZ on the joined dev sites, threshold step {GRID} (nd = no drift, s+m = chained shift+max)\n")
    print(T.to_string())
    reg = T.drop(index=666, errors="ignore")
    if len(reg):
        print("\nmean of the registered seeds:")
        print(reg.drop(columns="W84").mean().round(3).to_string())
        print(f"\nW84 over seeds {list(reg.index)}: " + ("holds" if (reg.W84 == "holds").all() else
              "fails" if (reg.W84 == "fails").any() else "neither"))
    for n in notes:
        print(n)


if __name__ == "__main__":
    main()
