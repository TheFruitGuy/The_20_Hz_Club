"""Lecture techniques applied to our results (ai-interactions/preregistration.md W45, 23.11.2026).

    python -m aivis.phase2.xai shap     # W45 (CPU, seconds): tables xai_shap, xai_shap_importance, xai_shap_cv

SHAP (lecture 4): per class, gradient boosting predicting NAVE's Phase I LOSO hit of every dev label from interpretable
properties of the call (FEATURES), 5-fold cross-validation grouped by file for the accuracy, then SHAP values
(TreeExplainer) of the model fitted on all labels of the class. The ICE and PD plots (lecture 4) of the pitch shift and
SNR probes need no new computation; aivis.phase2.slides draws them from the Phase I and Phase II probe tables.
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from . import common
from .common import CLASSES, say

FEATURES = {"snr_db": "SNR of the call (dB)", "ctx_db": "louder surroundings (dB)", "noise_db": "background level (dB)",
            "duration": "duration (s)", "bandwidth": "bandwidth (Hz)", "peak_freq": "peak frequency (Hz)",
            "n_near": "same-class calls within 15 s", "hour": "hour of day"}


def tag(msg):
    say("xai", msg)


def label_features() -> pd.DataFrame:
    from .norm import bp_neighbours
    W = common.load_table("labels_wide_loso", phase=1)
    L = common.load_table("level_dev")[["label_id", "ctx_db"]]
    X = W.merge(L, on="label_id", how="left")
    X["bandwidth"] = X.high_frequency - X.low_frequency
    X["n_near"] = 0
    for c in CLASSES:
        m = X.cls == c
        X.loc[m, "n_near"] = bp_neighbours(X[m], 0.0, 15.0).to_numpy() - 1
    return X


def shap_step(a) -> None:
    import shap
    from sklearn.ensemble import GradientBoostingClassifier
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import GroupKFold
    X = label_features()
    feats = list(FEATURES)
    rows, imp, cv = [], [], []
    for c in CLASSES:
        d = X[(X.cls == c)].dropna(subset=feats + ["hit_nave"]).reset_index(drop=True)
        y = d.hit_nave.astype(int).to_numpy()
        F = d[feats].to_numpy(dtype=float)
        groups = (d.dataset + "/" + d.filename).to_numpy()
        pred = np.zeros(len(d))
        for tr, te in GroupKFold(n_splits=5).split(F, y, groups):
            m = GradientBoostingClassifier(n_estimators=200, max_depth=3, random_state=a.seed).fit(F[tr], y[tr])
            pred[te] = m.predict_proba(F[te])[:, 1]
        auc = roc_auc_score(y, pred)
        cv.append({"cls": c, "n": len(d), "hit_rate": float(y.mean()), "cv_auc": auc,
                   "cv_accuracy": float(((pred > 0.5) == y).mean())})
        m = GradientBoostingClassifier(n_estimators=200, max_depth=3, random_state=a.seed).fit(F, y)
        sv = shap.TreeExplainer(m).shap_values(F)
        sv = np.asarray(sv[1] if isinstance(sv, list) else sv)
        for j, f in enumerate(feats):
            imp.append({"cls": c, "feature": f, "mean_abs_shap": float(np.abs(sv[:, j]).mean())})
        part = pd.DataFrame({"label_id": np.repeat(d.label_id.to_numpy(), len(feats)),
                             "cls": c, "feature": np.tile(feats, len(d)), "value": F.ravel(), "shap": sv.ravel()})
        rows.append(part)
    S, I, C = pd.concat(rows, ignore_index=True), pd.DataFrame(imp), pd.DataFrame(cv)
    I["rank"] = I.groupby("cls").mean_abs_shap.rank(ascending=False).astype(int)
    common.save_table(S, "xai_shap")
    common.save_table(I, "xai_shap_importance")
    common.save_table(C, "xai_shap_cv")
    pd.set_option("display.width", 200)
    tag("W45, cross-validated accuracy:\n" + C.round(3).to_string(index=False))
    tag("W45, importance (mean |SHAP|, log odds):\n"
        + I.pivot_table(index="feature", columns="cls", values="mean_abs_shap").round(3).to_string())
    r = I.pivot_table(index="feature", columns="cls", values="rank")
    tag(f"W45: (a) SNR first in {(r.loc['snr_db'] == 1).sum()} of 3; (b) BMABZ peak frequency rank "
        f"{r.loc['peak_freq', 'bmabz']}; (c) context level ranks {r.loc['ctx_db'].to_dict()}")


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("step", choices=["shap"])
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args(argv)
    shap_step(a)


if __name__ == "__main__":
    main()
