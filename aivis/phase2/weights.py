"""Which parts of NAVE are switched off? Weight norms of its Conformer blocks per checkpoint (W28,
ai-interactions/preregistration.md, 14.11.2026).

    python -m aivis.phase2.weights          # CPU, reads the checkpoints only (a few minutes for all epochs)

Found while checking W9: in the released checkpoint the LayerNorm in front of the attention of blocks 2 to 4 has
gain 0, so those attention modules only add a constant, and the first layer of every feed-forward module is 0.
This scans every NAVE checkpoint we have: the released one, the five seed checkpoints (checkpoints/nave_seeds),
the five AUG checkpoints (checkpoints/nave_aug), every epoch of the base runs (checkpoints/nave_epochs) and of
the augmented runs.

Per checkpoint and block (1 to 4): L2 norms of the pre-attention LayerNorm gain (attn_gain), the q, k and v parts
of the attention input projection, the attention output projection, the feed-forward modules (LayerNorm gain,
first and second layer, ffn1 and ffn2), the conv module (LayerNorm gain, depthwise kernel) and the final
LayerNorm gain; qk_sv is the largest singular value of Wq^T Wk, which bounds how far the attention can move away
from a plain average. A part counts as off when its norm is below 0.01 (W28).
Table nave_weights (one row per checkpoint and block); fig 14a.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .. import paths
from . import common

OFF = 0.01


def tag(msg):
    common.say("weights", msg)


def norm(sd: dict, key: str) -> float:
    v = sd.get(key)
    return float(v.float().norm()) if v is not None else np.nan


def block_rows(sd: dict) -> list[dict]:
    rows = []
    n_blocks = 1 + max(int(k.split(".")[1]) for k in sd if k.startswith("blocks."))
    for i in range(n_blocks):
        p = f"blocks.{i}."
        W = sd[p + "attn.qkv.weight"].float()
        d = W.shape[1]
        q, k, v = W[:d], W[d:2 * d], W[2 * d:]
        rows.append({
            "block": i + 1,
            "attn_gain": norm(sd, p + "attn_norm.weight"), "q": float(q.norm()), "k": float(k.norm()), "v": float(v.norm()),
            "qk_sv": float(torch.linalg.svdvals(q.T @ k)[0]), "attn_proj": norm(sd, p + "attn.proj.weight"),
            "ffn1_gain": norm(sd, p + "ffn1.net.0.weight"), "ffn1_in": norm(sd, p + "ffn1.net.1.weight"),
            "ffn1_out": norm(sd, p + "ffn1.net.4.weight"),
            "ffn2_gain": norm(sd, p + "ffn2.net.0.weight"), "ffn2_in": norm(sd, p + "ffn2.net.1.weight"),
            "ffn2_out": norm(sd, p + "ffn2.net.4.weight"),
            "conv_gain": norm(sd, p + "conv.norm.weight"), "conv_dw": norm(sd, p + "conv.dw.weight"),
            "final_gain": norm(sd, p + "final_norm.weight"),
        })
    return rows


def state(path: Path) -> tuple[dict, dict]:
    ck = torch.load(str(path), map_location="cpu", weights_only=False)
    sd = ck["model_state_dict"] if isinstance(ck, dict) and "model_state_dict" in ck else ck
    meta = {"epoch": int(ck.get("epoch", -1)) if isinstance(ck, dict) else -1}
    return sd, meta


def checkpoints() -> list[dict]:
    from . import epochs
    from ..phase1 import seeds
    out = []
    try:
        out.append({"source": "released", "seed": 666, "path": paths.weights("nave"), "best": True})
    except (FileNotFoundError, KeyError):
        pass
    for s in seeds.SEEDS:
        try:
            out.append({"source": "seed checkpoint", "seed": s, "path": seeds.ckpt(s), "best": True})
        except (FileNotFoundError, SystemExit):
            pass
    for f in sorted((paths.ROOT / "checkpoints" / "nave_aug").glob("nave_k153_fshift*_seed*.pt")):
        out.append({"source": "aug checkpoint", "seed": int(f.stem.split("seed")[-1]), "path": f, "best": True})
    for run in epochs.find_runs("both"):
        ri = epochs.info(run)
        src = "base" if ri["variant"] == "base" else "aug"
        for e, f in sorted(epochs.epoch_files(run).items()):
            out.append({"source": src, "seed": ri["seed"], "path": f, "best": e == ri["best_epoch"], "run": ri["run"]})
    return out


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.parse_args(argv)
    rows = []
    cks = checkpoints()
    for c in cks:
        try:
            sd, meta = state(Path(c["path"]))
        except (OSError, RuntimeError, KeyError) as e:
            tag(f"{c['path']}: {e}")
            continue
        for r in block_rows(sd):
            rows.append({"source": c["source"], "seed": c["seed"], "run": c.get("run", ""), "epoch": meta["epoch"],
                         "best": c["best"], "checkpoint": Path(c["path"]).name, **r})
    if not rows:
        raise SystemExit("no NAVE checkpoints found")
    t = pd.DataFrame(rows)
    common.save_table(t, "nave_weights")
    pd.set_option("display.width", 220)
    best = t[t.source.isin(["seed checkpoint", "aug checkpoint"])]
    tag(f"{len(cks)} checkpoints. Best checkpoints, norms per block (off below {OFF}):\n"
        + best.pivot_table(index=["source", "seed"], columns="block",
                           values=["attn_gain", "ffn1_in", "ffn2_in", "conv_dw"]).round(3).to_string())
    ep = t[t.source == "base"]
    if len(ep):
        first = []
        for (s, b), g in ep.groupby(["seed", "block"]):
            g = g.sort_values("epoch")
            for part in ("attn_gain", "ffn1_in", "ffn2_in"):
                off = g[g[part] < OFF]
                first.append({"seed": s, "block": b, "part": part,
                              "first_off": int(off.epoch.iloc[0]) if len(off) else np.nan,
                              "stays_off": bool(len(off) and (g[g.epoch >= off.epoch.iloc[0]][part] < OFF).all())})
        F = pd.DataFrame(first)
        common.save_table(F, "nave_weights_first_off")
        tag("base runs, first epoch with the norm below 0.01 (NaN: never):\n"
            + F.pivot_table(index=["part", "block"], columns="seed", values="first_off").to_string())


if __name__ == "__main__":
    main()
