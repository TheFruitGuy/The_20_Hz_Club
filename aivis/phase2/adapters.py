"""One interface to the three models for Phase II: scores for an event, access to the input features,
named depths for hooks, and the coordinate mapping into the shared grid (aivis.phase2.common).

Event score (what every attribution explains):
    Whale-VAD, NAVE   mean probability of the event's class over the event's frames, raw (before the
                      median filter), from the model's own tiling of the 60 s clip (NAVE one 60 s tile,
                      Whale-VAD 30 s tiles with 2 s overlap, averaged where they overlap)
    YOLO              D-RISE style: over the windows that contain the event centre and over all anchors
                      of the raw head (before NMS and the confidence cut), the highest
                      time-IoU(anchor box, event) x class score. Time IoU only, like the scorer.
The YOLO images are made with the baseline's own create_chunk_spectrogram and Ultralytics' LetterBox,
so they are the same pixels the baseline sees (check.py compares the boxes with model.predict).

Depths (for ideas 8 to 11):
    YOLO       b3, b4, b5psa (backbone at stride 8, 16, 32, the last one after C2PSA), n3, n4, n5 (neck
               outputs that feed the head); layers 4, 6, 10, 16, 19, 22 of yolo11s
    Whale-VAD  stem (CNN, 128 x 3 per frame), proj (64), lstm1 (first BiLSTM layer, 256), lstm2 (second,
               256, what the classifier reads)
    NAVE       stem (CNN, flattened), proj (128), block1 to block4 (Conformer outputs, 128)
"""
from __future__ import annotations

import copy
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn as nn

from .. import frames, paths
from .common import CLASSES, FRAME_HOP_S, N_CLIP, SR

YOLO_LAYERS = {"b3": 4, "b4": 6, "b5psa": 10, "n3": 16, "n4": 19, "n5": 22}
WVAD_DEPTHS = ("stem", "proj", "lstm1", "lstm2")
NAVE_DEPTHS = ("stem", "proj", "block1", "block2", "block3", "block4")


@dataclass
class Box:
    """An event in clip seconds and Hz, with its class."""
    t0: float
    t1: float
    f0: float
    f1: float
    cls: str

    @property
    def ci(self) -> int:
        return CLASSES.index(self.cls)

    @property
    def centre(self) -> float:
        return 0.5 * (self.t0 + self.t1)


def frame_span(box: Box, n_frames: int) -> tuple[int, int]:
    """Frames of the frame models that belong to the event (frame f starts at f * 0.02 s)."""
    f0 = int(max(0, np.floor(box.t0 / FRAME_HOP_S)))
    f1 = int(min(n_frames, np.ceil(box.t1 / FRAME_HOP_S)))
    return f0, max(f1, f0 + 1)


def randomise(model: nn.Module, seed: int = 0) -> nn.Module:
    """Copy with every parameter re-initialised and batch-norm statistics reset (sanity check of
    Adebayo et al. 2018: an explanation that survives this does not explain the trained model)."""
    m = copy.deepcopy(model)
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for mod in m.modules():
            if isinstance(mod, (nn.BatchNorm1d, nn.BatchNorm2d)):
                mod.reset_running_stats()
            for name, p in mod.named_parameters(recurse=False):
                if p.dim() >= 2:
                    fan_in = p[0].numel()
                    bound = 1.0 / np.sqrt(max(fan_in, 1))
                    p.copy_((torch.rand(p.shape, generator=g) * 2 - 1) * bound * np.sqrt(3))
                elif "weight" in name and isinstance(mod, (nn.BatchNorm1d, nn.BatchNorm2d, nn.LayerNorm)):
                    p.fill_(1.0)
                else:
                    p.copy_((torch.rand(p.shape, generator=g) * 2 - 1) * 0.1)
    return m


# =============================================================================== frame models

class FrameAdapter:
    """Whale-VAD or NAVE. kind is 'whalevad' or 'nave'."""

    def __init__(self, kind: str, device: str = "cpu", weights: Path | None = None, model=None):
        self.kind, self.device = kind, device
        if kind == "nave":
            from ..models import nave
            self.weights = Path(weights or paths.weights("nave"))
            self.net, self.front, _ = nave.load(self.weights, device)
            self.seg_s, self.overlap_s = 60.0, 2.0
            self.depths = NAVE_DEPTHS
            self.channels = ["magnitude", "cos", "sin", "pcen"][: self._n_channels()]
        elif kind == "whalevad":
            from ..models import whalevad
            self.weights = Path(weights or paths.weights("whalevad"))
            full = whalevad.load(self.weights, device)
            self.net, self.front = full.classifier, full.transform.to(device)
            self.seg_s, self.overlap_s = 30.0, 2.0
            self.depths = WVAD_DEPTHS
            self.channels = ["magnitude", "cos", "sin"]
        else:
            raise ValueError(kind)
        if model is not None:
            self.net = model.to(device)
        self.net.eval()
        for p in self.net.parameters():
            p.requires_grad_(False)

    def _n_channels(self) -> int:
        import nave_config as cfg   # noqa: E402  (on the path after nave.load)
        return cfg.FEAT_CHANNELS

    def randomised(self, seed: int = 0) -> "FrameAdapter":
        other = copy.copy(self)
        other.net = randomise(self.net, seed).eval()
        return other

    # ---------------------------------------------------------------- front end and head
    def tiles(self, n: int = N_CLIP) -> list[tuple[int, int]]:
        return frames.tiles(n, SR, self.seg_s, self.overlap_s)

    def features(self, x: torch.Tensor, s: int, e: int) -> torch.Tensor:
        """Model input of one tile. NAVE (B, C, F, T); Whale-VAD (B, C, T, F) as its transform gives it."""
        seg = x[:, s:e].to(self.device, torch.float32)
        if self.kind == "nave":
            return self.front(seg)
        spec, _ = self.front(seg.unsqueeze(1))
        return spec

    def head(self, feat: torch.Tensor, with7: bool = False):
        """Per-frame class probabilities (B, T, 3) from the features of one tile."""
        if self.kind == "nave":
            return torch.sigmoid(self.net(feat))
        _, p7, _ = self.net(feat)
        p3 = torch.stack([p7[..., g].amax(-1) for g in ([0, 1, 2], [3, 4], [5, 6])], dim=-1)
        return (p3, p7) if with7 else p3

    def feature_axes(self, feat: torch.Tensor, tile_start: int) -> tuple[np.ndarray, np.ndarray]:
        """Clip times (frame centres) and frequencies of the feature bins of one tile."""
        n_t = feat.shape[-1] if self.kind == "nave" else feat.shape[-2]
        t = tile_start / SR + np.arange(n_t) * FRAME_HOP_S + 128 / SR
        f = np.arange(129) * SR / 256
        return t, f

    def stitch(self, parts: list[tuple[int, torch.Tensor]]) -> torch.Tensor:
        """Average overlapping tiles like aivis.frames (differentiable)."""
        hop = frames.HOP
        total = max(s // hop + p.shape[1] for s, p in parts)
        B, C = parts[0][1].shape[0], parts[0][1].shape[2]
        acc = parts[0][1].new_zeros(B, total, C)
        cnt = parts[0][1].new_zeros(1, total, 1)
        for s, p in parts:
            f0 = s // hop
            n = int(min(p.shape[1], int(self.seg_s * SR) // hop))
            acc = acc + nn.functional.pad(p[:, :n], (0, 0, f0, total - f0 - n))
            cnt = cnt + nn.functional.pad(torch.ones_like(p[:1, :n, :1]), (0, 0, f0, total - f0 - n))
        return acc / cnt.clamp_min(1)

    def probs(self, x: torch.Tensor, with7: bool = False):
        """(B, n) clip audio -> (B, frames, 3) probabilities (and the 7 raw outputs of Whale-VAD)."""
        parts, parts7 = [], []
        for s, e in self.tiles(x.shape[1]):
            out = self.head(self.features(x, s, e), with7=with7 and self.kind == "whalevad")
            if isinstance(out, tuple):
                parts.append((s, out[0]))
                parts7.append((s, out[1]))
            else:
                parts.append((s, out))
        p = self.stitch(parts)
        if with7 and parts7:
            return p, self.stitch(parts7)
        return p

    def score(self, x: torch.Tensor, box: Box, batch: int = 32) -> np.ndarray:
        """Event score for a batch of clips (no gradients)."""
        out = []
        with torch.no_grad():
            for i in range(0, x.shape[0], batch):
                p = self.probs(x[i:i + batch])
                f0, f1 = frame_span(box, p.shape[1])
                out.append(p[:, f0:f1, box.ci].mean(1).float().cpu().numpy())
        return np.concatenate(out)

    def score_from_features(self, feats: list[tuple[int, torch.Tensor]], box: Box) -> torch.Tensor:
        p = self.stitch([(s, self.head(f)) for s, f in feats])
        f0, f1 = frame_span(box, p.shape[1])
        return p[:, f0:f1, box.ci].mean(1)

    # ------------------------------------------------------------------------- depths
    def depth_features(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        """Time-resolved features (B, frames, D) at every depth, stitched over the tiles like the
        probabilities (no gradients)."""
        per_depth: dict[str, list] = {d: [] for d in self.depths}
        with torch.no_grad():
            for s, e in self.tiles(x.shape[1]):
                feat = self.features(x, s, e)
                for d, v in self._tile_depths(feat).items():
                    per_depth[d].append((s, v))
        return {d: self.stitch(v) for d, v in per_depth.items()}

    def _tile_depths(self, feat: torch.Tensor) -> dict[str, torch.Tensor]:
        got: dict[str, torch.Tensor] = {}
        hooks = []
        net = self.net
        if self.kind == "nave":
            def keep(name, fn=lambda o: o):
                def h(_m, _i, out):
                    got[name] = fn(out)
                return h
            hooks.append(net.stem.register_forward_hook(keep("stem", lambda o: o.permute(0, 3, 1, 2).flatten(2))))
            hooks.append(net.proj.register_forward_hook(keep("proj")))
            for i, blk in enumerate(net.blocks):
                hooks.append(blk.register_forward_hook(keep(f"block{i + 1}")))
            try:
                net(feat)
            finally:
                for h in hooks:
                    h.remove()
            return got

        def stem_hook(_m, _i, out):
            got["stem"] = out.flatten(1, 2).transpose(1, 2)
        def proj_hook(_m, _i, out):
            got["proj"] = out
        def cls_hook(_m, inp):
            got["lstm2"] = inp[0]
        hooks = [net.cnn_blocks.register_forward_hook(stem_hook), net.feat_proj.register_forward_hook(proj_hook),
                 net.classifier.register_forward_pre_hook(cls_hook)]
        try:
            net(feat)
        finally:
            for h in hooks:
                h.remove()
        got["lstm1"] = self.lstm_layer1(got["proj"])
        return {d: got[d] for d in self.depths}

    def lstm_layer1(self, proj: torch.Tensor) -> torch.Tensor:
        """Output of the first BiLSTM layer (the fused nn.LSTM only returns the last layer)."""
        if not hasattr(self, "_l1"):
            src = self.net.lstm
            l1 = nn.LSTM(src.input_size, src.hidden_size, num_layers=1, bidirectional=True, batch_first=True)
            for suf in ("", "_reverse"):
                for kind in ("weight_ih", "weight_hh", "bias_ih", "bias_hh"):
                    getattr(l1, f"{kind}_l0{suf}").data.copy_(getattr(src, f"{kind}_l0{suf}").data)
            self._l1 = l1.to(proj.device).eval()
        out, _ = self._l1(proj)
        return out

    def lstm_layer2(self, h1: torch.Tensor) -> torch.Tensor:
        """Second BiLSTM layer applied to a layer-1 output (to check lstm_layer1 against the fused LSTM)."""
        src = self.net.lstm
        l2 = nn.LSTM(2 * src.hidden_size, src.hidden_size, num_layers=1, bidirectional=True, batch_first=True)
        for suf in ("", "_reverse"):
            for kind in ("weight_ih", "weight_hh", "bias_ih", "bias_hh"):
                getattr(l2, f"{kind}_l0{suf}").data.copy_(getattr(src, f"{kind}_l1{suf}").data)
        out, _ = l2.to(h1.device).eval()(h1)
        return out


# ======================================================================================= YOLO

def _baseline_spec():
    folder = paths.use_repo("task2", "baselines/yolo")
    import json
    import preprocess_data   # noqa: E402  (external/task2_2025_2026/baselines/yolo)
    cfg = json.loads((folder / "dataset_config.json").read_text(encoding="utf-8"))
    me = SimpleNamespace(desired_fs=cfg["desired_fs"], win_len=cfg["win_len"],
                         win_overlap=cfg["win_len"] - cfg["hop_len"], nfft=cfg["nfft"])
    return (lambda chunk: preprocess_data.YOLODataset.create_chunk_spectrogram(me, chunk)), cfg


def letterbox_params(h: int, w: int, new: int = 640, stride: int = 32) -> dict:
    """Same arithmetic as ultralytics.data.augment.LetterBox(new, auto=True, stride=32)."""
    r = min(new / h, new / w)
    nw, nh = int(round(w * r)), int(round(h * r))
    dw, dh = (new - nw) % stride / 2, (new - nh) % stride / 2
    top, left = int(round(dh - 0.1)), int(round(dw - 0.1))
    bottom, right = int(round(dh + 0.1)), int(round(dw + 0.1))
    return {"nw": nw, "nh": nh, "top": top, "left": left, "H": nh + top + bottom, "W": nw + left + right}


class YoloAdapter:
    """The YOLO baseline with access to the raw head and the intermediate layers."""

    WIN_S = 30.0
    F_TOP = 125.0

    def __init__(self, device: str = "cpu", weights: Path | None = None, test: bool = False, features_only: bool = False):
        from ultralytics.nn.tasks import DetectionModel
        self.device = device
        if test:
            torch.manual_seed(0)
            self.net = DetectionModel("yolo11s.yaml", ch=3, nc=3, verbose=False)
            self.net.names = {0: "bmabz", 1: "d", 2: "bp"}
            self.weights = Path("yolo11s.yaml (random init, test mode)")
        else:
            from ultralytics import YOLO
            self.weights = Path(weights or paths.weights("yolo_baseline"))
            if not self.weights.exists():
                raise FileNotFoundError(f"{self.weights} is missing (python scripts/aivis_setup.py weights)")
            self.net = YOLO(str(self.weights)).model
        self.net = self.net.fuse(verbose=False).to(device).eval()
        for p in self.net.parameters():
            if p.is_leaf:
                p.requires_grad_(False)
        names = self.net.names
        self.cls_index = [int(k) for c in CLASSES for k, v in names.items() if v == c]
        if len(self.cls_index) != 3 and not features_only:
            raise ValueError(f"unexpected YOLO class names {names}")
        self.spec_fn, cfg = _baseline_spec()
        self.win_n = int(self.WIN_S * cfg["desired_fs"])
        with np.errstate(invalid="ignore", divide="ignore"):
            img, _ = self.spec_fn(np.zeros(self.win_n, np.float32))
        self.img_h, self.img_w = img.shape
        self.lb = letterbox_params(self.img_h, self.img_w)

    def randomised(self, seed: int = 0) -> "YoloAdapter":
        other = copy.copy(self)
        other.net = randomise(self.net, seed).eval()
        return other

    # -------------------------------------------------------------------- images
    def window_starts(self, n: int = N_CLIP) -> list[float]:
        """Baseline windows (30 s every 15 s) that lie completely inside the clip."""
        out, i = [], 0.0
        while (i + self.WIN_S) * SR <= n + 1e-6:
            out.append(i)
            i += self.WIN_S / 2
        return out

    def windows_for(self, box: Box, n: int = N_CLIP) -> list[float]:
        return [w for w in self.window_starts(n) if w <= box.centre < w + self.WIN_S]

    def image(self, audio: np.ndarray, w0: float) -> np.ndarray:
        """Grey uint8 image (257, 363) of the window starting at w0 clip seconds, rows flipped so that
        row 0 is the top (125 Hz), exactly what the baseline writes as PNG."""
        s = int(round(w0 * SR))
        chunk = np.asarray(audio[s:s + self.win_n], dtype=np.float32)
        if len(chunk) < self.win_n:
            chunk = np.pad(chunk, (0, self.win_n - len(chunk)))
        img, _ = self.spec_fn(torch.from_numpy(chunk))
        return np.ascontiguousarray(np.flipud(img))

    def to_input(self, grays: list[np.ndarray]) -> torch.Tensor:
        """Letterboxed float tensor (B, 3, H, W) in [0, 1], like Ultralytics' predictor."""
        from ultralytics.data.augment import LetterBox
        lb = LetterBox(640, auto=True, stride=32)
        ims = [lb(image=np.repeat(g[:, :, None], 3, axis=2)) for g in grays]
        x = np.stack(ims)[..., ::-1].transpose(0, 3, 1, 2)
        return torch.from_numpy(np.ascontiguousarray(x)).to(self.device, torch.float32) / 255.0

    def start_pool(self, workers: int) -> None:
        """Worker processes for the images (scipy on the CPU is the slow part of the masking runs)."""
        if workers > 0 and getattr(self, "pool", None) is None:
            import multiprocessing as mp
            from concurrent.futures import ProcessPoolExecutor
            self.pool = ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn"))
            self.n_workers = workers

    def images_for(self, audios: np.ndarray, w0: float, workers: int = 0) -> torch.Tensor:
        """Input tensor of one window for a batch of clips (B, n)."""
        if workers:
            self.start_pool(workers)
        pool = getattr(self, "pool", None)
        if pool is not None and len(audios) > 8:
            cs = max(1, len(audios) // (4 * self.n_workers))
            grays = list(pool.map(_image_worker, [(np.asarray(a, np.float32), w0) for a in audios], chunksize=cs))
        else:
            grays = [self.image(a, w0) for a in audios]
        return self.to_input(grays)

    # ---------------------------------------------------------------------- head
    def raw(self, x: torch.Tensor) -> torch.Tensor:
        """(B, 4 + nc, anchors): boxes xywh in input pixels, class scores after the sigmoid."""
        out = self.net(x)
        return out[0] if isinstance(out, (tuple, list)) else out

    def x_pixels(self, t: float, w0: float) -> float:
        return self.lb["left"] + (t - w0) / self.WIN_S * self.lb["nw"]

    def y_pixels(self, f: float) -> float:
        return self.lb["top"] + (1 - f / self.F_TOP) * self.lb["nh"]

    def pixel_time(self, X: np.ndarray, w0: float) -> np.ndarray:
        return w0 + (np.asarray(X, float) - self.lb["left"]) / self.lb["nw"] * self.WIN_S

    def pixel_freq(self, Y: np.ndarray) -> np.ndarray:
        return (1 - (np.asarray(Y, float) - self.lb["top"]) / self.lb["nh"]) * self.F_TOP

    def window_score(self, raw: torch.Tensor, box: Box, w0: float) -> torch.Tensor:
        """max over anchors of time-IoU(anchor, event) x class score, per image (differentiable)."""
        xc, w = raw[:, 0], raw[:, 2]
        a0, a1 = xc - w / 2, xc + w / 2
        b0, b1 = self.x_pixels(box.t0, w0), self.x_pixels(box.t1, w0)
        inter = (torch.minimum(a1, torch.tensor(b1, device=raw.device)) -
                 torch.maximum(a0, torch.tensor(b0, device=raw.device))).clamp_min(0)
        iou = inter / ((a1 - a0) + (b1 - b0) - inter).clamp_min(1e-6)
        cls = raw[:, 4 + self.cls_index[box.ci]]
        return (iou * cls).amax(dim=1)

    def score(self, audios: np.ndarray, box: Box, batch: int = 64, workers: int = 0) -> np.ndarray:
        """Event score for a batch of clips (B, n) (no gradients)."""
        best = np.zeros(len(audios))
        with torch.no_grad():
            for w0 in self.windows_for(box, audios.shape[1]):
                for i in range(0, len(audios), batch):
                    x = self.images_for(audios[i:i + batch], w0, workers)
                    s = self.window_score(self.raw(x), box, w0).float().cpu().numpy()
                    best[i:i + batch] = np.maximum(best[i:i + batch], s)
        return best

    def detections(self, audio: np.ndarray, conf: float = 0.01) -> list[dict]:
        """Boxes of the clip windows after the baseline's NMS (agnostic, IoU 0.7), as events in clip
        seconds and Hz, with the window they came from. For checks and the explorer."""
        from ultralytics.utils import ops
        rows = []
        with torch.no_grad():
            for w0 in self.window_starts(len(audio)):
                raw = self.raw(self.to_input([self.image(audio, w0)]))
                det = ops.non_max_suppression(raw, conf, 0.7, agnostic=True, max_det=300, nc=len(self.net.names))[0]
                for x0, y0, x1, y1, c, k in det.cpu().numpy():
                    name = self.net.names[int(k)]
                    rows.append({"window": w0, "cls": name, "conf": float(c),
                                 "t0": float(self.pixel_time(x0, w0)), "t1": float(self.pixel_time(x1, w0)),
                                 "f0": float(max(self.pixel_freq(y1), 0)), "f1": float(min(self.pixel_freq(y0), self.F_TOP))})
        return rows

    def track(self, audio: np.ndarray, conf: float = 0.01) -> np.ndarray:
        """Per-class score track at 20 ms (highest confidence of any box covering a frame), so YOLO fits
        the same views as the frame models."""
        n_f = len(audio) // 5
        out = np.zeros((n_f, 3), np.float32)
        t = np.arange(n_f) * FRAME_HOP_S
        for d in self.detections(audio, conf):
            k = CLASSES.index(d["cls"])
            sel = (t >= d["t0"]) & (t < d["t1"])
            out[sel, k] = np.maximum(out[sel, k], d["conf"])
        return out

    # -------------------------------------------------------------------- layers
    def layer_outputs(self, x: torch.Tensor, layers: dict[str, int] = YOLO_LAYERS) -> dict[str, torch.Tensor]:
        got, hooks = {}, []
        for name, idx in layers.items():
            def h(_m, _i, out, name=name):
                got[name] = out
            hooks.append(self.net.model[idx].register_forward_hook(h))
        try:
            self.raw(x)
        finally:
            for hk in hooks:
                hk.remove()
        return got

    def pool_box(self, fmap: torch.Tensor, box: Box | None, w0: float, t_span: tuple[float, float] | None = None) -> torch.Tensor:
        """Mean of a feature map (B, C, h, w) over the event box (time and band), or over a time span
        and all frequencies inside the image (box None)."""
        H, W = fmap.shape[-2:]
        sy, sx = self.lb["H"] / H, self.lb["W"] / W
        if box is not None:
            x0, x1 = self.x_pixels(box.t0, w0), self.x_pixels(box.t1, w0)
            y0, y1 = self.y_pixels(box.f1), self.y_pixels(box.f0)
        else:
            a, b = t_span
            x0, x1 = self.x_pixels(a, w0), self.x_pixels(b, w0)
            y0, y1 = self.lb["top"], self.lb["top"] + self.lb["nh"]
        c0 = int(np.clip(np.floor(x0 / sx), 0, W - 1))
        c1 = int(np.clip(np.ceil(x1 / sx), c0 + 1, W))
        r0 = int(np.clip(np.floor(y0 / sy), 0, H - 1))
        r1 = int(np.clip(np.ceil(y1 / sy), r0 + 1, H))
        return fmap[:, :, r0:r1, c0:c1].mean(dim=(2, 3))


_WORKER: dict = {}


def _image_worker(arg):
    audio, w0 = arg
    if "spec" not in _WORKER:
        _WORKER["spec"], cfg = _baseline_spec()
        _WORKER["n"] = int(30.0 * cfg["desired_fs"])
    s = int(round(w0 * SR))
    chunk = np.asarray(audio[s:s + _WORKER["n"]], dtype=np.float32)
    if len(chunk) < _WORKER["n"]:
        chunk = np.pad(chunk, (0, _WORKER["n"] - len(chunk)))
    img, _ = _WORKER["spec"](torch.from_numpy(chunk))
    return np.ascontiguousarray(np.flipud(img))


# ================================================================================== loading

def load(model: str, device: str = "cpu", test: bool = False, weights: Path | None = None):
    if model == "yolo":
        return YoloAdapter(device, weights=weights, test=test)
    return FrameAdapter(model, device, weights=weights)


def load_all(models=("yolo", "whalevad", "nave"), device: str = "cpu", test: bool = False) -> dict:
    return {m: load(m, device, test) for m in models}
