"""LFW loading, face alignment, and verification-pair construction.

The parquet mirror (logasja/lfw) ships raw 250x250 LFW images plus the standard
2,200-pair verification split. Images are aligned to 112x112 with insightface's
SCRFD detector so they match what ArcFace was trained on.
"""
from __future__ import annotations

import io
import os
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from PIL import Image

# LFW filenames are "Firstname_Lastname_0001.jpg"; strip the 4-digit index.
_NAME_RE = re.compile(r"^(.*)_(\d{4})\.jpg$")


def identity_from_path(path: str) -> str:
    """'Aaron_Peirsol_0003.jpg' -> 'Aaron_Peirsol'."""
    m = _NAME_RE.match(os.path.basename(path))
    if not m:
        raise ValueError(f"unexpected LFW filename: {path!r}")
    return m.group(1)


@dataclass
class Pair:
    img_a: np.ndarray  # uint8 HWC RGB
    img_b: np.ndarray
    same: int  # 1 = same identity
    id_a: str
    id_b: str


def _decode(blob: dict) -> np.ndarray:
    img = Image.open(io.BytesIO(blob["bytes"])).convert("RGB")
    return np.asarray(img)


def load_pairs(parquet: str | Path) -> list[Pair]:
    """Load the standard LFW verification pairs."""
    t = pq.read_table(parquet).to_pydict()
    out = []
    for lbl, a, b in zip(t["pair"], t["img_0"], t["img_1"]):
        out.append(
            Pair(
                img_a=_decode(a),
                img_b=_decode(b),
                same=int(lbl),
                id_a=identity_from_path(a["path"]),
                id_b=identity_from_path(b["path"]),
            )
        )
    return out


def load_gallery(parquet: str | Path, limit: int | None = None):
    """Load the full LFW image set as (identity, image) pairs.

    Used to build calibration sets, which must be disjoint from the eval pairs.
    """
    t = pq.read_table(parquet).to_pydict()
    rows = []
    for img in t["image"]:
        rows.append((identity_from_path(img["path"]), _decode(img)))
        if limit and len(rows) >= limit:
            break
    return rows


class Aligner:
    """Wraps insightface SCRFD detection + ArcFace 5-point alignment.

    Falls back to a center crop when no face is detected so the pipeline never
    silently drops a pair (which would bias subgroup counts).
    """

    def __init__(self, det_size: int = 640, ctx_id: int = -1):
        from insightface.model_zoo import get_model
        from insightface.utils import storage

        root = Path(storage.ensure_available("models", "buffalo_l"))
        self.det = get_model(str(root / "det_10g.onnx"))
        self.det.prepare(ctx_id=ctx_id, input_size=(det_size, det_size))
        self.n_fallback = 0

    def __call__(self, img: np.ndarray) -> np.ndarray:
        """Return a 112x112 RGB uint8 aligned crop."""
        from insightface.utils import face_align

        bgr = img[:, :, ::-1]
        bboxes, kpss = self.det.detect(bgr, max_num=1, metric="default")
        if kpss is None or len(kpss) == 0:
            self.n_fallback += 1
            return self._center_crop(img)
        aligned_bgr = face_align.norm_crop(bgr, landmark=kpss[0], image_size=112)
        return aligned_bgr[:, :, ::-1].copy()

    @staticmethod
    def _center_crop(img: np.ndarray) -> np.ndarray:
        h, w = img.shape[:2]
        # LFW faces sit in the middle ~50% of the 250x250 frame.
        s = int(min(h, w) * 0.5)
        top, left = (h - s) // 2, (w - s) // 2
        crop = img[top : top + s, left : left + s]
        return np.asarray(Image.fromarray(crop).resize((112, 112), Image.BILINEAR))


def to_tensor_batch(imgs: list[np.ndarray]):
    """uint8 HWC RGB list -> float32 NCHW normalised to [-1, 1] (ArcFace convention)."""
    import torch

    arr = np.stack(imgs).astype(np.float32)
    arr = (arr - 127.5) / 127.5
    return torch.from_numpy(arr).permute(0, 3, 1, 2).contiguous()
