"""Demographic labelling of an identity-labelled face set.

LFW ships no demographic annotations, so we predict them with a FairFace-trained
classifier and take a MAJORITY VOTE PER IDENTITY. This follows published precedent
(e.g. arXiv:2307.10011, arXiv:2405.15965) and is the ungated fallback that removes
any dependency on a licence-gated benchmark.

FairFace's 7 classes are collapsed onto the 4-group RFW taxonomy so results stay
comparable to the prior work (Neto et al., BIOSIG 2023), which evaluated on RFW.
Ambiguous classes map to `None` and are excluded rather than forced into a bucket.
"""
from __future__ import annotations

from collections import Counter, defaultdict

import numpy as np
import torch

MODEL_ID = "NikhilJaddu/fairface-race-vit"

FAIRFACE_CLASSES = [
    "East Asian",
    "Indian",
    "Black",
    "White",
    "Middle Eastern",
    "Latino_Hispanic",
    "Southeast Asian",
]

# FairFace 7-class -> RFW 4-group. Middle Eastern and Latino_Hispanic have no clean
# RFW counterpart; dropping them is more honest than forcing a mapping.
TO_RFW: dict[str, str | None] = {
    "East Asian": "Asian",
    "Southeast Asian": "Asian",
    "Indian": "Indian",
    "Black": "African",
    "White": "Caucasian",
    "Middle Eastern": None,
    "Latino_Hispanic": None,
}

UNKNOWN = "Unknown"


class RaceClassifier:
    """FairFace ViT race classifier (7-way), run on 224x224 RGB crops."""

    def __init__(self, device: torch.device | str = "cpu"):
        from transformers import ViTForImageClassification

        self.device = torch.device(device)
        self.model = ViTForImageClassification.from_pretrained(MODEL_ID)
        self.model.eval().to(self.device)
        self.id2label = {int(k): v for k, v in self.model.config.id2label.items()}

    @torch.no_grad()
    def predict(self, imgs: list[np.ndarray], batch_size: int = 32):
        """Return (labels, confidences) for a list of uint8 HWC RGB images."""
        import torch.nn.functional as F

        labels: list[str] = []
        confs: list[float] = []
        for i in range(0, len(imgs), batch_size):
            chunk = imgs[i : i + batch_size]
            x = self._preprocess(chunk).to(self.device)
            logits = self.model(pixel_values=x).logits
            probs = F.softmax(logits.float(), dim=1).cpu().numpy()
            for p in probs:
                k = int(p.argmax())
                labels.append(self.id2label[k])
                confs.append(float(p[k]))
        return labels, confs

    @staticmethod
    def _preprocess(imgs: list[np.ndarray]) -> torch.Tensor:
        from PIL import Image

        out = []
        for im in imgs:
            pil = Image.fromarray(im).resize((224, 224), Image.BILINEAR)
            a = np.asarray(pil).astype(np.float32) / 255.0
            a = (a - 0.5) / 0.5  # mean/std = 0.5 per preprocessor_config
            out.append(a)
        arr = np.stack(out)
        return torch.from_numpy(arr).permute(0, 3, 1, 2).contiguous()


def majority_vote(
    identities: list[str],
    predictions: list[str],
    confidences: list[float] | None = None,
    min_images: int = 1,
) -> dict[str, str]:
    """Collapse per-image predictions to one label per identity.

    Voting per identity (rather than per image) suppresses single-image classifier
    noise: an identity with 10 images gets 10 votes toward one stable label.
    """
    votes: dict[str, Counter] = defaultdict(Counter)
    for ident, pred in zip(identities, predictions):
        votes[ident][pred] += 1

    out: dict[str, str] = {}
    for ident, c in votes.items():
        if sum(c.values()) < min_images:
            out[ident] = UNKNOWN
            continue
        top, n_top = c.most_common(1)[0]
        tied = [k for k, v in c.items() if v == n_top]
        out[ident] = top if len(tied) == 1 else UNKNOWN
    return out


def to_rfw_groups(identity_labels: dict[str, str]) -> dict[str, str]:
    """Map identity -> FairFace class into identity -> RFW 4-group label."""
    out = {}
    for ident, lab in identity_labels.items():
        mapped = TO_RFW.get(lab)
        out[ident] = mapped if mapped else UNKNOWN
    return out


def pair_group(group_a: str, group_b: str) -> str:
    """Group label for a verification PAIR.

    A pair is assigned to a demographic group only when BOTH faces share it.
    Cross-group pairs are a different phenomenon and are excluded from per-group
    error rates rather than being attributed to one side.
    """
    if group_a == group_b and group_a != UNKNOWN:
        return group_a
    return UNKNOWN


def summarize(groups: dict[str, str]) -> dict[str, int]:
    return dict(Counter(groups.values()).most_common())
