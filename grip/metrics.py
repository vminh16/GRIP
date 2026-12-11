"""gIoU / cIoU / P50 / P50-95 and paired bootstrap CI. A missing prediction is an empty mask (IoU 0), never skipped.
ReasonAff follows Affordance-R1 (union 0 -> IoU 0, IoU > t); 3DOI and HANDAL follow RAGNet (union 0 -> IoU 1, IoU >= t)."""
import os

import numpy as np
from PIL import Image


def iou(pred, gt, strict):
    i, u = int((pred & gt).sum()), int((pred | gt).sum())
    return i, u, (i / u if u else 0.0) if strict else (1.0 if u == 0 else i / (u + 1e-5))


def score(samples, pred_dir):
    """samples from grip.data.load; masks at {pred_dir}/{ds}/{id}/mask.png -> (summary, {id: iou})."""
    strict = samples[0]["ds"] == "ReasonAff"
    rows = {}
    for x in samples:
        gt = np.array(Image.open(x["mask"])) > 0
        gt = gt.any(-1) if gt.ndim == 3 else gt
        f = os.path.join(pred_dir, x["ds"], x["id"], "mask.png")
        pred = np.array(Image.open(f).convert("L")) > 127 if os.path.exists(f) else np.zeros_like(gt)
        if pred.shape != gt.shape:
            pred = np.array(Image.fromarray(pred).resize(gt.shape[::-1], Image.NEAREST))
        rows[x["id"]] = iou(pred, gt, strict)
    v = np.array([r[2] for r in rows.values()])
    hit = (lambda t: v > t) if strict else (lambda t: v >= t)
    return {
        "n": len(v),
        "gIoU": 100 * float(v.mean()),
        "cIoU": 100 * sum(r[0] for r in rows.values()) / (sum(r[1] for r in rows.values()) + 1e-10),
        "P50": 100 * float(hit(0.5).mean()),
        "P50-95": 100 * float(np.mean([hit(t).mean() for t in np.arange(0.5, 0.96, 0.05)])),
    }, {k: r[2] for k, r in rows.items()}


def ci(d, n=2000):
    """Paired bootstrap 95% CI of the mean per-sample difference, in IoU points x100."""
    d = np.asarray(d)
    bs = [100 * np.random.default_rng(k).choice(d, len(d)).mean() for k in range(n)]
    return f"{100 * d.mean():+.2f} [{np.percentile(bs, 2.5):+.2f}, {np.percentile(bs, 97.5):+.2f}]"


assert iou(np.zeros((2, 2), bool), np.zeros((2, 2), bool), False)[2] == 1.0
assert iou(np.zeros((2, 2), bool), np.zeros((2, 2), bool), True)[2] == 0.0
