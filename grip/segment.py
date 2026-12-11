"""Stage 3 (env/sam, transformers 5): masks.
  sam3     SAM 3 on the Thinker sam_phrase; rex_gate keeps the instances inside a Rex box (default)
  sam3box  Rex boxes as SAM 3 tracker box prompts (no text)       - ablation
  sam2box  Rex boxes as SAM2.1-L box prompts                      - Table 5
For part-scope samples also saves the object mask (SAM 3 on the object name, gated) that grip.box crops around.
  python -m grip.segment --jobs jobs.jsonl --thinker th.json --rex cache/rex.json --out W [--seg sam3] [--no-gate] [--lat f]
-> W/{ds}/{id}/mask.png, W/om/{ds}_{id}.npz"""
import argparse
import json
import os
import time

import numpy as np
from PIL import Image

from grip.schema import sanitize

_M = {}


def rex_gate(masks, scores, boxes, shape, frac_min=.8, lo=.3):
    """Keep instances with score >= lo and >= frac_min of their area inside a Rex box enlarged 10% per side.
    None qualifies (or no box) -> plain SAM 3: instances with score >= 0.5, else the top-1."""
    base = scores >= .5 if (scores >= .5).any() else scores == scores.max()
    B = np.zeros(shape, bool)
    for x0, y0, x1, y1 in boxes:
        w, h = (x1 - x0) * .1, (y1 - y0) * .1
        B[max(0, int(y0 - h)):int(y1 + h) + 1, max(0, int(x0 - w)):int(x1 + w) + 1] = True
    k = (np.array([(m & B).sum() / max(m.sum(), 1) for m in masks]) >= frac_min) & (scores >= lo)
    return k if k.any() else base


def load(name):
    if name not in _M:
        import transformers as T
        cls, proc, mid = {"sam3": ("Sam3Model", "Sam3Processor", "facebook/sam3"),
                          "sam3box": ("Sam3TrackerModel", "Sam3TrackerProcessor", "facebook/sam3"),
                          "sam2box": ("Sam2Model", "Sam2Processor", "facebook/sam2.1-hiera-large")}[name]
        _M[name] = (getattr(T, cls).from_pretrained(mid).to("cuda").eval(), getattr(T, proc).from_pretrained(mid))
    return _M[name]


def sam3_text(images, texts, sub_batch=6):
    """[(masks (N,H,W) bool, scores (N,))] per (image, text). Only instances scoring > 0.05 plus the best are kept:
    nothing downstream uses the others, and post-processing all ~200 queries at full size does not fit memory."""
    import types
    import torch
    m, proc = load("sam3")
    out_all = []
    for i in range(0, len(images), sub_batch):
        ims, txts = images[i:i + sub_batch], texts[i:i + sub_batch]
        inp = proc(images=ims, text=txts, return_tensors="pt").to("cuda")
        with torch.inference_mode():
            out = m(**inp)
        s = out.pred_logits.sigmoid() * (out.presence_logits.sigmoid() if out.presence_logits is not None else 1)
        sizes = inp.get("original_sizes").tolist()
        fields = dict(vars(out)) if hasattr(out, "__dict__") else {k: getattr(out, k) for k in ("pred_logits", "pred_masks", "presence_logits", "pred_boxes") if hasattr(out, k)}
        for b in range(len(ims)):
            one = types.SimpleNamespace(**{k: (v[b:b + 1] if torch.is_tensor(v) and v.ndim and v.shape[0] == len(ims) else v) for k, v in fields.items()})
            r = proc.post_process_instance_segmentation(one, threshold=min(.05, s[b].max().item() - 1e-6), mask_threshold=0.5, target_sizes=[sizes[b]])[0]
            out_all.append((r["masks"].bool().cpu().numpy().reshape(-1, ims[b].height, ims[b].width), r["scores"].float().cpu().numpy()))
        del out, inp
        torch.cuda.empty_cache()
    return out_all


def box_prompt(name, image, boxes):
    """One box prompt per box, multimask: the best-scoring mask per box, OR-ed."""
    import torch
    m, proc = load(name)
    out = np.zeros((image.height, image.width), bool)
    for b in boxes:
        inp = proc(images=image, input_boxes=[[b]], return_tensors="pt").to("cuda")
        with torch.inference_mode():
            o = m(**inp, multimask_output=True)
        k = int(o.iou_scores[0, 0].argmax())
        out |= proc.post_process_masks(o.pred_masks.cpu(), inp["original_sizes"].cpu())[0][0][k].numpy() > 0
    torch.cuda.empty_cache()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", required=True)
    ap.add_argument("--thinker", required=True)
    ap.add_argument("--rex", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seg", default="sam3", choices=["sam3", "sam3box", "sam2box"])
    ap.add_argument("--no-gate", action="store_true")
    ap.add_argument("--lat")
    a = ap.parse_args()
    jobs = [json.loads(l) for l in open(a.jobs)]
    TH, RC = json.load(open(a.thinker)), json.load(open(a.rex))
    gate = (lambda ms, sc, b, sh: rex_gate(ms, sc, [], sh)) if a.no_gate else rex_gate
    os.makedirs(f"{a.out}/om", exist_ok=True)
    by_img = {}
    for j in jobs:
        if not os.path.exists(f"{a.out}/{j['ds']}/{j['id']}/mask.png"):
            by_img.setdefault(j["img"], []).append(j)
    L, BS = ({}, 1) if a.lat else (None, 16)
    if a.lat:
        t0 = time.time()
        load("sam3")
        a.seg != "sam3" and load(a.seg)
        L["_load"] = time.time() - t0
    imgs = sorted(by_img)
    for bi in range(0, len(imgs), BS):
        t0 = time.time()
        pil = {nm: Image.open(nm).convert("RGB") for nm in imgs[bi:bi + BS]}
        q = []  # unique (image, text) queries: sam_phrase, plus the object name for part-scope samples
        for nm in pil:
            for j in by_img[nm]:
                c = sanitize(TH[j["key"]]["parsed"])
                q += [(nm, c["sam_phrase"])] + ([(nm, c["object_name"])] if c["scope"] == "part" and c["object_name"] else [])
        q = list(dict.fromkeys(q))
        res = dict(zip(q, sam3_text([pil[nm] for nm, _ in q], [t for _, t in q])))
        for nm, im in pil.items():
            W, H = im.size
            for j in by_img[nm]:
                c = sanitize(TH[j["key"]]["parsed"])
                reg, phr, obj, sc = c["rex_phrase"], c["sam_phrase"], c["object_name"], c["scope"]
                boxes = RC.get(f"{nm}\t{reg}", [])
                out = np.zeros((H, W), bool)
                if a.seg != "sam3":
                    bx = boxes or RC.get(f"{nm}\t{obj}", [])
                    if bx:
                        out = box_prompt(a.seg, im, bx)
                else:
                    ms, s = res[(nm, phr)]
                    if len(s):
                        out = ms[gate(ms, s, boxes, (H, W))].any(0)
                    if not out.any() and obj and obj.lower() != phr.lower():  # fall back to the object name
                        if (nm, obj) not in res:
                            res[(nm, obj)] = sam3_text([im], [obj])[0]
                        ms, s = res[(nm, obj)]
                        if len(s):
                            out = ms[gate(ms, s, boxes or RC.get(f"{nm}\t{obj}", []), (H, W))].any(0)
                if sc == "part" and out.sum() >= 50:  # object mask for the grasp-box crop
                    oq = obj or phr
                    if (nm, oq) not in res:
                        res[(nm, oq)] = sam3_text([im], [oq])[0]
                    ms, s = res[(nm, oq)]
                    om = (ms[gate(ms, s, boxes, (H, W))].any(0) if boxes else ms[int(np.argmax(s))]) if len(s) else np.zeros((H, W), bool)
                    np.savez_compressed(f"{a.out}/om/{j['ds']}_{j['id']}.npz", m=om)
                d = f"{a.out}/{j['ds']}/{j['id']}"
                os.makedirs(d, exist_ok=True)
                json.dump({"scope": sc, "rex_phrase": reg, "sam_phrase": phr, "object_name": obj}, open(f"{d}/status.json", "w"))
                Image.fromarray(out.astype(np.uint8) * 255).save(f"{d}/mask.png")  # written last: marks the sample done
        if L is not None:
            L[imgs[bi]] = time.time() - t0
            json.dump(L, open(a.lat, "w"))
        print(f"segment {min(bi + BS, len(imgs))}/{len(imgs)} images", flush=True)


_m = np.zeros((2, 10, 10), bool)
_m[0, :3, :3] = _m[1, 6:, 6:] = True
assert list(rex_gate(_m, np.array([.4, .9]), [[0, 0, 3, 3]], (10, 10))) == [True, False]
assert list(rex_gate(_m, np.array([.4, .9]), [], (10, 10))) == [False, True]

if __name__ == "__main__":
    main()
