"""Stage 4 (env/vllm): grasp box. For each part-scope sample the VLM boxes the hand-contact region on a crop around the
object (bbox_2d, 0-1000 on the crop); the final mask is the stage-3 mask inside that box.
  python -m grip.box --model Qwen/Qwen4-35B-A3B-FP8 --jobs jobs.jsonl --seg-dir W --answers cache/box/x.json --out R [--lat f]
-> R/{ds}/{id}/mask.png for every job (unchanged copy where there is no usable box)."""
import argparse
import json
import os
import shutil
import time

import numpy as np
from PIL import Image

PROMPT = (
    'Task: "{task}"\n'
    'The {obj} is the main object in this image. Locate the {text}: the region of the {obj} that a person\'s hand '
    'actually wraps around or touches to do the task. Exclude the working end (jaws, blade, head, bit, bowl) and any '
    'bare metal neck or hinge the hand does not touch. If the whole {obj} is the {text}, box the whole {obj}.\n'
    'Reply with JSON only: {{"bbox_2d": [x1, y1, x2, y2]}} in 0-1000 coordinates relative to this image.'
)
SCHEMA = {"type": "object", "properties": {"bbox_2d": {"type": "array", "items": {"type": "integer"}, "minItems": 4, "maxItems": 4}},
          "required": ["bbox_2d"], "additionalProperties": False}


def crop_box(om, pad=0.4):
    """The object's bounding box padded by pad on each side, clipped to the image."""
    H, W = om.shape
    ys, xs = np.where(om)
    w, h = np.ptp(xs) + 1, np.ptp(ys) + 1
    return [int(max(0, xs.min() - pad * w)), int(max(0, ys.min() - pad * h)), int(min(W, xs.max() + pad * w + 1)), int(min(H, ys.max() + pad * h + 1))]


def to_image(raw, c):
    """0-1000 box on crop c -> image-pixel box, or None if unparsable/degenerate."""
    try:
        b = json.loads(raw)["bbox_2d"]
    except Exception:
        return None
    x1, y1, x2, y2 = (min(max(v, 0), 1000) / 1000 for v in b)
    if x2 <= x1 or y2 <= y1:
        return None
    cw, ch = c[2] - c[0], c[3] - c[1]
    return [c[0] + x1 * cw, c[1] + y1 * ch, c[0] + x2 * cw, c[1] + y2 * ch]


def cut(base, b):
    """base inside box b, or None when that is empty or changes nothing."""
    box = np.zeros_like(base)
    box[int(b[1]):int(np.ceil(b[3])), int(b[0]):int(np.ceil(b[2]))] = True
    m = base & box
    return m if m.any() and m.sum() != base.sum() else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--jobs", required=True)
    ap.add_argument("--seg-dir", required=True)
    ap.add_argument("--answers", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tp", type=int, default=1)
    ap.add_argument("--lat")
    a = ap.parse_args()
    rows = []
    for j in map(json.loads, open(a.jobs)):
        d = f"{a.seg_dir}/{j['ds']}/{j['id']}"
        st, om_p = json.load(open(f"{d}/status.json")), f"{a.seg_dir}/om/{j['ds']}_{j['id']}.npz"
        row = {"j": j, "src": d, "crop": None}
        if st["scope"] == "part" and os.path.exists(om_p):
            base = np.array(Image.open(f"{d}/mask.png").convert("L")) > 127
            om = np.load(om_p)["m"] | base
            if om.sum() >= 50:
                row.update(base=base, crop=crop_box(om), prompt=PROMPT.format(task=j["question"], obj=st["object_name"], text=st["sam_phrase"]))
        rows.append(row)

    ans = json.load(open(a.answers)) if os.path.exists(a.answers) else {}
    todo = [r for r in rows if r["crop"] and r["j"]["key"] not in ans]
    if todo:
        from vllm import SamplingParams
        from grip.thinker import chat, json_sp, llm
        t0 = time.time()
        m = llm(a.model, a.tp)
        L, step = {"_load": time.time() - t0}, 1 if a.lat else 256
        sp = json_sp(SamplingParams, SCHEMA, max_tokens=64)
        os.makedirs(os.path.dirname(os.path.abspath(a.answers)), exist_ok=True)
        for i in range(0, len(todo), step):
            ch = todo[i:i + step]
            t0 = time.time()
            msgs = [[{"role": "user", "content": [{"type": "image_pil", "image_pil": Image.open(r["j"]["img"]).convert("RGB").crop(r["crop"])},
                                                  {"type": "text", "text": r["prompt"]}]}] for r in ch]
            for r, t in zip(ch, chat(m, msgs, sp)):
                ans[r["j"]["key"]] = t
            L[ch[0]["j"]["key"]] = time.time() - t0
            json.dump(ans, open(a.answers, "w"))
            print(f"box {len(ans)}", flush=True)
        if a.lat:
            json.dump(L, open(a.lat, "w"))

    n = 0
    for r in rows:
        o = f"{a.out}/{r['j']['ds']}/{r['j']['id']}"
        os.makedirs(o, exist_ok=True)
        b = to_image(ans.get(r["j"]["key"], ""), r["crop"]) if r["crop"] else None
        m = cut(r["base"], b) if b else None
        if m is None:
            shutil.copy(f"{r['src']}/mask.png", f"{o}/mask.png")
        else:
            Image.fromarray(m.astype(np.uint8) * 255).save(f"{o}/mask.png")
            n += 1
    print(f"box: cut {n}/{len(rows)}", flush=True)


assert to_image('{"bbox_2d": [0, 0, 500, 1000]}', [10, 20, 110, 220]) == [10, 20, 60, 220]
assert to_image('{"bbox_2d": [5, 5, 5, 9]}', [0, 0, 10, 10]) is None
assert cut(np.ones((4, 4), bool), [0, 0, 2, 4]).sum() == 8 and cut(np.ones((4, 4), bool), [0, 0, 4, 4]) is None

if __name__ == "__main__":
    main()
