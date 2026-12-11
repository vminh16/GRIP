"""Stage 2 (env/rex, transformers 4.57): Rex-Omni boxes for each Thinker rex_phrase; where it finds none, a second pass
on the object name. Cache {image}\\t{phrase} -> [[x0, y0, x1, y1], ...] is shared by every run.
  python -m grip.rex --jobs jobs.jsonl --thinker th.json --cache cache/rex.json [--lat lat.json]"""
import argparse
import json
import os
import time

from PIL import Image

from grip.schema import sanitize

_M = []


def model():
    if not _M:
        import torch
        from rex_omni import RexOmniWrapper
        # fp16 + sdpa: same numerics as the T4 runs; decoding params = A4 agent.py
        _M.append(RexOmniWrapper(model_path="IDEA-Research/Rex-Omni", backend="transformers", max_tokens=4096, temperature=0.0,
                                 top_p=0.05, top_k=1, repetition_penalty=1.05, torch_dtype=torch.float16, attn_implementation="sdpa"))
    return _M[0]


def _boxes(r):
    try:
        pred = r["extracted_predictions"]
        return [p["coords"] for p in pred[next(iter(pred))]] if pred else []
    except (KeyError, IndexError, StopIteration):
        return []


def detect(images, phrases, sub_batch=3):
    """Boxes per (image, phrase); a failing micro-batch falls back to one item at a time."""
    import torch
    out = []
    for i in range(0, len(images), sub_batch):
        ims, cats = images[i:i + sub_batch], phrases[i:i + sub_batch]
        try:
            res = model().inference(images=ims, task="detection", categories=[[c] for c in cats]) if len(ims) > 1 else None
            out += [_boxes(r) for r in res] if res else [_boxes(model().inference(images=ims[0], task="detection", categories=[cats[0]])[0])]
        except Exception as e:
            print("rex fallback:", repr(e)[:200], flush=True)
            torch.cuda.empty_cache()
            for im, c in zip(ims, cats):
                try:
                    out.append(_boxes(model().inference(images=im, task="detection", categories=[c])[0]))
                except Exception:
                    out.append([])
        torch.cuda.empty_cache()
    return [[b for b in bs if len(b) == 4] for bs in out]


def run(pairs, cache, path, L, step):
    todo = sorted({(Image.open(im).size[::-1], im, ph) for im, ph in pairs if f"{im}\t{ph}" not in cache})
    for i in range(0, len(todo), step):
        ch = todo[i:i + step]
        t0 = time.time()
        for (_, im, ph), bs in zip(ch, detect([Image.open(im).convert("RGB") for _, im, _ in ch], [ph for _, _, ph in ch])):
            cache[f"{im}\t{ph}"] = bs
        if L is not None:
            L[f"{ch[0][1]}\t{ch[0][2]}"] = time.time() - t0
        json.dump(cache, open(path, "w"))
        print(f"rex {min(i + step, len(todo))}/{len(todo)}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", required=True)
    ap.add_argument("--thinker", required=True)
    ap.add_argument("--cache", required=True)
    ap.add_argument("--lat")
    a = ap.parse_args()
    jobs = [json.loads(l) for l in open(a.jobs)]
    TH = json.load(open(a.thinker))
    cl = {j["key"]: sanitize(TH[j["key"]]["parsed"]) for j in jobs}
    cache = json.load(open(a.cache)) if os.path.exists(a.cache) else {}
    os.makedirs(os.path.dirname(os.path.abspath(a.cache)), exist_ok=True)
    L, step = ({}, 1) if a.lat else (None, 24)
    if a.lat:
        t0 = time.time()
        model()
        L["_load"] = time.time() - t0
    run([(j["img"], cl[j["key"]]["rex_phrase"]) for j in jobs], cache, a.cache, L, step)
    fb = [(j["img"], c["object_name"]) for j in jobs for c in [cl[j["key"]]]
          if not cache[f"{j['img']}\t{c['rex_phrase']}"] and c["object_name"] and c["object_name"].lower() != c["rex_phrase"].lower()]
    run(fb, cache, a.cache, L, step)
    if a.lat:
        json.dump(L, open(a.lat, "w"))


if __name__ == "__main__":
    main()
