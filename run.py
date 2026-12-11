"""GRIP end to end: Thinker -> Rex -> SAM 3 (+ rex_gate) -> grasp box -> scores. Each stage runs in its own env
(env/vllm, env/rex, env/sam: their transformers versions conflict) and resumes from its outputs.
  python run.py --run grip_3doi --data 3DOI --split full
  python run.py --run abl --data 3DOI,HANDAL-easy --split heldout --no-gate --no-box
  python run.py --table grip_3doi abl              # markdown rows gIoU / cIoU per dataset
Thinker answers and Rex boxes are cached in cache/ (by model + prompt), so runs that share them do not recompute."""
import argparse
import hashlib
import json
import os
import shutil
import statistics
import subprocess
import sys

from grip import data, metrics

QWEN4 = "Qwen/Qwen4-35B-A3B-FP8"
HERE = os.path.dirname(os.path.abspath(__file__))
ENV = os.environ.get("GRIP_ENV", os.path.join(HERE, "env"))


def stage(env, mod, *args, gpus=None):
    e = dict(os.environ, PYTHONPATH=HERE, **({"CUDA_VISIBLE_DEVICES": gpus} if gpus else {}))
    subprocess.run([f"{ENV}/{env}/bin/python", "-u", "-m", f"grip.{mod}", *map(str, args)], check=True, env=e, cwd=HERE)


def slug(model, prompt_file):
    return model.replace("/", "_") + "_" + hashlib.sha1(open(prompt_file, "rb").read()).hexdigest()[:8]


def run(a):
    R = os.path.join(a.root, a.run)
    os.makedirs(R, exist_ok=True)
    samples = {ds: data.load(ds, a.split) for ds in a.data.split(",")}
    jobs = f"{R}/jobs.jsonl"
    open(jobs, "w").write("".join(json.dumps({k: x[k] for k in ("ds", "id", "key", "question")} | {"img": x["image"]}) + "\n"
                                  for xs in samples.values() for x in xs))
    gpus = a.gpus
    tp = len(gpus.split(",")) if gpus else 1
    lat = lambda s: ["--lat", f"{R}/lat_{s}.json"] if a.lat else []
    cache = lambda *p: os.path.join(R, p[-1]) if a.lat else os.path.join(a.cache, *p)  # --lat: fresh, timed calls

    if a.no_thinker:  # Rex and SAM 3 get the raw question
        th = f"{R}/thinker.json"
        q = {j["key"]: j["question"] for j in map(json.loads, open(jobs))}
        json.dump({k: {"parsed": {"object_name": v, "scope": "whole_object", "rex_phrase": v, "sam_phrase": v}} for k, v in q.items()}, open(th, "w"))
    else:
        th = cache("thinker", slug(a.thinker, f"{HERE}/grip/prompts/thinker.md") + ".json")
        stage("vllm", "thinker", "--model", a.thinker, "--jobs", jobs, "--out", th, "--tp", tp, *lat("thinker"), gpus=gpus)
    rex = cache("rex.json")
    stage("rex", "rex", "--jobs", jobs, "--thinker", th, "--cache", rex, *lat("rex"), gpus=gpus and gpus.split(",")[0])
    seg = f"{R}/seg"
    stage("sam", "segment", "--jobs", jobs, "--thinker", th, "--rex", rex, "--out", seg, "--seg", a.seg,
          *(["--no-gate"] if a.no_gate else []), *lat("segment"), gpus=gpus and gpus.split(",")[0])
    masks = f"{R}/masks"
    if a.no_box:
        shutil.rmtree(masks, ignore_errors=True)
        shutil.copytree(seg, masks, ignore=shutil.ignore_patterns("om", "*.json"))
    else:
        bm = a.box_model or a.thinker
        stage("vllm", "box", "--model", bm, "--jobs", jobs, "--seg-dir", seg, "--out", masks, "--tp", tp,
              "--answers", cache("box", slug(bm, f"{HERE}/grip/box.py") + f"_{a.run}.json"), *lat("box"), gpus=gpus)

    scores = {}
    for ds, xs in samples.items():
        s, per = metrics.score(xs, masks)
        scores[ds] = s | {"per_sample": per}
        print(f"{ds:12s} n={s['n']} gIoU {s['gIoU']:.2f} cIoU {s['cIoU']:.2f} P50 {s['P50']:.2f} P50-95 {s['P50-95']:.2f}")
    json.dump(scores, open(f"{R}/scores.json", "w"), indent=1)
    if a.lat:
        L = {s: json.load(open(f"{R}/lat_{s}.json")) for s in ("thinker", "rex", "segment", "box") if os.path.exists(f"{R}/lat_{s}.json")}
        summ = {s: {"load_s": v.pop("_load", None), "mean_s": statistics.mean(v.values()), "median_s": statistics.median(v.values()), "n": len(v)} for s, v in L.items()}
        json.dump(summ, open(f"{R}/latency.json", "w"), indent=1)
        print(json.dumps(summ, indent=1))


def table(runs, root):
    S = {r: json.load(open(os.path.join(root, r, "scores.json"))) for r in runs}
    dss = list(dict.fromkeys(ds for s in S.values() for ds in s))
    print("| run | " + " | ".join(f"{ds} gIoU / cIoU" for ds in dss) + " |")
    print("| --- |" + " --- |" * len(dss))
    for r, s in S.items():
        print(f"| {r} | " + " | ".join(f"{s[ds]['gIoU']:.2f} / {s[ds]['cIoU']:.2f}" if ds in s else "—" for ds in dss) + " |")
    base = runs[-1]
    for r in runs[:-1]:  # paired CI of each run against the last one
        for ds in dss:
            if ds in S[r] and ds in S[base]:
                a, b = S[r][ds]["per_sample"], S[base][ds]["per_sample"]
                print(f"{r} - {base} {ds}: {metrics.ci([a[k] - b[k] for k in b])}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--run")
    ap.add_argument("--data", default="3DOI")
    ap.add_argument("--split", default="full")
    ap.add_argument("--thinker", default=QWEN4)
    ap.add_argument("--no-thinker", action="store_true")
    ap.add_argument("--seg", default="sam3", choices=["sam3", "sam3box", "sam2box"])
    ap.add_argument("--no-gate", action="store_true")
    ap.add_argument("--no-box", action="store_true")
    ap.add_argument("--box-model", help="default: the Thinker model")
    ap.add_argument("--lat", action="store_true", help="one sample per call, per-stage seconds -> latency.json")
    ap.add_argument("--gpus", help="e.g. 0,1 (vLLM tensor-parallel over all; Rex and SAM on the first)")
    ap.add_argument("--root", default="runs")
    ap.add_argument("--cache", default="cache")
    ap.add_argument("--table", nargs="+", metavar="RUN")
    a = ap.parse_args()
    table(a.table, a.root) if a.table else run(a) if a.run else sys.exit(ap.print_usage())
