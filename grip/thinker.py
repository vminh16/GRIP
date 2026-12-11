"""Stage 1 (env/vllm): Thinker. Per sample: thinking pass -> JSON (guided retry if the reply has none) -> contact check
on whole-object answers. Resumes from --out.
  python -m grip.thinker --model Qwen/Qwen4-35B-A3B-FP8 --jobs jobs.jsonl --out cache/thinker/x.json [--lat lat.json]"""
import argparse
import json
import os
import time

from PIL import Image

from grip.schema import CC_PROMPT, CC_SCHEMA, THINK_SCHEMA, last_json, parse_think, sanitize

PROMPT = open(os.path.join(os.path.dirname(__file__), "prompts", "thinker.md"), encoding="utf-8").read()


def json_sp(SamplingParams, schema, max_tokens=200, temperature=0, **kw):
    """vLLM SamplingParams constrained to a JSON schema (structured_outputs on new vLLM, guided_decoding on old)."""
    try:
        from vllm.sampling_params import StructuredOutputsParams
        return SamplingParams(temperature=temperature, max_tokens=max_tokens, structured_outputs=StructuredOutputsParams(json=schema), **kw)
    except Exception:
        from vllm.sampling_params import GuidedDecodingParams
        return SamplingParams(temperature=temperature, max_tokens=max_tokens, guided_decoding=GuidedDecodingParams(json=schema), **kw)


def llm(model, tp=1):
    from vllm import LLM
    return LLM(model, trust_remote_code=True, max_model_len=16384, limit_mm_per_prompt={"image": 1}, enforce_eager=True,
               gpu_memory_utilization=0.92, tensor_parallel_size=tp)


def chat(m, msgs, sp, think=False):
    return [r.outputs[0].text for r in m.chat(msgs, sp, chat_template_kwargs={"enable_thinking": think})]


def think(m, jobs, think_tokens=1024):
    """jobs [{key, img, question}] -> {key: {raw, parsed, clean}}; one vLLM batch per phase."""
    from vllm import SamplingParams

    msg = lambda j, p: [{"role": "user", "content": [{"type": "image_pil", "image_pil": Image.open(j["img"]).convert("RGB")}, {"type": "text", "text": p}]}]
    prompt = lambda q: PROMPT.replace("TASK", q)
    raws = chat(m, [msg(j, prompt(j["question"])) for j in jobs], SamplingParams(temperature=0, max_tokens=think_tokens), think=True)
    parsed = [parse_think(r) for r in raws]

    bad = [k for k, d in enumerate(parsed) if d is None]
    if bad:  # thinking ran out of tokens or the reply has no valid JSON: ask for the JSON, guided
        p2 = [msg(jobs[k], f"{prompt(jobs[k]['question'])}\n\n[Your reasoning so far]:\n{raws[k][-2500:]}\n\nBased on your reasoning above, output the final JSON answer now (never 'none').") for k in bad]
        for k, t in zip(bad, chat(m, p2, json_sp(SamplingParams, THINK_SCHEMA))):
            raws[k] += "\n\n### Phase2 JSON\n" + t
            parsed[k] = parse_think(t)
        still = [k for k in bad if parsed[k] is None]
        if still:
            p3 = [msg(jobs[k], f"{prompt(jobs[k]['question'])}\n\nOutput the final JSON answer now (never 'none').") for k in still]
            for k, t in zip(still, chat(m, p3, json_sp(SamplingParams, THINK_SCHEMA, temperature=0.7, top_p=0.8, seed=0))):
                raws[k] += "\n\n### Phase2 Retry\n" + t
                parsed[k] = parse_think(t)
                if parsed[k] is None:
                    lj = last_json(t) or {}
                    fix = lambda v, df: df if not isinstance(v, str) or not v.strip() or v.strip().lower() in ("none", "null", "n/a") else v.strip()
                    parsed[k] = {"object_name": fix(lj.get("object_name"), "object"),
                                 "scope": lj.get("scope") if lj.get("scope") in ("part", "whole_object") else "whole_object",
                                 "rex_phrase": fix(lj.get("rex_phrase"), "the object"), "sam_phrase": fix(lj.get("sam_phrase"), "object")}

    cc = [k for k, d in enumerate(parsed) if d["scope"] == "whole_object"]
    if cc:  # contact check: does this whole object have a distinct part the hand touches?
        p4 = [msg(jobs[k], CC_PROMPT.format(q=jobs[k]["question"], obj=sanitize(parsed[k])["object_name"])) for k in cc]
        for k, t in zip(cc, chat(m, p4, json_sp(SamplingParams, CC_SCHEMA, max_tokens=160))):
            raws[k] += "\n\n### Contact check\n" + t
            try:
                c = json.loads(t)
            except Exception:
                c = last_json(t) or {}
            obj = sanitize(parsed[k])["object_name"].lower()
            sp, rx = (c.get("sam_phrase") or "").strip(), (c.get("rex_phrase") or "").strip()
            if c.get("has_distinct_contact_part") and sp and sp.lower() not in ("none", "null", "n/a", obj):
                parsed[k] = {**parsed[k], "scope": "part", "rex_phrase": rx or sp, "sam_phrase": sp, "cc_flipped": True}
    return {j["key"]: {"raw": r, "parsed": d, "clean": sanitize(d)} for j, r, d in zip(jobs, raws, parsed)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--jobs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tp", type=int, default=1)
    ap.add_argument("--lat", help="one sample per call; seconds per key (+ _load) written here")
    a = ap.parse_args()
    jobs = [json.loads(l) for l in open(a.jobs)]
    out = json.load(open(a.out)) if os.path.exists(a.out) else {}
    todo = [j for j in jobs if j["key"] not in out]
    if not todo:
        return
    t0 = time.time()
    m = llm(a.model, a.tp)
    L = {"_load": time.time() - t0}
    if a.lat:
        think(m, todo[:1])  # warm-up, not timed
    step = 1 if a.lat else 256
    for i in range(0, len(todo), step):
        t0 = time.time()
        out.update(think(m, todo[i:i + step]))
        L[todo[i]["key"]] = time.time() - t0
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        json.dump(out, open(a.out, "w"))
        print(f"thinker {len(out)}/{len(jobs)}", flush=True)
    if a.lat:
        json.dump(L, open(a.lat, "w"))


if __name__ == "__main__":
    main()
