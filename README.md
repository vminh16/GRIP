# GRIP: Grounded Reasoning for Interaction Parts

[![Paper](https://img.shields.io/badge/arXiv-Paper-b31b1b?logo=arxiv&logoColor=white)](#) [![Project Page](https://img.shields.io/badge/Project-Page-green)](#)

*Authors to be added.*

![GRIP pipeline](assets/pipeline.png)

GRIP is a training-free framework for **zero-shot affordance segmentation**. Given an image and a task instruction
("pick up this suitcase", "where would you tap to scroll?"), it segments the part of the object a person actually
touches. A reasoning VLM decides *which object* and *which interaction part*; an open-set detector grounds the object;
SAM 3 segments the part, kept only where it lies inside the detected object; and a final grasp box trims the mask to the
hand-contact region. Every stage is an off-the-shelf model: no affordance training, no hand-written per-category rules.

GRIP outperforms the zero-shot state of the art, A4-Agent, in gIoU on ReasonAff, RAGNet-3DOI and HANDAL.

## Contents

* [Method](#method)
* [Installation](#installation)
* [Data](#data)
* [Inference on Benchmark Datasets](#inference-on-benchmark-datasets)
* [Results](#results)
* [Acknowledgement](#acknowledgement)
* [Citation](#citation)

## Method

**Motivation.** Running A4-Agent shows that its failures are rarely localization errors: the Dreamer often imagines the
right interaction, yet the Thinker names the wrong part (e.g. *"Can you show me the washing machine?"* → "the washing
machine" instead of the door handle). Choosing *which part* is the bottleneck, so GRIP spends its compute there and
keeps every later stage a plain grounding tool.

GRIP runs four steps, **Think → Locate → Segment → Crop** (figure above):

1. **Think** (*what?*). Qwen4-35B-A3B in thinking mode decides which object the hand holds and where it touches, and
   answers in guided JSON: object name, scope (part / whole object), a detector phrase and a short segmentation phrase.
   A contact check re-asks whole-object answers whether the object has a distinct part the hand touches.
2. **Locate** (*which object?*). Rex-Omni boxes the detector phrase (falling back to the object name).
3. **Segment** (*which part?*). SAM 3 segments the short phrase; `rex_gate` keeps the instances lying inside a Rex box.
4. **Crop** (*where?*). For part answers, Qwen4 boxes where the hand touches on a crop of the object and the mask is
   cut to that box; whole-object answers keep the SAM 3 mask.

| Step | File | Model |
| --- | --- | --- |
| ① Think | `grip/thinker.py`, prompt `grip/prompts/thinker.md` | Qwen4-35B-A3B-FP8 (vLLM) |
| ② Locate | `grip/rex.py` | Rex-Omni |
| ③ Segment | `grip/segment.py` | SAM 3 |
| ④ Crop | `grip/box.py` | Qwen4-35B-A3B-FP8 (vLLM) |

**Differences from A4-Agent.**

| | A4-Agent | GRIP |
| --- | --- | --- |
| Imagination | Dreamer (Qwen-Image) renders the interaction | removed |
| Reasoning | GPT-4o names the part | Qwen4 in thinking mode, contact-first prompt, guided JSON, contact check |
| Detector | Rex-Omni box + points prompt the segmenter | Rex-Omni only selects the object instance (gate) |
| Segmenter | SAM 2 from box + points | SAM 3 from a short text phrase |
| Refinement | — | grasp box on the object crop |

Two prompt rules carry most of the reasoning gain: the target is the **object a person holds or operates**, not the
material or workpiece it acts on (*"make a hole in the wooden board"* → the drill), and unless the instruction names a
part, the answer is the **human-contact region**, not the tool's working end.

## Installation

The three model stacks need conflicting `transformers` versions, so GRIP uses one virtual environment per stage;
`run.py` calls each stage with its own interpreter.

```bash
git clone <repo> GRIP && cd GRIP
./setup.sh            # env/vllm (Thinker, grasp box), env/rex (Rex-Omni, transformers 4.57), env/sam (SAM 3, transformers 5)
huggingface-cli login # SAM 3 is gated: request access at https://huggingface.co/facebook/sam3
```

Requirements: CUDA 12, [uv](https://github.com/astral-sh/uv), a vLLM build that supports Qwen4 (e.g. the
`vllm/vllm-openai:qwen4` image), and a GPU with ≥ 48 GB for the FP8 Thinker (`--gpus 0,1` splits it with tensor
parallelism). Rex-Omni and SAM 3 fit on a 24 GB GPU.

## Data

Put (or link) the benchmark files in `data/` (or set `GRIP_DATA=/path`):

```
data/
├── reasonaff_test.pkl                  + reasonaff/ images and masks   (ReasonAff: huggingface.co/datasets/hqking/affordance-R1)
├── 3doi_easy_reasoning_val.pkl         + 3doi/ images and masks        (RAGNet-3DOI: huggingface.co/datasets/Dongming97/RAGNet)
├── handal_easy_reasoning_val_flat.pkl  + handal/ images and masks      (RAGNet-HANDAL easy)
└── handal_hard_reasoning_val_flat.pkl                                   (RAGNet-HANDAL hard)
```

Sample lists are in `splits/`: `{dataset}_full.txt` is the evaluated set (ReasonAff 350, 3DOI 1012, HANDAL 1003 each),
`{dataset}_heldout.txt` drops the samples used while designing the prompts, and `ReasonAff_qual7.txt` holds the
qualitative examples.

## Inference on Benchmark Datasets

One script per paper table:

```bash
bash scripts/table1_reasonaff.sh        # Table 1: ReasonAff
bash scripts/table2_3doi_handal.sh      # Table 2: RAGNet-3DOI, HANDAL-easy, HANDAL-hard
bash scripts/table4_ablation.sh         # Table 4: component ablation (held-out HANDAL + 3DOI)
bash scripts/table5_backbones.sh        # Table 5: reasoning model x segmenter (3DOI)
bash scripts/latency.sh                 # per-stage latency
```

Extra flags pass through (e.g. `bash scripts/table2_3doi_handal.sh --gpus 0,1`). `run.py` can also be called directly:

```bash
python run.py --run my_run --data 3DOI,HANDAL-easy --split full [--gpus 0,1] \
    [--thinker MODEL | --no-thinker] [--seg sam3|sam3box|sam2box] [--no-gate] [--no-box] [--box-model MODEL] [--lat]
python run.py --table run_a run_b       # markdown table + paired bootstrap CI against the last run
```

Outputs go to `runs/<run>/masks/<dataset>/<id>/mask.png` and `runs/<run>/scores.json`. Thinker answers and Rex boxes are
cached in `cache/`, so runs that share them (e.g. the ablation rows) do not recompute them, and every stage resumes.

**Metrics.** gIoU, cIoU, P50 and P50-95. ReasonAff follows Affordance-R1 (IoU > t, empty union = 0); 3DOI and HANDAL
follow RAGNet (IoU ≥ t, empty union = 1). A missing prediction counts as an empty mask. On ReasonAff GRIP runs without
the grasp box (`--no-box`): its questions often target the working end (a knife blade, a mouse button), which the grasp
box is designed to exclude.

## Results

**ReasonAff** (350 samples)

| Method | gIoU | cIoU | P50 | P50-95 |
| --- | --- | --- | --- | --- |
| Affordance-R1 | 67.41 | 62.72 | 74.50 | 55.22 |
| A4-Agent | 70.52 | 64.62 | 75.24 | 55.22 |
| **GRIP** | **74.29** | **67.45** | **84.00** | **62.03** |

**RAGNet-3DOI and HANDAL** (gIoU / cIoU)

| Method | 3DOI | HANDAL-easy | HANDAL-hard |
| --- | --- | --- | --- |
| Affordance-R1 | 39.0 / 33.4 | 43.1 / 38.7 | 40.7 / 37.9 |
| AffordanceVLM | 38.1 / 39.4 | 58.3 / 58.1 | 58.2 / 57.8 |
| A4-Agent | 63.9 / 58.3 | 61.1 / **61.7** | 61.0 / **59.6** |
| **GRIP** | **75.15 / 70.05** | **61.78** / 60.41 | **61.34** / 59.01 |

**Ablation** (held-out: HANDAL-easy / -hard 703 each, 3DOI 912; gIoU / cIoU)

| Thinker | SAM prompt | rex_gate | Grasp box | HANDAL-easy | HANDAL-hard | 3DOI |
| --- | --- | --- | --- | --- | --- | --- |
| | question | ✓ | | 29.22 / 13.29 | 20.04 / 4.73 | 42.66 / 23.23 |
| ✓ | Rex box | | | 49.99 / 36.82 | 49.13 / 35.33 | 70.92 / 61.48 |
| ✓ | text | | | 59.93 / 58.46 | 59.21 / 55.43 | 71.98 / 60.92 |
| ✓ | text | ✓ | | 58.89 / 56.97 | 58.12 / 54.29 | 75.05 / 66.86 |
| ✓ | text | ✓ | ✓ | **61.80 / 60.67** | **61.15 / 59.15** | **75.22 / 69.77** |

**Backbones** (RAGNet-3DOI, gIoU / cIoU)

| Method | Reasoning | Segmentation | gIoU | cIoU |
| --- | --- | --- | --- | --- |
| A4-Agent | GPT-4o | SAM2-L | 62.30 | 54.43 |
| A4-Agent | Qwen2.5-VL-7B | SAM2-L | 58.48 | 49.26 |
| GRIP | Qwen2.5-VL-7B | SAM 3 | 63.15 | 55.92 |
| GRIP | Qwen4-35B-A3B | SAM2-L (Rex box prompt) | **75.50** | 68.45 |
| GRIP | Qwen4-35B-A3B | SAM 3 | 75.15 | **70.05** |

**Latency** (one sample at a time, 7 qualitative ReasonAff samples)

| Stage | GPU | Mean (s) | Median (s) |
| --- | --- | --- | --- |
| Thinker | A100-80GB | 52.8 | 39.3 |
| Rex-Omni | L4 | 2.0 | 2.2 |
| SAM 3 + rex_gate | L4 | 2.2 | 2.0 |
| Grasp box | A100-80GB | 4.1 | 4.1 |

Model loading (≈ 335 s, once) is excluded; the Thinker takes 86% of the time.

**Qualitative.**

![Qualitative comparison](assets/qualitative.png)

On ReasonAff samples where A4-Agent scores IoU ≈ 0, GRIP reaches 0.88-0.97: A4-Agent picks the bottle
neck instead of the body, a "bottom navigation area" instead of the tablet screen, the wrong suitcase handle, only the
left mouse button, or fails to parse its own JSON. GRIP's remaining errors are mostly Thinker errors as well: a wrong
part ("bucket body" for the handle), a part named too finely or too coarsely ("lid knob" vs "lid", "mouse body" vs
"scroll wheel"), and questionable ground truth (38 "lean against" questions annotated with the seat).

## Acknowledgement

GRIP builds on Qwen, [Rex-Omni](https://github.com/IDEA-Research/Rex-Omni), [SAM 3](https://huggingface.co/facebook/sam3)
and [vLLM](https://github.com/vllm-project/vllm), and follows the evaluation protocol of [A4-Agent](https://github.com/EnVision-Research/A4-Agent). We thank the authors
of Affordance-R1 and RAGNet for their benchmarks.

## Citation

```bibtex
@article{grip2026,
  title   = {GRIP: Grounded Reasoning for Interaction Parts},
  author  = {TBD},
  journal = {arXiv preprint},
  year    = {2026}
}
```
