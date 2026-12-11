"""The four benchmarks: samples (image, question, GT mask) and the sample lists in splits/. No torch."""
import os
import pickle

ROOT = os.environ.get("GRIP_DATA", "data")  # dir holding the pkls and the image/mask trees they point to
PKL = {
    "ReasonAff": "reasonaff_test.pkl",
    "3DOI": "3doi_easy_reasoning_val.pkl",
    "HANDAL-easy": "handal_easy_reasoning_val_flat.pkl",
    "HANDAL-hard": "handal_hard_reasoning_val_flat.pkl",
}
SPLITS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "splits")


def sid(x):
    return os.path.splitext(os.path.basename(x["frame_path"]))[0]


def path(p):
    """pkl paths are relative to the repo that built them ("./data/..."): resolve them under ROOT."""
    p = os.path.normpath(p)
    return os.path.join(ROOT, p[len("data/"):]) if p.startswith("data/") else p


def load(ds, split="full"):
    """[{ds, id, img, image, mask, question}] for the ids in splits/{ds}_{split}.txt, in that file's order."""
    by_id = {sid(x): x for x in pickle.load(open(os.path.join(ROOT, PKL[ds]), "rb"))}
    ids = open(os.path.join(SPLITS, f"{ds}_{split}.txt")).read().split()
    return [{"ds": ds, "id": i, "key": f"{ds}/{i}", "img": os.path.basename(by_id[i]["frame_path"]),
             "image": path(by_id[i]["frame_path"]), "mask": path(by_id[i]["mask_path"]), "question": by_id[i]["question"]}
            for i in ids]


assert path("./data/3doi/images/a.jpg") == os.path.join(ROOT, "3doi/images/a.jpg")
