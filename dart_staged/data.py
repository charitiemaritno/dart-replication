"""Dataset preparation (run once, on CPU) and item loading.

Item schema (one JSON line each in <data_root>/<dataset>/items.jsonl):
  qid, dataset, image (abs path), question, answer_form, gt, choices, meta
"""
import json
import os
import random
import shutil
import tarfile
import urllib.request
import zipfile

AOKVQA_URL = "https://prior-datasets.s3.us-east-2.amazonaws.com/aokvqa/aokvqa_v1p0.tar.gz"
COCO_VAL_URL = "http://images.cocodataset.org/zips/val2017.zip"

ANSWER_FORM = {
    "aokvqa": "one word or phrase",                                   # [C]
    "cvbench": "the letter of the correct option, e.g. (A)",          # [R] new dataset
}


def _download(url, dest):
    if os.path.exists(dest):
        return dest
    tmp = dest + ".part"
    with urllib.request.urlopen(url) as r, open(tmp, "wb") as f:
        shutil.copyfileobj(r, f, length=1 << 22)
    os.replace(tmp, dest)
    return dest


def prepare_aokvqa(root):
    d = os.path.join(root, "aokvqa")
    os.makedirs(d, exist_ok=True)
    ann = os.path.join(d, "aokvqa_v1p0_val.json")
    if not os.path.exists(ann):
        tgz = _download(AOKVQA_URL, os.path.join(d, "aokvqa.tar.gz"))
        with tarfile.open(tgz) as t:
            t.extractall(d)
    img_dir = os.path.join(d, "val2017")
    if not os.path.isdir(img_dir):
        z = _download(COCO_VAL_URL, os.path.join(d, "val2017.zip"))
        with zipfile.ZipFile(z) as zf:
            zf.extractall(d)
        os.remove(z)
    with open(ann) as f:
        rows = json.load(f)
    items = []
    for r in rows:
        items.append({
            "qid": r["question_id"],
            "dataset": "aokvqa",
            # COCO 2017 file names are the zero-padded image id; replaces the repo's
            # Google-Drive id->filename map
            "image": os.path.join(img_dir, f"{r['image_id']:012d}.jpg"),
            "question": r["question"],
            "answer_form": ANSWER_FORM["aokvqa"],
            "gt": r["direct_answers"],
            "choices": None,
            "meta": {"difficult": r.get("difficult_question", False)},
        })
    _write(d, items)
    return len(items)


def prepare_cvbench(root):
    from datasets import load_dataset
    d = os.path.join(root, "cvbench")
    img_dir = os.path.join(d, "images")
    os.makedirs(img_dir, exist_ok=True)
    ds = load_dataset("nyu-visionx/CV-Bench", split="test")
    items = []
    for i, r in enumerate(ds):
        qid = f"cvb_{i:05d}"
        path = os.path.join(img_dir, f"{qid}.png")
        if not os.path.exists(path):
            r["image"].convert("RGB").save(path)
        choices = list(r["choices"])
        opts = " ".join(f"({'ABCDEF'[k]}) {c}" for k, c in enumerate(choices))
        items.append({
            "qid": qid,
            "dataset": "cvbench",
            "image": path,
            "question": f"{r['question']}\nOptions: {opts}",
            "answer_form": ANSWER_FORM["cvbench"],
            "gt": r["answer"].strip(),           # e.g. "(C)"
            "choices": choices,
            "meta": {"type": r["type"], "task": r["task"], "source": r["source"],
                     "idx": r["idx"]},
        })
    _write(d, items)
    return len(items)


def _write(d, items):
    with open(os.path.join(d, "items.jsonl"), "w") as f:
        for it in items:
            f.write(json.dumps(it) + "\n")


def load_items(root, dataset, limit=None, seed=0):
    with open(os.path.join(root, dataset, "items.jsonl")) as f:
        items = [json.loads(l) for l in f if l.strip()]
    if not limit or limit >= len(items):
        return items
    rng = random.Random(seed)
    if dataset == "cvbench":
        # stratify by task so a pilot/subset covers count, relation, depth, distance
        by_task = {}
        for it in items:
            by_task.setdefault(it["meta"]["task"], []).append(it)
        for v in by_task.values():
            rng.shuffle(v)
        out, k = [], 0
        while len(out) < limit:
            for v in by_task.values():
                if k < len(v) and len(out) < limit:
                    out.append(v[k])
            k += 1
        return sorted(out, key=lambda x: x["qid"])
    return sorted(rng.sample(items, limit), key=lambda x: str(x["qid"]))
