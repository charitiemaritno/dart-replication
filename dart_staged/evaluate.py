"""Score a results folder. Usage: python evaluate.py <data_root> <dataset> <results_dir> [limit]"""
import json
import re
import sys
from collections import Counter, defaultdict

import config as C
from common import load_stage, majority, norm_answer, parse_qa
from data import load_items

# --- VQA answer normalisation (Antol et al. 2015 eval, condensed) ---------------
_NUM = {"none": "0", "zero": "0", "one": "1", "two": "2", "three": "3", "four": "4",
        "five": "5", "six": "6", "seven": "7", "eight": "8", "nine": "9", "ten": "10"}
_ART = {"a", "an", "the"}
_PUNCT = re.compile(r"[;/\[\]\"{}()=+\\_\-><@`,?!*#%^&$:']")


def vqa_norm(s):
    s = (s or "").lower().replace("\n", " ").replace("\t", " ").strip()
    s = _PUNCT.sub("", s)
    s = re.sub(r"(?<!\d)\.(?!\d)", "", s)
    words = [_NUM.get(w, w) for w in s.split() if w not in _ART]
    return " ".join(words)


def vqa_acc(pred, gts, normalise=True):
    """min(#annotators who gave pred / 3, 1)  (A-OKVQA direct-answer metric)."""
    if pred is None:
        return 0.0
    f = vqa_norm if normalise else (lambda x: (x or "").strip().lower())
    p = f(pred)
    return min(1.0, sum(f(g) == p for g in gts) / 3.0)


def score(item, pred):
    if item["dataset"] == "aokvqa":
        return vqa_acc(pred, item["gt"])
    return float(pred == item["gt"])


def cvbench_summary(items, preds):
    by_src, by_task = defaultdict(list), defaultdict(list)
    for it in items:
        s = score(it, preds.get(it["qid"]))
        by_src[it["meta"]["source"]].append(s)
        by_task[it["meta"]["task"]].append(s)
    m = lambda v: 100 * sum(v) / len(v) if v else float("nan")
    src = {k: m(v) for k, v in by_src.items()}
    two_d = [src[k] for k in ("ADE20K", "COCO") if k in src]
    two_d = sum(two_d) / len(two_d) if two_d else float("nan")
    three_d = src.get("Omni3D", float("nan"))
    return {"overall(official)": (two_d + three_d) / 2, "2D": two_d, "3D": three_d,
            **{f"task:{k}": m(v) for k, v in sorted(by_task.items())}}


def main(data_root, dataset, res, limit=None):
    items = load_items(data_root, dataset, limit)
    st = {s: load_stage(res, s) for s in
          ["r0_" + a for a in C.AGENT_ORDER] + ["r1_" + a for a in C.AGENT_ORDER] +
          ["plan", "aggregate"]}
    items = [it for it in items if it["qid"] in st["aggregate"]] or items
    n = len(items)

    def parsed(stage, q):
        return parse_qa((st[stage].get(q) or {}).get("raw"))

    systems = {}
    for a in C.AGENT_ORDER:
        systems[f"single {a} (r0)"] = {it["qid"]: norm_answer(it, p["answer"]) if (p := parsed(f"r0_{a}", it["qid"])) else None for it in items}
    systems["r0 majority vote"] = {it["qid"]: majority(it, [parsed(f"r0_{a}", it["qid"]) for a in C.AGENT_ORDER]) for it in items}
    systems["r1 majority vote"] = {it["qid"]: majority(it, [parsed(f"r1_{a}", it["qid"]) for a in C.AGENT_ORDER]) for it in items}
    systems["DART (aggregator)"] = {it["qid"]: (st["aggregate"].get(it["qid"]) or {}).get("final") for it in items}
    # early exit: unanimous r0 -> keep it, else DART. Free to compute from saved stages.
    ee = {}
    for it in items:
        p = st["plan"].get(it["qid"]) or {}
        ee[it["qid"]] = systems["r0 majority vote"][it["qid"]] if p.get("unanimous") else systems["DART (aggregator)"][it["qid"]]
    systems["DART + early exit on unanimous r0 [R]"] = ee

    report = {"dataset": dataset, "n": n, "systems": {}}
    for name, preds in systems.items():
        if dataset == "cvbench":
            report["systems"][name] = cvbench_summary(items, preds)
        else:
            report["systems"][name] = {"acc": 100 * sum(score(it, preds.get(it["qid"])) for it in items) / n,
                                       "acc_exact_match": 100 * sum(vqa_acc(preds.get(it["qid"]), it["gt"], False) for it in items) / n}

    # diagnostics
    plans = [st["plan"].get(it["qid"]) or {} for it in items]
    report["diagnostics"] = {
        "unanimous_r0_%": 100 * sum(p.get("unanimous", False) for p in plans) / n,
        "items_with_tools_%": 100 * sum(bool(p.get("experts")) for p in plans) / n,
        "planner_called_%": 100 * sum(p.get("skipped_no_disagreement") is False for p in plans) / n,
        "tool_counts": dict(Counter(e for p in plans for e in p.get("experts", []))),
        "unknown_tool_names": dict(Counter(e for p in plans for e in p.get("unknown_experts", []))),
        "parse_fail_%": {s: 100 * sum(parsed(s, it["qid"]) is None for it in items) / n
                         for s in st if s.startswith(("r0_", "r1_"))},
        "answer_fallback_parse_%": {s: 100 * sum(bool((parsed(s, it["qid"]) or {}).get("fallback")) for it in items) / n
                                    for s in st if s.startswith(("r0_", "r1_"))},
        "aggregator_fallback_%": 100 * sum((st["aggregate"].get(it["qid"]) or {}).get("used_fallback", True) for it in items) / n,
    }
    if dataset == "cvbench":
        by_task = defaultdict(Counter)
        for it, p in zip(items, plans):
            by_task[it["meta"]["task"]].update(p.get("experts", []) or ["(none)"])
        report["diagnostics"]["tools_by_task"] = {k: dict(v) for k, v in by_task.items()}
    return report


if __name__ == "__main__":
    a = sys.argv[1:]
    r = main(a[0], a[1], a[2], int(a[3]) if len(a) > 3 else None)
    print(json.dumps(r, indent=2))
