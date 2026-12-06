"""CPU-only end-to-end test of the stage logic with fake models. No GPU, no downloads.
python mock_test.py   -> runs every stage on fake A-OKVQA + CV-Bench items and scores them."""
import json
import os
import random
import shutil
import tempfile

from PIL import Image

import config as C
import evaluate as E
import stages as S
from data import load_items


class MockLLM:
    def __init__(self, name, fail_rate=0.1):
        self.name, self.rng, self.fail = name, random.Random(sum(map(ord, name))), fail_rate
        self.seen = []

    def generate(self, requests, temperature, max_tokens, repetition_penalty=None):
        out = []
        for r in requests:
            t = r["text"]
            self.seen.append(r)
            if self.rng.random() < self.fail and "aligning agent" not in t:
                out.append("I cannot answer in that format.")          # parse failure
            elif "aligning agent" in t:
                out.append(json.dumps({"reasoning": "x", "alignment": str(self.rng.choice([0, 1]))})
                           if self.rng.random() > 0.1 else "garbage")
            elif "pick out the set of experts" in t:
                assert "Reminder, the question is:" in t
                assert C.FORCE_PLANNER or t.count("There are ") + t.count("There is ") >= 2, "planner called without disagreement"
                if "There are 3 agents" in t:
                    out.append("{}")
                else:
                    ex = self.rng.sample(["detector", "grounder", "spatial", "ocr", "reasoning",
                                          "attribute", "captioning", "telescope"], 2)
                    out.append(json.dumps({"experts": ex, "inputs": {e: {
                        "disagreement": f"agents disagree ({e})", "justification": "j",
                        "arguments": ["cat", "dog"]} for e in ex}}))
            elif "aggregator model" in t:
                out.append(f"Reasoning: picked.\nAnswer: {self._ans(t)}\nConfidence: 0.9")
            elif "Here is the provided question" in t or t == C.OCR_PROMPT:
                out.append(f"[{self.name} tool output]")
            elif "review the following solutions" in t:
                out.append(f"Reasoning: after debate.\nAnswer: {self._ans(t)}")   # no confidence
            else:
                out.append(f"Answer: {self._ans(t)}\nReasoning: because.\nConfidence: 0.8")
        return out

    def _ans(self, t):
        if "letter of the correct option" in t or "Options:" in t:
            return self.rng.choice(["(A)", "B", "Option C", "a"])
        return self.rng.choice(["cat", "Cat", "dog", "two"])


SEEN = {}


class MockTools:
    def detector(self, p):
        from runners import detector_text
        return detector_text({"cat": [[0.1, 0.1, 0.5, 0.5]], "person": [[0, 0, 1, 1], [0.2, 0.2, 0.4, 0.9]]})
    def grounder(self, p, t): return f"The grounding expert found a {t} with score 0.5. "
    def spatial(self, p, q):
        assert q.startswith("Question:"), q
        return "the cat is left of the dog"


def make_items(root, ds, n):
    d = os.path.join(root, ds)
    os.makedirs(d, exist_ok=True)
    img = os.path.join(d, "x.png")
    Image.new("RGB", (8, 8)).save(img)
    items = []
    for i in range(n):
        if ds == "aokvqa":
            items.append({"qid": f"q{i}", "dataset": ds, "image": img, "question": "What animal?",
                          "answer_form": "one word or phrase",
                          "gt": ["cat"] * 4 + ["dog"] * 2 + ["kitten"] * 4, "choices": None, "meta": {}})
        else:
            src = ["ADE20K", "COCO", "Omni3D"][i % 3]
            items.append({"qid": f"cvb_{i:05d}", "dataset": ds, "image": img,
                          "question": "How many cats?\nOptions: (A) 1 (B) 2 (C) 3",
                          "answer_form": "the letter of the correct option, e.g. (A)",
                          "gt": "(B)", "choices": ["1", "2", "3"],
                          "meta": {"type": "3D" if src == "Omni3D" else "2D",
                                   "task": ["Count", "Relation", "Depth"][i % 3], "source": src}})
    with open(os.path.join(d, "items.jsonl"), "w") as f:
        for it in items:
            f.write(json.dumps(it) + "\n")


def run(ds, n=30, crash_at=None, expect_gate=True):
    root = tempfile.mkdtemp()
    make_items(root, ds, n)
    items = load_items(root, ds, None)
    res = os.path.join(root, "results")
    for st in C.STAGES:
        runner = MockTools() if st == "tools_light" else MockLLM(st)
        SEEN[st] = getattr(runner, "seen", [])
        if S.pending_calls(st, items, res) == 0:
            runner = None
        if st == crash_at:   # simulate a crash halfway: only half the items get done
            S.run_stage(st, items[: n // 2], res, runner)
        S.run_stage(st, items, res, runner)   # resume: must skip finished items
    rep = E.main(root, ds, res)
    # prompt-content invariants on what the r1 agents actually saw
    r1 = [r for r in SEEN["r1_ovis"] if "review the following solutions" in r["text"]]
    assert all("Here is information about the image from expert(s)" in r["text"] for r in r1)
    if not C.NO_TOOLS:
        assert any("expert_agreement" in r["text"] for r in r1), "scores never reached debate"
    pl = [r for r in SEEN["plan"]]
    assert all("Do not add an expert unless absolutely necessary" in r["text"] and "<<" not in r["text"] for r in pl)
    assert all("Disagreement:" in r["text"] for r in SEEN["tools_internvl"])
    if C.NO_TOOLS:
        assert not any("expert_agreement" in r["text"] for r in r1)
    # invariants
    for st in C.STAGES:
        recs = [json.loads(l) for l in open(os.path.join(res, f"{st}.jsonl"))] if os.path.exists(os.path.join(res, f"{st}.jsonl")) else []
        assert len({r["qid"] for r in recs}) == len(recs), f"duplicate records in {st}"
    plan = S.load_stage(res, "plan")
    for q, p in plan.items():
        if p["skipped_no_disagreement"]:
            assert p["experts"] == [] and p["n_groups"] <= 1
    if expect_gate:
        assert any(p["skipped_no_disagreement"] for p in plan.values()), "gate never fired"
    # subset filter
    sub_t = S.filter_items(items, "tools:results", root)
    assert all(plan[it["qid"]]["experts"] for it in sub_t)
    sub_u = S.filter_items(items, "unanimous_wrong:results", root)
    assert all(plan[it["qid"]]["unanimous"] for it in sub_u)
    agg = S.load_stage(res, "aggregate")
    assert len(agg) == n, (len(agg), n)
    shutil.rmtree(root)
    return rep


if __name__ == "__main__":
    C.DISCUSSION_WITH_QUESTION = True
    run("aokvqa", n=12)
    assert all(r["text"].startswith("Here was the initial prompt:") for r in SEEN["r1_ovis"])
    C.DISCUSSION_WITH_QUESTION = False
    # ablation switches
    C.NO_TOOLS = True
    run("cvbench", n=12)
    assert all("<<TOOL_OUTPUTS>>" not in r["text"] and "\n\nNone\n\n" in r["text"] for r in SEEN["r1_ovis"])
    C.NO_TOOLS = False
    C.FORCE_PLANNER = True
    run("cvbench", n=12, expect_gate=False)
    assert len(SEEN["plan"]) == 12, "force_planner should call planner on every item"
    C.FORCE_PLANNER = False
    for ds in ("aokvqa", "cvbench"):
        rep = run(ds, crash_at="r1_minicpm")
        print(ds, json.dumps(rep, indent=1)[:1800], "\n")
    print("ALL MOCK CHECKS PASSED")
