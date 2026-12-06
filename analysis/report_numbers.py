"""Recompute every number reported in the paper from saved run outputs. CPU only, no model calls.

    python analysis/report_numbers.py                 # uses ./results (see scripts/download_results.sh)
    python analysis/report_numbers.py --results DIR   # other results folder

Writes analysis/report_numbers.md (tables) and analysis/report_numbers.json (all values).

Expected layout:
    results/data/<dataset>/items.jsonl
    results/<dataset>/<run>/<stage>.jsonl        (stage = r0_*, r1_*, plan, aggregate, tools_*, ...)
"""
import argparse
import json
import os
import statistics as st
import sys
from collections import Counter, defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "dart_staged"))
from common import load_stage, majority, norm_answer, parse_qa  # noqa: E402
import evaluate as E  # noqa: E402

AGENTS = ("ovis", "minicpm", "qwenvl")
RUNS = {"aokvqa": ["full", "full_q", "full_g"], "cvbench": ["fullg"]}
RUN_LABEL = {"full": "paper prompts as printed (original grounder)",
             "full_q": "+ question restored in discussion",
             "full_g": "+ grounder query fixed (main configuration)",
             "fullg": "main configuration"}
PAPER_AOKVQA = {"single qwenvl (r0)": 61.3, "single minicpm (r0)": 55.7, "single ovis (r0)": 61.0,
                "r1 majority vote": 67.9, "DART (aggregator)": 68.9}     # paper Tables 1, 7, 9
PAPER_AGENT_R1 = {"qwenvl": 68.6, "minicpm": 66.8, "ovis": 69.2}       # paper Table 7, round 1

OUT, MD = {}, []


def md(line=""):
    MD.append(line)
    print(line)


def table(header, rows):
    md("| " + " | ".join(header) + " |")
    md("|" + "|".join("---" for _ in header) + "|")
    for r in rows:
        md("| " + " | ".join(f"{x:.1f}" if isinstance(x, float) else str(x) for x in r) + " |")
    md()


class Run:
    def __init__(self, root, dataset, run):
        self.ds, self.run = dataset, run
        self.res = os.path.join(root, dataset, run)
        with open(os.path.join(root, "data", dataset, "items.jsonl")) as f:
            self.items = {r["qid"]: r for r in map(json.loads, f)}
        self.st = {s: load_stage(self.res, s) for s in
                   ["plan", "aggregate", "tools_light"] + [f"{x}_{a}" for x in ("r0", "r1") for a in AGENTS]}
        self.qids = [q for q in self.st["aggregate"]]

    def ans(self, stage, q):
        p = parse_qa((self.st[stage].get(q) or {}).get("raw"))
        return p["answer"] if p else None

    def maj(self, rnd, q):
        return majority(self.items[q], [parse_qa((self.st[f"{rnd}_{a}"].get(q) or {}).get("raw")) for a in AGENTS])

    def final(self, q):
        return self.st["aggregate"][q]["final"]

    def score(self, q, pred):
        return E.score(self.items[q], pred)

    def experts(self, q):
        return (self.st["plan"].get(q) or {}).get("experts", [])


def mean(xs):
    return 100 * st.mean(xs) if xs else float("nan")


def subset_table(R, by_task=False):
    """Round-0 majority -> round-1 majority -> DART on agreed/no-tool vs tool items, per tool."""
    rows = defaultdict(list)
    for q in R.qids:
        ex = R.experts(q)
        r = (R.score(q, R.maj("r0", q)), R.score(q, R.maj("r1", q)), R.score(q, R.final(q)))
        key = "tools" if ex else "no tools (agents agreed)"
        rows[key].append(r)
        pre = f"{R.items[q]['meta']['task']} | " if by_task else ""
        if by_task:
            rows[pre + key].append(r)
        for e in set(ex):
            rows[f"{pre}tool: {e}"].append(r)
    out = []
    for k in sorted(rows, key=lambda k: (("|" in k) or k.startswith("tool:"), k)):
        v = rows[k]
        out.append([k, len(v)] + [mean([x[i] for x in v]) for i in range(3)] +
                   [sum(x[0] > 0 and x[2] == 0 for x in v), sum(x[0] == 0 and x[2] > 0 for x in v)])
    return out


def lenient(pred, gts):
    p = f" {E.vqa_norm(pred)} " if pred else ""
    return float(bool(p.strip()) and any(f" {E.vqa_norm(g)} " in p or p.strip() in f" {E.vqa_norm(g)} "
                                         for g in gts if E.vqa_norm(g)))


def drift_type(a0, a1):
    n0, n1 = E.vqa_norm(a0 or ""), E.vqa_norm(a1 or "")
    if not n0 or not n1:
        return "unparsed"
    if n0 == n1:
        return "same"
    w0, w1 = n0.split(), n1.split()
    if len(w1) > len(w0) and (f" {n0} " in f" {n1} " or n1.startswith(n0)):
        return "more specific"
    if len(w0) > len(w1) and (f" {n1} " in f" {n0} " or n0.startswith(n1)):
        return "less specific"
    return "different"


def binom_greater(k, n, p):
    try:
        from scipy.stats import binomtest
        return binomtest(k, n, p, alternative="greater").pvalue
    except ImportError:
        return float("nan")


# ----------------------------------------------------------------------------------
def aokvqa(root):
    md("# A-OKVQA (direct answer, val)\n")
    runs = {r: Run(root, "aokvqa", r) for r in RUNS["aokvqa"] if os.path.isdir(os.path.join(root, "aokvqa", r))}
    for name, R in runs.items():
        rep = E.main(os.path.join(root, "data"), "aokvqa", R.res)
        OUT[f"aokvqa/{name}"] = rep
        md(f"## Run `{name}`: {RUN_LABEL[name]} (n = {rep['n']})\n")
        rows = [[k, v["acc"], v["acc_exact_match"], PAPER_AOKVQA.get(k, "")] for k, v in rep["systems"].items()]
        table(["system", "VQA acc", "exact match", "paper"], rows)

        # per-agent before/after discussion (Fig. 2)
        pa = []
        for a in AGENTS:
            acc = [mean([E.vqa_acc(R.ans(f"{x}_{a}", q), R.items[q]["gt"]) for q in R.qids]) for x in ("r0", "r1")]
            pa.append([a, acc[0], acc[1], acc[1] - acc[0], PAPER_AGENT_R1[a]])
        md("Per-agent accuracy before/after discussion:\n")
        table(["agent", "round 0", "round 1", "change", "paper round 1"], pa)
        OUT[f"aokvqa/{name}/per_agent"] = pa

        md("Subset breakdown (Fig. 3):\n")
        sub = subset_table(R)
        table(["subset", "n", "r0 maj", "r1 maj", "DART", "right→wrong", "wrong→right"], sub)
        OUT[f"aokvqa/{name}/subsets"] = sub

        len_rows = []
        for lab, f in [("r0 majority", lambda q: R.maj("r0", q)), ("r1 majority", lambda q: R.maj("r1", q)),
                       ("DART", R.final)]:
            len_rows.append([lab, mean([E.vqa_acc(f(q), R.items[q]["gt"]) for q in R.qids]),
                             mean([lenient(f(q), R.items[q]["gt"]) for q in R.qids])])
        md("Official vs lenient (contains an annotator answer; diagnostic) (Fig. 5):\n")
        table(["system", "official", "lenient"], len_rows)
        OUT[f"aokvqa/{name}/lenient"] = len_rows

        g = [str(r["results"]["grounder"]) for r in R.st["tools_light"].values() if "grounder" in r["results"]]
        if g:
            empty = sum("found nothing" in x for x in g)
            md(f"Grounder calls: {len(g)}; 'found nothing': {empty} ({100 * empty / len(g):.0f}%)\n")
            OUT[f"aokvqa/{name}/grounder_empty_pct"] = 100 * empty / len(g)

    if "full_g" in runs:   # RQ1a drift on the main configuration (Fig. 13)
        R = runs["full_g"]
        TYPES = ["same", "more specific", "less specific", "different"]
        groups = defaultdict(list)
        examples = []
        for q in R.qids:
            ex = R.experts(q)
            keys = ["no tools (agents agreed)" if not ex else "tools used"] + [f"tool: {e}" for e in set(ex)]
            for a in AGENTS:
                a0, a1 = R.ans(f"r0_{a}", q), R.ans(f"r1_{a}", q)
                t = drift_type(a0, a1)
                if t == "unparsed":
                    continue
                row = (t, E.vqa_acc(a0, R.items[q]["gt"]) > 0, E.vqa_acc(a1, R.items[q]["gt"]) > 0)
                for k in keys:
                    groups[k].append(row)
                if t == "more specific" and row[1] and not row[2] and len(examples) < 12:
                    examples.append(f"{R.items[q]['question']} | {a0} → {a1} | gt: {R.items[q]['gt'][:3]}")
        md("## RQ1a: answer drift, round 0 → round 1 (`full_g`, one row per agent answer)\n")
        rows = []
        for k in sorted(groups, key=lambda k: (k.startswith("tool:"), k)):
            v = groups[k]
            spec = [r for r in v if r[0] == "more specific"]
            rows.append([k, len(v)] + [100 * sum(r[0] == t for r in v) / len(v) for t in TYPES] +
                        [f"{sum(r[1] and not r[2] for r in spec)}/{len(spec)}"])
        table(["subset", "n"] + TYPES + ["more specific: right→wrong"], rows)
        md("Examples (right in round 0, more specific and scored wrong in round 1):\n")
        for e in examples:
            md(f"- {e}")
        md()
        OUT["aokvqa/full_g/drift"] = rows


def cvbench(root):
    if not os.path.isdir(os.path.join(root, "cvbench", "fullg")):
        return
    md("# CV-Bench (test, 2,638)\n")
    R = Run(root, "cvbench", "fullg")
    rep = E.main(os.path.join(root, "data"), "cvbench", R.res)
    OUT["cvbench/fullg"] = rep
    md(f"## Run `fullg`: {RUN_LABEL['fullg']} (n = {rep['n']})\n")
    keys = list(next(iter(rep["systems"].values())).keys())
    table(["system"] + keys, [[k] + [v[c] for c in keys] for k, v in rep["systems"].items()])
    md("Tool routing by task:\n")
    table(["task", "tools called"], [[t, json.dumps(c)] for t, c in rep["diagnostics"]["tools_by_task"].items()])

    md("Subset breakdown by task and tool (Figs. 8, 9):\n")
    sub = subset_table(R, by_task=True)
    table(["subset", "n", "r0 maj", "r1 maj", "DART", "right→wrong", "wrong→right"], sub)
    OUT["cvbench/fullg/subsets"] = sub

    # RQ1b: unanimous-but-wrong items (Figs. 11, 14)
    wrong, allu = defaultdict(list), defaultdict(list)
    for q, p in R.st["plan"].items():
        if not p.get("unanimous"):
            continue
        it, pred = R.items[q], R.maj("r0", q)
        allu[it["meta"]["task"]].append((it, pred))
        if not E.score(it, pred):
            wrong[it["meta"]["task"]].append((it, pred))
    md("## RQ1b: items where all three agents agreed on a wrong answer\n")
    rows = []
    for t in sorted(allu):
        w = wrong[t]
        chosen = Counter(p for _, p in w)
        base = Counter(it["gt"] for it, _ in allu[t])
        top, k = chosen.most_common(1)[0] if chosen else ("-", 0)
        p0 = base[top] / len(allu[t]) if allu[t] else float("nan")
        pv = binom_greater(k, len(w), p0) if w and len(allu[t][0][0]["choices"]) == 2 else float("nan")
        rows.append([t, len(w), len(allu[t]), 100 * len(w) / len(allu[t]), top,
                     100 * k / max(len(w), 1), 100 * p0, f"{pv:.2g}"])
    table(["task", "unanimous wrong", "unanimous", "% wrong", "most-chosen wrong option",
           "% of wrong", "option base rate %", "binomial p (2-choice tasks)"], rows)
    OUT["cvbench/fullg/unanimous_wrong"] = rows
    diffs = []
    for it, pred in wrong.get("Count", []):
        try:
            i, g = "ABCDEF".index(pred[1]), "ABCDEF".index(it["gt"][1])
            diffs.append(float(it["choices"][i]) - float(it["choices"][g]))
        except (TypeError, ValueError, IndexError):
            pass
    if diffs:
        under, over = sum(x < 0 for x in diffs), sum(x > 0 for x in diffs)
        pv = binom_greater(under, under + over, 0.5)
        md(f"Count, unanimous wrong: undercount {under}, overcount {over} "
           f"({100 * under / len(diffs):.0f}% undercount, binomial p = {pv:.2g}), median error {st.median(diffs):+.0f}\n")
        OUT["cvbench/fullg/count_direction"] = {"under": under, "over": over, "p": pv}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=os.path.join(HERE, "..", "results"))
    a = ap.parse_args()
    aokvqa(a.results)
    cvbench(a.results)
    with open(os.path.join(HERE, "report_numbers.md"), "w") as f:
        f.write("\n".join(MD) + "\n")
    with open(os.path.join(HERE, "report_numbers.json"), "w") as f:
        json.dump(OUT, f, indent=1, default=str)
    print("\nwrote analysis/report_numbers.md and analysis/report_numbers.json")


if __name__ == "__main__":
    main()
