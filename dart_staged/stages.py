"""DART as independent stages. Each stage loads ONE model, runs it over every item
that needs it, and appends results to <results>/<stage>.jsonl.

Run order:
  r0_ovis, r0_minicpm, r0_qwenvl      initial answers           (3 VLMs)
  plan                                disagreement -> tools      (Qwen2.5-7B)
  tools_light, tools_internvl, tools_ocr                         (experts)
  align0                              agreement scores S on r0   (Qwen2.5-7B)
  r1_ovis, r1_minicpm, r1_qwenvl      discussion round           (3 VLMs)
  align1                              recomputed scores S_F      (Qwen2.5-7B)
  aggregate                           final answer               (Ovis2)

A "runner" is any object with
  generate(requests, temperature, max_tokens, repetition_penalty=None) -> list[str]
where each request is {"image": path|None, "text": str, "system": str|None}.
"""
import logging

import config as C
import prompts as P
from common import (StageStore, group_answers, load_stage, majority, norm_answer,
                    parse_alignment, parse_json, parse_qa)

log = logging.getLogger("dart")
CHUNK = 128   # requests per generate() call; also the save granularity

STAGES = C.STAGES


def stage_model(stage):
    """Which model config a stage needs (None = light tools, handled separately)."""
    if stage.startswith(("r0_", "r1_")):
        return C.AGENTS[stage[3:]]
    if stage in ("plan", "align0", "align1"):
        return C.PLANNER
    if stage == "tools_internvl":
        return C.INTERNVL
    if stage == "tools_ocr":
        return C.OCR
    if stage == "aggregate":
        return C.AGENTS[C.AGGREGATOR]
    return None


# ---------------------------------------------------------------- helpers ---
def vqa_prompt(item):
    return P.VQA_PROMPT.format(item["question"], item["answer_form"])


def _round_parsed(res, rnd, qid):
    # re-parse from raw so parser fixes apply without re-running models
    return {a: parse_qa((load_stage_cached(res, f"{rnd}_{a}").get(qid) or {}).get("raw"))
            for a in C.AGENT_ORDER}


_CACHE = {}


def load_stage_cached(res, stage):
    key = (res, stage)
    if key not in _CACHE:
        _CACHE[key] = load_stage(res, stage)
    return _CACHE[key]


def tool_results(res, qid):
    """Merged {expert_name: output} in the planner's order."""
    if C.NO_TOOLS:          # ablation: debate without tools
        return {}
    plan = load_stage_cached(res, "plan").get(qid)
    if not plan or not plan["experts"]:
        return {}
    merged = {}
    for st in ("tools_light", "tools_internvl", "tools_ocr"):
        r = load_stage_cached(res, st).get(qid)
        if r:
            merged.update(r["results"])
    return {e: merged[e] for e in plan["experts"] if e in merged}


def expert_text(results):
    return "".join(f"{k}: {v}\n" for k, v in results.items())   # [C]


def _with_scores(parsed, scores):
    out = {}
    for a, p in parsed.items():
        if p:
            p = dict(p)
            p["expert_alignment"] = (scores or {}).get(a)
        out[a] = p
    return out


def _batched(runner, reqs, keys, store, build_record, **gen):
    for i in range(0, len(reqs), CHUNK):
        outs = runner.generate(reqs[i:i + CHUNK], **gen)
        store.add_many([build_record(k, o) for k, o in zip(keys[i:i + CHUNK], outs)])
        log.info("%s: %d/%d", store.path, min(i + CHUNK, len(reqs)), len(reqs))


# ----------------------------------------------------------------- stages ---
def run_stage(stage, items, res, runner):
    _CACHE.clear()
    store = StageStore(res, stage)
    todo = [it for it in items if not store.done(it["qid"])]
    log.info("stage %s: %d items to do (%d already done)", stage, len(todo),
             len(items) - len(todo))
    if not todo:
        return
    cfg = stage_model(stage)
    gen = {}
    if cfg:
        gen = dict(temperature=cfg["temperature"], max_tokens=C.MAX_TOKENS,
                   repetition_penalty=cfg.get("repetition_penalty"))
    fn = {"plan": _plan, "tools_light": _tools_light, "tools_internvl": _tools_internvl,
          "tools_ocr": _tools_ocr, "align0": _align, "align1": _align,
          "aggregate": _aggregate}
    if stage.startswith("r0_"):
        return _r0(stage, todo, res, runner, store, gen)
    if stage.startswith("r1_"):
        return _r1(stage, todo, res, runner, store, gen)
    return fn[stage](stage, todo, res, runner, store, gen)


def _r0(stage, items, res, runner, store, gen):
    reqs = [{"image": it["image"], "text": vqa_prompt(it), "system": None} for it in items]
    _batched(runner, reqs, [it["qid"] for it in items], store,
             lambda q, o: {"qid": q, "raw": o, "parsed": parse_qa(o)}, **gen)


def _plan(stage, items, res, runner, store, gen):
    gen["max_tokens"] = C.PLANNER_MAX_TOKENS
    reqs, keys, meta, skipped = [], [], {}, []
    for it in items:
        parsed = _round_parsed(res, "r0", it["qid"])
        groups, sols = group_answers(it, parsed, with_scores=False)
        meta[it["qid"]] = {"n_groups": len(groups),
                           "unanimous": len(groups) == 1 and all(parsed.values())}
        if not needs_planner(it, res):
            # [R] disagreement gate: paper recruits tools "based only on the points which
            # the VLMs disagree on"; its prompt has no no-disagreement case. If the parsed
            # agents all give the same answer, no planner call and no tools.
            skipped.append({"qid": it["qid"], "raw": None, "experts": [], "unknown_experts": [],
                            "inputs": {}, "skipped_no_disagreement": True, **meta[it["qid"]]})
            continue
        reqs.append({"image": None, "system": P.PLANNER_SYSTEM,
                     "text": P.PAPER_PLANNING_PROMPT.replace("<<INITIAL_PROMPT>>", vqa_prompt(it))
                                                   .replace("<<GROUPED_SOLUTIONS>>", sols)
                                                   .replace("<<QUESTION>>", it["question"])})  # [P] App. E
        meta[it["qid"]]["prompt"] = reqs[-1]["text"]
        meta[it["qid"]]["planner_model"] = C.PLANNER["model"]
        keys.append(it["qid"])

    def rec(q, o):
        js = parse_json(o)
        experts = js.get("experts") or []
        experts = [e for e in experts if isinstance(e, str)]
        known = C.LIGHT_TOOLS | set(C.INTERNVL_TOOLS) | C.OCR_TOOLS
        inputs = js.get("inputs") if isinstance(js.get("inputs"), dict) else {}
        return {"qid": q, "raw": o, "skipped_no_disagreement": False,
                "experts": [e for e in experts if e in known],
                "unknown_experts": [e for e in experts if e not in known],
                "inputs": inputs, **meta[q]}
    store.add_many(skipped)
    if reqs:
        _batched(runner, reqs, keys, store, rec, **gen)


def needs_planner(it, res):
    """True if the parsed round-0 answers contain more than one answer group."""
    if C.FORCE_PLANNER:     # ablation: bypass the disagreement gate
        return True
    groups, _ = group_answers(it, _round_parsed(res, "r0", it["qid"]), with_scores=False)
    return len(groups) > 1


def _requests_for(res, items, names):
    """Yield (item, expert_name, inputs) for every recruited expert in `names`."""
    plan = load_stage_cached(res, "plan")
    for it in items:
        p = plan.get(it["qid"])
        if not p:
            continue
        for e in p["experts"]:
            if e in names:
                inp = p["inputs"].get(e) if isinstance(p["inputs"].get(e), dict) else {}
                yield it, e, inp


def _qd_prompt(it, inp):
    # [C] prompt used for captioning/reasoning/attribute; [R] reused for spatial
    return f"Question: {it['question']}\nDisagreement: {inp.get('disagreement', '')}"


def _collect(store, triples, outs):
    by_q = {}
    for (it, e, _), o in zip(triples, outs):
        by_q.setdefault(it["qid"], {})[e] = o
    store.add_many([{"qid": q, "results": r} for q, r in by_q.items()])


def _tools_internvl(stage, items, res, runner, store, gen):
    triples = list(_requests_for(res, items, set(C.INTERNVL_TOOLS)))
    reqs = [{"image": it["image"], "system": None,
             "text": f"Here is the provided question: {_qd_prompt(it, inp)}\n\n"
                     f"{P.VLM_TYPES[C.INTERNVL_TOOLS[e]]}"}    # [C] modules/vlm.py
            for it, e, inp in triples]
    outs = []
    for i in range(0, len(reqs), CHUNK):
        outs += runner.generate(reqs[i:i + CHUNK], **gen)
    _collect(store, triples, outs)


def _tools_ocr(stage, items, res, runner, store, gen):
    triples = list(_requests_for(res, items, C.OCR_TOOLS))
    reqs = [{"image": it["image"], "text": C.OCR_PROMPT, "system": None}
            for it, _, _ in triples]
    outs = []
    for i in range(0, len(reqs), CHUNK):
        outs += runner.generate(reqs[i:i + CHUNK], **gen)
    _collect(store, triples, outs)


def _tools_light(stage, items, res, runner, store, gen):
    """runner here is a LightTools instance (tools_light.py), not an LLM."""
    triples = list(_requests_for(res, items, C.LIGHT_TOOLS))
    outs = []
    for it, e, inp in triples:
        try:
            if e == "detector":
                outs.append(str(runner.detector(it["image"])))
            elif e == "grounder":
                args = inp.get("arguments") or []
                # [C] joined args with spaces; [R] pass the list so each object is its own phrase
                text = [str(a) for a in args] if args else it["question"]
                outs.append(runner.grounder(it["image"], text))
            else:
                outs.append(runner.spatial(it["image"], _qd_prompt(it, inp)))
        except Exception as ex:  # [C] records tool errors as text, keeps going
            outs.append(f"Error executing expert '{e}': {ex}")
    _collect(store, triples, outs)


def _align(stage, items, res, runner, store, gen):
    rnd = "r0" if stage == "align0" else "r1"
    gen["max_tokens"] = C.PLANNER_MAX_TOKENS
    plan = load_stage_cached(res, "plan")
    reqs, keys = [], []
    empty = []
    for it in items:
        tools = tool_results(res, it["qid"])
        parsed = _round_parsed(res, rnd, it["qid"])
        if not tools:
            empty.append({"qid": it["qid"], "scores": {}, "raw": {}})
            continue
        inputs = plan[it["qid"]]["inputs"]
        for a, p in parsed.items():
            if not p:
                continue
            for e, out in tools.items():
                inp = inputs.get(e) if isinstance(inputs.get(e), dict) else {}
                reqs.append({"image": None, "system": P.PLANNER_SYSTEM,
                             "text": P.ALIGNER_PROMPT.format(
                                 disagreement=inp.get("disagreement", ""),
                                 expert_output=out,
                                 agent_output=p["reasoning"])})   # [C] reasoning only
                keys.append((it["qid"], a, e))
    store.add_many(empty)
    outs = []
    for i in range(0, len(reqs), CHUNK):
        outs += runner.generate(reqs[i:i + CHUNK], **gen)
    per_q = {}
    for (q, a, e), o in zip(keys, outs):
        d = per_q.setdefault(q, {"raw": {}, "bits": {}})
        d["raw"][f"{a}|{e}"] = o
        d["bits"].setdefault(a, []).append(parse_alignment(o))
    recs = []
    for q, d in per_q.items():
        scores = {}
        for a, bits in d["bits"].items():
            valid = [b for b in bits if b is not None]
            # [P] S_i = mean over tools of binary s_ij; unparseable bits dropped [R]
            scores[a] = round(sum(valid) / len(valid), 2) if valid else None
        recs.append({"qid": q, "scores": scores, "raw": d["raw"],
                     "n_unparsed": sum(b is None for v in d["bits"].values() for b in v)})
    store.add_many(recs)


def _r1(stage, items, res, runner, store, gen):
    """[P] App. E discussion prompt. Like the paper (and code), it does not restate
    the question; the agent sees the image plus this prompt. With no tools recruited
    the paper gives no separate prompt [R]: same prompt, tool section = "None"."""
    align0 = load_stage_cached(res, "align0")
    reqs = []
    for it in items:
        tools = tool_results(res, it["qid"])
        parsed = _round_parsed(res, "r0", it["qid"])
        scores = (align0.get(it["qid"]) or {}).get("scores", {}) if tools else {}
        _, sols = group_answers(it, _with_scores(parsed, scores), with_scores=bool(tools))
        text = (P.PAPER_DISCUSSION_PROMPT.replace("<<GROUPED_SOLUTIONS>>", sols)
                .replace("<<TOOL_OUTPUTS>>", expert_text(tools).strip() or "None"))
        if C.DISCUSSION_WITH_QUESTION:   # ablation, see config.py
            text = f"Here was the initial prompt: {vqa_prompt(it)}\n\n{text}"
        reqs.append({"image": it["image"], "text": text, "system": None})
    _batched(runner, reqs, [it["qid"] for it in items], store,
             lambda q, o: {"qid": q, "raw": o, "parsed": parse_qa(o)}, **gen)


def _aggregate(stage, items, res, runner, store, gen):
    align1 = load_stage_cached(res, "align1")
    reqs, fallback = [], {}
    for it in items:
        tools = tool_results(res, it["qid"])
        parsed = _round_parsed(res, "r1", it["qid"])
        scores = (align1.get(it["qid"]) or {}).get("scores", {})
        # [P] aggregator sees post-discussion groups G_F, tool outputs, scores S_F
        _, sols = group_answers(it, _with_scores(parsed, scores), with_scores=bool(tools))
        reqs.append({"image": it["image"], "system": None,
                     "text": P.AGGREGATOR_PROMPT.format(it["question"], sols,
                                                        expert_text(tools) or "None")})
        fallback[it["qid"]] = majority(it, list(parsed.values()))
    by_qid = {it["qid"]: it for it in items}

    def rec(q, o):
        p = parse_qa(o)
        ans = norm_answer(by_qid[q], p["answer"]) if p else fallback[q]
        return {"qid": q, "raw": o, "parsed": p, "final": ans, "used_fallback": p is None}
    _batched(runner, reqs, [it["qid"] for it in items], store, rec, **gen)


def pending_calls(stage, items, res):
    """Number of model calls a stage would make (0 -> don't load the model)."""
    _CACHE.clear()
    store = StageStore(res, stage)
    todo = [it for it in items if not store.done(it["qid"])]
    if stage == "plan":
        return sum(needs_planner(it, res) for it in todo)
    if stage.startswith(("r0_", "r1_")) or stage == "aggregate":
        return len(todo)
    if stage == "tools_light":
        return sum(1 for _ in _requests_for(res, todo, C.LIGHT_TOOLS))
    if stage == "tools_internvl":
        return sum(1 for _ in _requests_for(res, todo, set(C.INTERNVL_TOOLS)))
    if stage == "tools_ocr":
        return sum(1 for _ in _requests_for(res, todo, C.OCR_TOOLS))
    if stage in ("align0", "align1"):
        return sum(1 for it in todo if tool_results(res, it["qid"]))
    raise ValueError(stage)


def filter_items(items, rule, results_root):
    """Restrict a run to a subset defined by another run's outputs.
    rule = "tools:<run>"            items where <run>'s planner recruited tools
         | "unanimous_wrong:<run>"  items where <run>'s agents agreed in round 0 and were wrong
    """
    from evaluate import score
    kind, src = rule.split(":", 1)
    res = f"{results_root}/{src}"
    plan = load_stage(res, "plan")
    keep = set()
    for it in items:
        p = plan.get(it["qid"])
        if not p:
            continue
        if kind == "tools" and p.get("experts"):
            keep.add(it["qid"])
        elif kind == "unanimous_wrong" and p.get("unanimous"):
            ans = majority(it, list(_round_parsed(res, "r0", it["qid"]).values()))
            if score(it, ans) == 0:
                keep.add(it["qid"])
        elif kind not in ("tools", "unanimous_wrong"):
            raise ValueError(rule)
    return [it for it in items if it["qid"] in keep]
