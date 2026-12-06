"""Parsing, grouping, answer normalisation and resumable JSONL I/O."""
import json
import os
import re
from collections import OrderedDict

import json_repair

# --- parsing (regex copied from dart.py; confidence made optional because the
# code's own no-tool debate prompt never asks for one) --------------------------
FIELD_PATTERN = re.compile(
    r"(Answer|Reasoning|Confidence):\s*(.*?)"
    r"(?=\n(?:Answer|Reasoning|Confidence):|\Z)",
    re.DOTALL | re.IGNORECASE,
)


def parse_qa(text):
    """Return dict(answer, reasoning, confidence[, fallback]) or None if unparseable.
    [C] regex first. [R] markdown bold stripped first (e.g. '**Answer**:'), and if no
    Answer field exists, a short final line (<= 6 words) is taken as the answer and
    flagged fallback=True. Otherwise None (agent excluded, as in [C])."""
    text = (text or "").replace("**", "").replace("__", "")
    data = {}
    for name, value in FIELD_PATTERN.findall(text):
        data.setdefault(name.lower(), value.strip())
    if "answer" not in data or "reasoning" not in data:
        lines = [l.strip() for l in text.strip().splitlines() if l.strip()]
        if not lines:
            return None
        last = re.sub(r"^(final\s+)?answer\s*(is)?\s*[:\-]?\s*", "", lines[-1], flags=re.I).strip(" .")
        if last and len(last.split()) <= 6:
            return {"answer": last, "reasoning": text.strip(), "confidence": None, "fallback": True}
        return None
    conf = None
    if "confidence" in data:
        m = re.search(r"[-+]?\d*\.?\d+", data["confidence"])
        conf = float(m.group()) if m else None
    return {"answer": data["answer"], "reasoning": data["reasoning"], "confidence": conf}


def parse_json(text):
    try:
        out = json_repair.loads(text or "")
    except Exception:
        return {}
    return out if isinstance(out, dict) else {}


def parse_alignment(text):
    """Aligner returns JSON with 'alignment' 0/1. Returns int or None."""
    v = parse_json(text).get("alignment")
    try:
        v = int(float(str(v).strip()))
    except (TypeError, ValueError):
        m = re.search(r'"?alignment"?\s*:\s*"?([01])', text or "")
        return int(m.group(1)) if m else None
    return v if v in (0, 1) else None


# --- answer normalisation used for grouping agents (agreement detection) -------
LETTER_RE = re.compile(r"^\W*(?:option\s*)?\(?([A-Fa-f])\)?(?=\W|$)", re.I)
PAREN_RE = re.compile(r"\(([A-F])\)")
KEYWORD_RE = re.compile(r"(?i:answer|option)(?:\s+is)?:?\s*\(?([A-F])\b")


def norm_cvbench(answer, choices):
    a = (answer or "").strip()
    m = LETTER_RE.match(a)
    if m:
        return f"({m.group(1).upper()})"
    for rx in (PAREN_RE, KEYWORD_RE):     # "the answer is (B)", "answer is B"
        hits = set(rx.findall(a))
        if len(hits) == 1:
            return f"({hits.pop()})"
    low = a.lower().strip(" .")
    for i, c in enumerate(choices):
        if low == str(c).lower().strip(" ."):
            return f"({'ABCDEF'[i]})"
    return low  # unparseable; kept as-is so it still groups / scores as wrong


def norm_answer(item, answer):
    if item["dataset"] == "cvbench":
        return norm_cvbench(answer, item["choices"])
    return (answer or "").strip().lower()   # [C] answer.lower()


# --- grouping (replicates the code's agent_solutions strings) ------------------
def group_answers(item, agent_outputs, with_scores):
    """agent_outputs: {agent: parsed dict or None}; scores optional per agent.
    Returns (OrderedDict answer->[entries], solutions_text)."""
    groups = {}
    for agent, p in agent_outputs.items():
        if not p:
            continue
        groups.setdefault(norm_answer(item, p["answer"]), []).append(p)
    groups = OrderedDict(sorted(groups.items(), key=lambda x: len(x[1])))  # [C] minority first
    text = ""
    for ans, entries in groups.items():
        header = f"There are {len(entries)} agents that think the answer is {ans}.\n"
        text += header.replace("are 1 agents that think", "is 1 agent that thinks")
        for e in entries:
            if with_scores:
                conf = e.get("confidence")
                conf = 0.0 if conf is None else conf
                al = e.get("expert_alignment")
                al = 0.0 if al is None else al
                text += (f"One agent solution: {ans} - {e['reasoning']} "
                         f"(confidence: {conf:.3f}, expert_agreement: {al:.3f})\n")
            else:
                text += f"One agent solution: {ans} - {e['reasoning']}\n"
        text += "\n"
    return groups, text.strip()


def majority(item, parsed_list):
    """Majority vote over parsed outputs; ties -> first agent in order."""
    counts = OrderedDict()
    for p in parsed_list:
        if p:
            a = norm_answer(item, p["answer"])
            counts[a] = counts.get(a, 0) + 1
    if not counts:
        return None
    return max(counts.items(), key=lambda kv: kv[1])[0]


# --- resumable stage storage ----------------------------------------------------
class StageStore:
    """One JSONL per stage: {qid: record}. Appends as it goes, so a crash or
    preemption only loses the in-flight batch."""

    def __init__(self, root, stage):
        self.path = os.path.join(root, f"{stage}.jsonl")
        os.makedirs(root, exist_ok=True)
        self.data = {}
        if os.path.exists(self.path):
            with open(self.path) as f:
                for line in f:
                    line = line.strip()
                    if line:
                        r = json.loads(line)
                        self.data[r["qid"]] = r

    def done(self, qid):
        return qid in self.data

    on_write = None   # e.g. Modal volume.commit, so preemption loses at most one chunk

    def add_many(self, records):
        if not records:
            return
        with open(self.path, "a") as f:
            for r in records:
                self.data[r["qid"]] = r
                f.write(json.dumps(r) + "\n")
        if StageStore.on_write:
            StageStore.on_write()

    def get(self, qid):
        return self.data.get(qid)


def load_stage(root, stage):
    return StageStore(root, stage).data
