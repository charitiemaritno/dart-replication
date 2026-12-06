"""Modal app: each DART stage runs in its own GPU container with ONE model loaded.
Run from this folder (dart_staged/). See the repository README for the full sequence.

  modal run modal_app.py --models --prepare-data --dataset cvbench --stages none   # one-time, CPU
  modal run modal_app.py --prepare-data --dataset aokvqa --stages none             # one-time, CPU
  modal run modal_app.py --dataset cvbench --run pilot --limit 20                  # ~$1 smoke test
  modal run --detach modal_app.py --dataset aokvqa --run full_g --limit 0          # full run

Flags: --run NAME (output folder; reruns resume) --limit N (0 = all) --stages a,b,...
       --copy-from RUN --copy-stages a,b  --redo a,b  --planner HF_ID
       --discussion-with-question --no-tools --force-planner --subset tools:RUN|unanimous_wrong:RUN
       --legacy-grounder (reproduces run `full`)
"""
import json
import sys
import time
from pathlib import Path

import modal

sys.path.insert(0, "/root/app")   # inside containers; harmless locally
import config as C  # noqa: E402

GPU = "L40S"          # 48 GB: fits every 7-8B model in bf16, one at a time
TOOLS_GPU = "L4"      # YOLO + GroundingDINO + SpaceLLaVA q4 are small
HERE = Path(__file__).parent

app = modal.App("dart-staged")
vol = modal.Volume.from_name("dart-vol", create_if_missing=True)
IGNORE = ["*.ipynb", "__pycache__", "results*", "*.zip", "mock_*"]

vllm_image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("vllm[audio]==0.9.2", "transformers==4.52.4", "json_repair", "datasets", "timm", "einops",
                 "sentencepiece", "hf_transfer")
    .env({"HF_HOME": "/vol/hf", "HF_HUB_ENABLE_HF_TRANSFER": "1"})
    .add_local_dir(HERE, "/root/app", ignore=IGNORE)
)

tools_image = (
    modal.Image.from_registry("nvidia/cuda:12.4.1-runtime-ubuntu22.04", add_python="3.11")
    .apt_install("libgl1", "libglib2.0-0")
    .pip_install("torch==2.6.0", "torchvision", "transformers==4.50.0", "ultralytics",
                 "json_repair", "pillow", "huggingface_hub", "hf_transfer")
    # prebuilt CUDA wheel; if this index lacks a wheel, see README "Troubleshooting"
    .pip_install("llama-cpp-python==0.3.4",
                 extra_index_url="https://abetlen.github.io/llama-cpp-python/whl/cu124")
    .env({"HF_HOME": "/vol/hf", "HF_HUB_ENABLE_HF_TRANSFER": "1"})
    .add_local_dir(HERE, "/root/app", ignore=IGNORE)
)

VOLS = {"/vol": vol}
DATA = "/vol/data"


def _setup():
    import logging
    sys.path.insert(0, "/root/app")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    vol.reload()
    from common import StageStore
    StageStore.on_write = vol.commit


def _res(dataset, run):
    return f"/vol/results/{dataset}/{run}"


def _log_cost(dataset, run, stage, gpu, secs, calls):
    usd = secs / 3600 * C.GPU_RATE[gpu]
    rec = {"stage": stage, "gpu": gpu, "seconds": round(secs), "model_calls": calls,
           "est_usd": round(usd, 3)}
    Path(_res(dataset, run), "cost").mkdir(parents=True, exist_ok=True)
    with open(f"{_res(dataset, run)}/cost/{stage}.jsonl", "a") as f:
        f.write(json.dumps(rec) + "\n")
    vol.commit()
    return rec


@app.function(image=vllm_image, volumes=VOLS, timeout=2 * 3600, cpu=4)
def prepare(dataset: str):
    _setup()
    import data
    n = data.prepare_aokvqa(DATA) if dataset == "aokvqa" else data.prepare_cvbench(DATA)
    vol.commit()
    return n


def _apply_opts(opts):
    """Per-run switches (planner model, ablations) set inside each container."""
    opts = opts or {}
    if opts.get("planner"):
        C.PLANNER["model"] = opts["planner"]
    C.DISCUSSION_WITH_QUESTION = bool(opts.get("discussion_q"))
    C.NO_TOOLS = bool(opts.get("no_tools"))
    C.FORCE_PLANNER = bool(opts.get("force_planner"))
    C.LEGACY_GROUNDER = bool(opts.get("legacy_grounder"))
    return opts


def _items(dataset, limit, opts):
    import data
    import stages
    items = data.load_items(DATA, dataset, limit)
    if opts.get("subset"):
        items = stages.filter_items(items, opts["subset"], f"/vol/results/{dataset}")
    return items


def _run(stage, dataset, run, limit, gpu, make_runner, opts):
    t0 = time.time()
    _setup()
    opts = _apply_opts(opts)
    import stages
    items = _items(dataset, limit, opts)
    res = _res(dataset, run)
    calls = stages.pending_calls(stage, items, res)
    runner = make_runner(stage) if calls else None   # skip model load if no work
    stages.run_stage(stage, items, res, runner)
    vol.commit()
    return _log_cost(dataset, run, stage, gpu, time.time() - t0, calls)


@app.function(image=vllm_image, gpu=GPU, volumes=VOLS, timeout=6 * 3600)
def llm_stage(stage: str, dataset: str, run: str, limit: int, opts: dict = None):
    def make(stage):
        import runners
        import stages
        return runners.VLLMRunner(stages.stage_model(stage))
    return _run(stage, dataset, run, limit, GPU, make, opts)


@app.function(image=tools_image, gpu=TOOLS_GPU, volumes=VOLS, timeout=4 * 3600)
def tools_stage(stage: str, dataset: str, run: str, limit: int, opts: dict = None):
    def make(stage):
        import runners
        return runners.LightTools()
    return _run(stage, dataset, run, limit, TOOLS_GPU, make, opts)


@app.function(image=vllm_image, volumes=VOLS, timeout=600)
def evaluate(dataset: str, run: str, limit: int):
    _setup()
    import evaluate as E
    rep = E.main(DATA, dataset, _res(dataset, run), limit or None)
    with open(f"{_res(dataset, run)}/report.json", "w") as f:
        json.dump(rep, f, indent=2)
    vol.commit()
    return rep


ALL_MODELS = sorted({C.AGENTS[a]["model"] for a in C.AGENT_ORDER} |
                    {C.PLANNER["model"], C.INTERNVL["model"], C.OCR["model"],
                     C.GDINO_MODEL})


@app.function(image=vllm_image, volumes=VOLS, timeout=2 * 3600, cpu=4)
def download_models():
    """Fetch all weights on a CPU container so GPU time isn't spent downloading."""
    _setup()
    from huggingface_hub import snapshot_download
    for m in ALL_MODELS + [C.SPACELLAVA_REPO]:
        print("downloading", m)
        kw = {"allow_patterns": ["*q4_0.gguf", "mmproj-model-f16.gguf"],
              "cache_dir": "/vol/models/hf"} if m == C.SPACELLAVA_REPO else {}
        snapshot_download(m, **kw)
        vol.commit()
    return ALL_MODELS


@app.function(image=vllm_image, volumes=VOLS, timeout=24 * 3600, cpu=1)
def pipeline(dataset: str, run: str, limit: int, stages: str, opts: dict = None,
             copy_from: str = "", redo: str = "", copy_stages: str = ""):
    """Runs remotely, so `modal run --detach` survives a Colab disconnect."""
    import os
    import shutil
    _setup()
    res = _res(dataset, run)
    os.makedirs(res, exist_ok=True)
    if copy_from:   # reuse finished stages from another run (no model calls)
        names = copy_stages.split(",") if copy_stages else [f"r0_{a}" for a in C.AGENT_ORDER]
        for st in names:
            src, dst = f"{_res(dataset, copy_from)}/{st}.jsonl", f"{res}/{st}.jsonl"
            if os.path.exists(src) and not os.path.exists(dst):
                shutil.copy(src, dst)
                print("copied", dst, flush=True)
    for st in [x for x in redo.split(",") if x]:   # delete stage outputs to recompute
        p = f"{res}/{st}.jsonl"
        if os.path.exists(p):
            os.remove(p)
            print("cleared", p, flush=True)
    vol.commit()
    wanted = C.STAGES if stages == "all" else ([] if stages == "none" else stages.split(","))
    total = 0.0
    for group in C.PARALLEL_GROUPS:
        group = [s for s in group if s in wanted]
        if not group:
            continue
        calls = [tools_stage.spawn(s, dataset, run, limit, opts) if s == "tools_light"
                 else llm_stage.spawn(s, dataset, run, limit, opts) for s in group]
        for s, c in zip(group, calls):
            rec = c.get()
            total += rec["est_usd"]
            print(f"[{s}] {rec['seconds']}s  calls={rec['model_calls']}  ~${rec['est_usd']}", flush=True)
    if not wanted:
        return None
    print(f"~${total:.2f} GPU for this invocation", flush=True)
    rep = evaluate.remote(dataset, run, limit)
    print(json.dumps(rep, indent=2), flush=True)
    return rep


@app.local_entrypoint()
def main(dataset: str = "cvbench", run: str = "pilot", limit: int = 20,
         stages: str = "all", prepare_data: bool = False, models: bool = False,
         planner: str = "", copy_from: str = "", redo: str = "", copy_stages: str = "",
         discussion_with_question: bool = False, no_tools: bool = False,
         force_planner: bool = False, subset: str = "", legacy_grounder: bool = False):
    assert dataset in ("aokvqa", "cvbench")
    if models:
        print("downloaded:", download_models.remote())
    if prepare_data:
        print(f"prepared {dataset}: {prepare.remote(dataset)} items")
    opts = {"planner": planner, "discussion_q": discussion_with_question,
            "no_tools": no_tools, "force_planner": force_planner, "subset": subset,
            "legacy_grounder": legacy_grounder}
    pipeline.remote(dataset, run, limit, stages, opts, copy_from, redo, copy_stages)
