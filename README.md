# Reproducing DART on A-OKVQA, with an extension to CV-Bench

This repository reproduces **DART** (multi-agent disagreement resolution with tool recruitment;
Sivakumaran et al., [arXiv 2512.07132](https://arxiv.org/abs/2512.07132)) on **A-OKVQA**, and
extends it to **CV-Bench** ([nyu-visionx/CV-Bench](https://huggingface.co/datasets/nyu-visionx/CV-Bench),
from Cambrian-1, Tong et al. 2024). It builds on the authors' code
([nsivaku/dart](https://github.com/nsivaku/dart), commit `61e8e84`), using their prompts, models
and tool logic, reorganized into stages that each load a single model so the whole pipeline fits
on one 48 GB GPU.

There are two ways to check the results:

| | What it does | Needs | Time | Cost |
|---|---|---|---|---|
| **A. Re-analyze** | Recomputes every table and figure in the report from the run outputs shipped in `results/` | Python 3.10+, CPU | ~1 min | free |
| **B. Re-run** | Runs the experiments end to end on cloud GPUs | A [Modal](https://modal.com) account | hours | see [Cost](#cost-and-runtime) |

## Headline results

| A-OKVQA (val, VQA accuracy) | Qwen2.5-VL | MiniCPM-o | Ovis2 | Majority after discussion | DART |
|---|---|---|---|---|---|
| Paper (Tables 1, 7, 9; n = 1,135) | 61.3 | 55.7 | 61.0 | 67.9 | **68.9** |
| Ours (`full`; n = 1,145) | 61.6 | 50.3 | 56.2 | 53.2 | **51.5** |

Single agents reproduce closely; DART does not. On CV-Bench (`fullg`, n = 2,638) DART scores 78.0
against 78.9 for a round-0 majority vote. Full tables: `analysis/report_numbers.md`.

## Repository layout

```
dart_staged/          the pipeline (runs on Modal)
  modal_app.py          entry point: one container per stage, CLI flags for every run and ablation
  stages.py             DART as 15 resumable stages (answer -> plan -> tools -> score -> discuss -> aggregate)
  runners.py            vLLM runner for all LLM/VLM stages; YOLO11n, GroundingDINO, SpaceLLaVA tools
  prompts.py            prompts copied verbatim from the authors' code, plus the paper's Appendix E versions
  config.py             every model and decoding setting, tagged [P] paper / [C] code / [R] our choice
  data.py, evaluate.py  dataset preparation; A-OKVQA VQA accuracy and official CV-Bench scoring
  mock_test.py          CPU test of all stage logic with fake models
analysis/
  report_numbers.py     recomputes every number in the report from results/
  report_numbers.md     its output (tables)
  figures/              scripts for Figs 1-14; PNGs in figures/out/
results/              saved outputs of the four runs used in the report (+ per-stage cost logs)
scripts/
  verify_prompts.py     checks our prompts match the authors' code word for word
  download_results.sh   pulls run outputs from Modal into results/ (author use)
notebooks/
  colab_launcher.ipynb  Parts A and B as Colab cells
docs/DEVIATIONS.md    every difference from the paper and the authors' code, and why
```

## A. Re-analyze the shipped results (CPU, free)

```bash
git clone https://github.com/charitiemaritno/dart-replication && cd dart-replication
pip install -r requirements-local.txt

python analysis/report_numbers.py              # all tables -> analysis/report_numbers.md
python analysis/figures/fig_replication.py     # Figs 1-6  -> analysis/figures/out/
python analysis/figures/fig_cvbench.py         # Figs 7-12
python analysis/figures/fig_hypotheses.py      # Figs 13-14
python scripts/verify_prompts.py               # prompts match the authors' code (clones their repo)
cd dart_staged && python mock_test.py          # pipeline logic test: "ALL MOCK CHECKS PASSED"
```

Or open `notebooks/colab_launcher.ipynb` in Colab, set `REPO_URL`, and run Part A.

## B. Re-run the experiments (GPU, on Modal)

All inference runs on [Modal](https://modal.com) (NVIDIA L40S 48 GB for model stages, L4 for the
light tools). Colab or a local shell only launches runs; no local GPU is needed.

**1. Install and authenticate**
```bash
pip install -r requirements-local.txt
modal token new          # or set MODAL_TOKEN_ID / MODAL_TOKEN_SECRET (the notebook reads Colab Secrets)
cd dart_staged           # all modal commands run from here
```

**2. One-time setup (CPU containers):** downloads about 100 GB of model weights, A-OKVQA
annotations, COCO val2017 images and CV-Bench into a Modal volume named `dart-vol`.
```bash
modal run modal_app.py --models --prepare-data --dataset cvbench --stages none
modal run modal_app.py --prepare-data --dataset aokvqa --stages none
```

**3. Smoke test (optional, about $1):** 20 CV-Bench items through every stage, then scored.
```bash
modal run modal_app.py --dataset cvbench --run pilot --limit 20
```

**4. The four runs used in the report.** Run them in this order, because `full_q` and `full_g`
reuse the early stages of `full`. `--detach` keeps a run going if your session disconnects;
rerunning a command with the same `--run` name resumes from where it stopped.

| Run | Report figures | Command (append to `modal run --detach modal_app.py`) |
|---|---|---|
| `full`: paper prompts as printed, authors' original grounder query | 1–6 | `--dataset aokvqa --run full --limit 0 --legacy-grounder` |
| `full_q`: question restored in the discussion prompt | 3–4 | `--dataset aokvqa --run full_q --limit 0 --copy-from full --copy-stages r0_ovis,r0_minicpm,r0_qwenvl,plan,tools_light,tools_internvl,tools_ocr,align0 --discussion-with-question` |
| `full_g`: grounder query fixed (main configuration) | 4, 13 | `--dataset aokvqa --run full_g --limit 0 --copy-from full --copy-stages r0_ovis,r0_minicpm,r0_qwenvl,plan,tools_internvl,tools_ocr` |
| `fullg`: CV-Bench, main configuration | 7–12, 14 | `--dataset cvbench --run fullg --limit 0` |

Each run prints per-stage time and estimated GPU cost, then a score report, and writes
`results/<dataset>/<run>/report.json` to the volume.

**5. Analyze:** from the repository root, pull the outputs and recompute the tables:
```bash
bash scripts/download_results.sh && python analysis/report_numbers.py
```

**6. Clean up:** Modal bills volume storage, so delete the weights when you're done:
`modal volume rm dart-vol hf -r`.

### Cost and runtime

All runs used Modal's L40S at about $1.95/hr. The figures below are approximate; per-stage
measured times and costs are logged in `results/<dataset>/<run>/cost/`.

| Step | Wall time | GPU cost |
|---|---|---|
| One-time setup (CPU) | 30–60 min | < $1 |
| Smoke test, 20 items | ~30 min | ~$1 |
| `full` (A-OKVQA, 1,145 items) | 1.5–2 h | ~$5 |
| `full_q`, `full_g` (later stages only) | ~1 h each | ~$2–3 each |
| `fullg` (CV-Bench, 2,638 items) | ~1.5–2 h | ~$11 |

The whole project used under $30 of Modal credit, including debugging runs.

### Other switches (not used in the report)

`--no-tools` (discussion without tool outputs), `--force-planner` (bypass the disagreement gate),
`--subset tools:RUN` / `--subset unanimous_wrong:RUN` (restrict a run to items selected from
another run), and `--planner HF_MODEL_ID`. See the `modal_app.py` docstring.

## What we reused and what we changed

**Reused from the authors' code:** all prompts (verified by `scripts/verify_prompts.py`), the
agent, planner, aggregator and tool model choices, the tool wrappers' prompt construction, and
A-OKVQA data handling.

**Changed or added:**
- the pipeline runs as resumable stages with batched vLLM inference, one model at a time;
- seven bugs in the released code are fixed (it did not run end to end);
- steps the paper leaves unspecified are filled in (e.g., the disagreement gate, detector-to-text
  template, OCR model);
- the paper's Appendix E prompts are used where they differ from the code's;
- CV-Bench support was added.

Every difference and its reason is listed in `docs/DEVIATIONS.md`.

## Troubleshooting

- **Pinned versions matter.** The vLLM image pins `vllm==0.9.2` with `transformers==4.52.4`: newer
  transformers versions break Ovis2 (an `aimv2` config conflict), and 4.53+ breaks MiniCPM-o (a
  removed Whisper import).
- **A stage failed partway:** rerun with the same `--run` (and `--stages <name>` if needed); finished
  items are skipped.
- **`modal: command not found` in Colab:** the runtime was reset; rerun the setup cells.

## Data and licenses

Images (COCO val2017, CV-Bench) and model weights are downloaded from their original sources at
setup time and are not included. `results/` contains model outputs plus each item's question and
answer annotations (`results/data/*/items.jsonl`), derived from A-OKVQA and CV-Bench; see those
datasets' licenses.
