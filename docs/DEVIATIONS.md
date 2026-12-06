# Implementation notes and deviations

Everything here is relative to the DART paper (Sivakumaran et al., arXiv 2512.07132) and the
authors' released code (github.com/nsivaku/dart, commit 61e8e84). Tags used in the code:
**[P]** paper, **[C]** authors' code, **[R]** our choice where the two are silent or disagree.

## Deviations log
The released `dart.py` does not run end to end; the paper is under-specified in places. Every
departure from the code ([C]) or paper ([P]) is listed here.

**Model choices**
| item | paper | code | here |
|---|---|---|---|
| recruitment agent + agreement scorer | Qwen2.5 7B | Qwen2.5-14B (hardcoded) | **Qwen2.5-7B-Instruct** (paper) |
| OCR tool | "Qwen2.5 7B finetuned for OCR", no checkpoint named | Qwen2.5-VL-32B | **Qwen2.5-VL-7B-Instruct** + code's OCR prompt (stand-in) |
| planner check (CV-Bench pilot, n=20) | — | — | code prompt: 7B recruited no tools, 14B recruited on 100%. Paper prompt + 7B: recruits, routing sensible (Count→detector; Relation/Depth/Distance→spatial). **Using paper prompt + 7B** with the disagreement gate below |
| decoding | per-model temps (App. A) | mostly greedy | **paper temps**; planner/scorer greedy (paper silent) |
| inference engine | HF transformers | HF transformers | **vLLM 0.9.2** (batching; image preprocessing may differ slightly) |

**Prompts: paper (Appendix E) over code.** Initial-answer, agreement-scorer and aggregator prompts
are identical in both. Planner and discussion prompts differ; we use the paper's:
- Planner [P]: adds "Do not add an expert unless absolutely necessary" and an ending
  "Reminder, the question is: <question>"; captioning/reasoning take list inputs; reasoning gets an
  extra sentence; lacks the code's explicit "if all agents agree, output {}" line. The PDF shows
  "…answer the original question: ." with nothing after the colon; transcribed as printed.
- Discussion [P]: asks for confidence up front; expert info "factual unless you truly notice
  something wrong"; different few-shot examples; no "each reasoning is equally valid" line.
  Neither paper nor code restates the question in this prompt; we don't either.
- Line breaks are reconstructed from PDF text; words/spelling/punctuation follow the PDF.
- Grouped-solution string format (confidence + expert_agreement) follows the code; the paper's
  figures show a "(CL: x%, TA: a/b)" display format but don't specify the prompt string.

**Ablation: discussion prompt with the question restored** (`--discussion-with-question`).
Full A-OKVQA run with the paper's prompt as printed: discussion *lowered* accuracy (r0 majority
58.3 → r1 majority 53.2; DART 51.5). Diagnosis: answers drift from annotator wording after
discussion ("Chef" → "Chef's uniform", "Market" → "Market area"); the printed discussion prompt
never restates the question or the "one word or phrase" format. The ablation prepends
"Here was the initial prompt: <initial answer prompt>" (wording from the paper's own planner
prompt) and re-runs only discussion, scoring and aggregation on the same round-0/plan/tool outputs.

**Ablations (CLI switches, all [R]):**
- `--no-tools`: discussion and aggregation get tool section `None` and no agreement scores
  ("debate without tools"). Run with `--subset tools:<run>`: items without tools are identical
  in both conditions, so only tool items need re-running; merge with the base run for totals.
- `--force-planner`: bypass the disagreement gate. With `--subset unanimous_wrong:<run>` it
  tests whether tools would have fixed items where all agents agreed on a wrong answer.
- `--subset tools:<run>` / `unanimous_wrong:<run>`: restrict a run to items selected from
  another run's outputs.

**Bugs in the released code, fixed**
1. `get_expert_requirements()` returns nothing → every item crashed at `for req in None`.
2. Unanimous agents → planner returns `{}` → `KeyError` → item silently dropped from results.
3. Alignment loop read a non-existent `['disagreement']` key from agent outputs and mixed the
   agent/tool indices; `r1` read before assignment. Re-implemented as the paper describes:
   binary score per (agent, tool) from the scorer LLM, agent score = mean over tools; recomputed
   after discussion (S_F). Unparseable scorer outputs are dropped from the mean.
4. Tool registry/name mismatches: prompt offers `reasoning`, registry had `reasoner`;
   `spatial` and `captioning` were called without their prompt → always errored. All routed.
5. GroundingDINO wrapper read `result['label']` (HF returns `labels`) → always errored.
6. InternVL `load_image` crashed on PIL input (only worked with paths).
7. `cfg.debate.batch_size` missing from config → crash outside the try block.

**Gaps filled ([R], our call; not specified by paper or code)**
- **Disagreement gate:** the paper recruits tools only for points the agents disagree on, but its
  planner prompt has no no-disagreement case, and in pilots both Qwen2.5-7B and -14B recruited
  tools on 100% of items (incl. 85% unanimous). So the planner is called only when the parsed
  round-0 answers form more than one answer group; otherwise no planner, tools or scoring
  (`planner_called_%` in the report). Such items still go through discussion (tool section
  `None`) and aggregation. The evaluator *also* reports an
  "early exit" variant (keep the unanimous answer) computed from the same saved outputs.
- **Discussion round with no tools recruited:** the paper gives one discussion prompt; we use it
  with the tool section set to `None` (the code had a separate tool-free prompt).
- **Grounder query format:** the code joined object names with spaces ("books bust");
  GroundingDINO expects lowercase phrases each ending in "." ("books . bust ."). In the first full
  A-OKVQA run every inspected grounder call returned "found nothing". Fixed; each argument is its
  own phrase.
- **Detector output → text:** the paper says grounder/detector outputs get "minimal
  post-processing" into statements and points to an Appendix E prompt that the appendix does not
  contain; the code passes the detector's raw dict. We use a fixed template, e.g. "The object
  detector found 2 persons (boxes …: [..]; [..]), 1 cat (boxes …)." Grounder keeps the code's template.
- **SpaceLLaVA input:** code passed no prompt; we pass `Question/Disagreement` like the other VLM tools.
- **Confidence optional** in parsing (code's tool-free debate prompt doesn't ask for one).
- **Lenient answer parsing:** markdown bold is stripped before the code's regex; if no
  `Answer:` field exists (MiniCPM-o often ignores the format), a short final line (≤6 words) is
  taken as the answer and flagged. Rate reported as `answer_fallback_parse_%`. The code drops these.
- **Aggregator parse failure** → majority vote of round-1 answers (flagged in output).

**Data / metric**
- A-OKVQA: direct-answer, val split, VQA accuracy `min(#matching annotators/3, 1)` with standard
  VQA answer normalisation (exact-match also reported). The paper (App. C) uses 1,135 val samples;
  the official val file has more and the paper doesn't say which were dropped. We use all; report `n`.
- CV-Bench (`nyu-visionx/CV-Bench`, from Cambrian-1, Tong et al. 2024 — cite that, not 2508.19542):
  multiple choice; options appended to the question as `(A) … (B) …`; answer form "the letter of
  the correct option". Official score = mean(2D, 3D), 2D = mean(ADE20K acc, COCO acc), 3D = Omni3D acc.

## Troubleshooting (most likely first-run failures)
- **tools image build fails on llama-cpp-python:** the prebuilt CUDA wheel index may not have
  that version. Try another version (e.g. 0.3.2) or build from source on a `-devel` CUDA image with
  `CMAKE_ARGS="-DGGML_CUDA=on"`.
- **Ovis2 fails to load in vLLM:** try adding `dtype="half"` for that model in `runners.VLLMRunner`.
- **MiniCPM-o import/processor error:** needs audio deps (`vllm[audio]` is pinned; add `librosa`).
- **Out of memory / context too long:** lower `max_model_len` in `runners.VLLMRunner` (16k default).
- **A stage crashed mid-way:** rerun with `--stages <that stage>` and the same `--run`; it resumes.

## Reproducing the earlier runs

Run `full` used the authors' space-joined GroundingDINO query, which returned "found nothing" on
83% of grounder calls. Later runs use the fixed query. Pass `--legacy-grounder` to reproduce `full`.
