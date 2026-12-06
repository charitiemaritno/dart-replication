"""Model and decoding settings.

Sources (so every choice is traceable in the write-up):
  [P]  DART paper, arXiv 2512.07132 (Sec. 3.1, Appendix A)
  [C]  nsivaku/dart code @ 61e8e84
  [R]  our choice; paper and code silent or contradictory -> documented in README "Deviations"
"""

# Agent order matches the code's config key order: a1=ovis, a2=minicpm, a3=qwenvl [C]
AGENTS = {
    "ovis": dict(
        model="AIDC-AI/Ovis2-8B", mode="ovis",
        temperature=0.7,                      # [P] App. A
    ),
    "minicpm": dict(
        model="openbmb/MiniCPM-o-2_6", mode="chat",
        temperature=0.7,                      # [P] App. A
    ),
    "qwenvl": dict(
        model="Qwen/Qwen2.5-VL-7B-Instruct", mode="chat",
        temperature=1e-6, repetition_penalty=1.05,   # [P] App. A
    ),
}
AGENT_ORDER = ["ovis", "minicpm", "qwenvl"]
AGGREGATOR = "ovis"                           # [P][C]

# Recruitment agent + agreement scorer: Qwen2.5 7B [P] (code hardcodes 14B [C]; we follow paper)
PLANNER = dict(model="Qwen/Qwen2.5-7B-Instruct", mode="text",
               temperature=0.0)               # [R] paper gives none; code uses 0.001 ~= greedy

# Tools
INTERNVL = dict(model="OpenGVLab/InternVL2_5-8B-MPO", mode="chat",
                temperature=0.8)              # [P] App. A ([C] samples with default temp)
# [P] says OCR-Qwen is "a Qwen2.5 7B model finetuned for OCR" but names no checkpoint;
# [C] uses Qwen2.5-VL-32B. [R] stand-in: Qwen2.5-VL-7B-Instruct with the code's OCR prompt.
OCR = dict(model="Qwen/Qwen2.5-VL-7B-Instruct", mode="chat", temperature=0.1)  # temp [P]
OCR_PROMPT = "Extract the text from this image."   # [C]
SPATIAL_TEMPERATURE = 0.2                     # [P]
SPACELLAVA_REPO = "remyxai/SpaceLLaVA"        # [C] gguf q4_0 + mmproj f16
GDINO_MODEL = "IDEA-Research/grounding-dino-base"  # [C]
YOLO_WEIGHTS = "yolo11n.pt"                   # [C]

# Ablation switch (default False = paper's Appendix E discussion prompt as printed).
# True prepends "Here was the initial prompt: <initial answer prompt>" (the paper's own
# planner wording) so agents see the question + "one word or phrase" format again. [R]
DISCUSSION_WITH_QUESTION = False

# Ablation switches [R], set per run from the Modal CLI:
NO_TOOLS = False        # discussion + aggregation see no tool outputs ("debate without tools")
FORCE_PLANNER = False   # bypass the disagreement gate (call the planner on every item)
LEGACY_GROUNDER = False # reproduce run `full`: the code's space-joined GroundingDINO query

MAX_TOKENS = 1024                             # [C] all agents
PLANNER_MAX_TOKENS = 512                      # [C]
SEED = 0

# Tool names the planner can emit (from the planning prompt) -> how we execute them.
# [C] registry had 'reasoner' while the prompt offers 'reasoning', and called
# 'spatial'/'captioning' without their prompt argument; we route all prompt names correctly. [R]
LIGHT_TOOLS = {"detector", "grounder", "spatial"}
INTERNVL_TOOLS = {"captioning": "captioning", "captioner": "captioning",
                  "reasoning": "reasoning", "reasoner": "reasoning",
                  "attribute": "attribute"}
OCR_TOOLS = {"ocr"}

# L40S on Modal, $/hr, for cost logging only (modal.com/pricing, Dec 2026)
GPU_RATE = {"L40S": 1.95, "L4": 0.80, "A10": 1.10, "A100-80GB": 2.50, "H100": 3.95}

# Stage order (also used by the Modal entrypoint, which must not import heavy deps)
AGENT_STAGES = lambda rnd: [f"{rnd}_{a}" for a in AGENT_ORDER]
STAGES = (AGENT_STAGES("r0") + ["plan", "tools_light", "tools_internvl", "tools_ocr",
          "align0"] + AGENT_STAGES("r1") + ["align1", "aggregate"])
# stages that can run in parallel containers (same total GPU cost, less wall time)
PARALLEL_GROUPS = [AGENT_STAGES("r0"), ["plan"], ["tools_light", "tools_internvl", "tools_ocr"],
                   ["align0"], AGENT_STAGES("r1"), ["align1"], ["aggregate"]]
