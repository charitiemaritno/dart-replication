"""Check that the prompts in dart_staged/prompts.py are copied verbatim from the authors' code.

    python scripts/verify_prompts.py

Clones nsivaku/dart at the commit we built on (into third_party/dart) if it isn't there,
then compares every prompt string. The paper-version prompts (PAPER_*), transcribed from
the paper's Appendix E, are reported separately because they intentionally differ.
"""
import os
import re
import subprocess
import sys

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
SRC = os.path.join(ROOT, "third_party", "dart")
COMMIT = "61e8e84"
sys.path.insert(0, os.path.join(ROOT, "dart_staged"))
import prompts as P  # noqa: E402

if not os.path.isdir(SRC):
    subprocess.run(["git", "clone", "-q", "https://github.com/nsivaku/dart", SRC], check=True)
subprocess.run(["git", "-C", SRC, "checkout", "-q", COMMIT], check=True)

blocks = re.findall(r'"""(.*?)"""', open(os.path.join(SRC, "dart.py")).read(), re.S)
aligner = re.findall(r'f"""(.*?)"""', open(os.path.join(SRC, "aligner.py")).read(), re.S)[0]
vlm = open(os.path.join(SRC, "modules", "vlm.py")).read()
ns = {}
exec(vlm[vlm.index("VLM_TYPES = {"): vlm.index("}\n", vlm.index("VLM_TYPES = {")) + 1], ns)


def same(ours, theirs_src):
    return ours == eval('"""' + theirs_src + '"""')


checks = {"VQA_PROMPT (initial answer)": same(P.VQA_PROMPT, blocks[1]),
          "DEBATE_PROMPT_NO_TOOLS": same(P.DEBATE_PROMPT_NO_TOOLS, blocks[2]),
          "PLANNING_PROMPT (code version)": same(P.PLANNING_PROMPT, blocks[3]),
          "DEBATE_PROMPT_WITH_TOOLS (code version)": same(P.DEBATE_PROMPT_WITH_TOOLS, blocks[4]),
          "AGGREGATOR_PROMPT": same(P.AGGREGATOR_PROMPT, blocks[5]),
          "ALIGNER_PROMPT (agreement scorer)": same(P.ALIGNER_PROMPT, aligner),
          "VLM_TYPES (InternVL tool prompts)": P.VLM_TYPES == ns["VLM_TYPES"]}
for k, v in checks.items():
    print(f"{'MATCH ' if v else 'DIFFER'}  {k}")
print("\nPipeline uses the paper's Appendix E versions for planning and discussion "
      "(PAPER_PLANNING_PROMPT, PAPER_DISCUSSION_PROMPT); see docs/DEVIATIONS.md.")
sys.exit(0 if all(checks.values()) else 1)
