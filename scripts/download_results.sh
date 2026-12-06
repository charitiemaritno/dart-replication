#!/usr/bin/env bash
# Pull the saved run outputs used in the report from the Modal volume into ./results.
# Run from the repository root after authenticating Modal. Only needed by the author:
# the repository already ships these files, so graders can skip this step.
set -euo pipefail
mkdir -p results/data/aokvqa results/data/cvbench results/aokvqa results/cvbench
modal volume get --force dart-vol data/aokvqa/items.jsonl  results/data/aokvqa/items.jsonl
modal volume get --force dart-vol data/cvbench/items.jsonl results/data/cvbench/items.jsonl
for run in full full_q full_g; do
  (cd results/aokvqa && modal volume get --force dart-vol "results/aokvqa/$run" .)
done
(cd results/cvbench && modal volume get --force dart-vol results/cvbench/fullg .)
du -sh results/* && echo "done: results/ is ready for analysis/report_numbers.py"
