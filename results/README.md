Saved outputs of the four runs used in the report, pulled from Modal with
`scripts/download_results.sh`:

- `data/<dataset>/items.jsonl`: questions, options and ground-truth answers
- `aokvqa/full`, `aokvqa/full_q`, `aokvqa/full_g`, `cvbench/fullg`: one JSONL file per pipeline
  stage (raw model outputs), plus `report.json` and per-stage cost logs in `cost/`

`analysis/report_numbers.py` reads this folder.
