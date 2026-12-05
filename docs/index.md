# AutoWSP documentation

- [README](../README.md) — install, quickstart, v18 results, and honest claim boundaries.
- [Local API](API.md) — `autowsp serve`, endpoints, curl examples, Docker definition.
- [v18 result evidence](results/v18/) — preserved Kaggle evidence export and generated compact table.
- [v17 result evidence](results/v17/) — earlier preserved Kaggle evidence export kept for comparison.
- [Codeforge MVP](codeforge.md) — agentic code distillation experiment documentation.
- [V11_REPORT](../V11_REPORT.md) — versioned research report, including v17 validation context and the v18 research notes.
- [Historical reports](history/) — earlier design, debugging, merge, and method notes kept for archaeology rather than as current documentation.
- [Contributing](../CONTRIBUTING.md) — setup, tests, branch flow, and benchmark honesty rules.

## Generated results workflow

After a new benchmark run completes, copy or keep its `bench_compress` output directory and run:

```bash
python scripts/make_results_table.py /path/to/bench_compress \
  --out docs/results/<label>/results.md --label <label> \
  --update-readme README.md
```

Inspect the diff before committing. If the evidence export is incomplete, the generated block must say so explicitly.
