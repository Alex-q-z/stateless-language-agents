# Upstream provenance

The public task files under `original_performance_takehome/` are vendored from:

- Repository: <https://github.com/anthropics/original_performance_takehome>
- Branch: `main`
- Commit: `5452f74bd977807ac2e74f3d29432b9df6f25197`
- Retrieved: 2026-07-10

The upstream files are copied without the nested `.git/` directory. The task
files, including `original_performance_takehome/perf_takehome.py`, are
byte-for-byte copies of the pinned upstream snapshot. `benchmarks/anthropic-takehome/perf_takehome.py`
is a second immutable copy used for reset-integrity checks.

Seed SHA-256:

```text
af14cbb2e8666aaba375aa6875e731b176875cb89b6f870473ae05cda979c15d
```

That official starter passes the upstream frozen correctness tests and measures
147734 simulated cycles.

The trusted evaluator keeps its own byte-for-byte copy of upstream
`tests/frozen_problem.py`; candidate workspaces are not a source of verifier
code.
