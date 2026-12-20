<div align="center">

<h1>Stateless Language Agents (SLA)</h1>

<p><b>Stateful search with stateless agents</b></p>

<p>
  <a href="https://arxiv.org/abs/2610.07625"><img alt="arXiv" src="https://img.shields.io/badge/arXiv-2610.07625-b31b1b.svg"></a>
  <a href="LICENSE"><img alt="License: MIT" src="https://img.shields.io/badge/License-MIT-green.svg"></a>
  <img alt="Python 3.11+" src="https://img.shields.io/badge/python-3.11%2B-blue.svg">
</p>

<p>
  <a href="#how-it-works">How it works</a> &ensp;|&ensp;
  <a href="#quick-start">Quick start</a> &ensp;|&ensp;
  <a href="#tasks">Tasks</a> &ensp;|&ensp;
  <a href="#read-the-results">Results</a> &ensp;|&ensp;
  <a href="#citation">Citation</a>
</p>

<img src="assets/teaser.png" width="850" alt="Left: kernel speedup against cumulative tokens, with SLA above three baselines. Right: SLA's margin over the strongest baseline on four FrontierSWE tasks, negative at 175M tokens and positive at 700M.">

<p><i>On Anthropic kernel optimization, SLA reaches the strongest baseline's mean final<br>performance with 14.5&times; fewer tokens (Codex with GPT-5.5, three runs per method).</i></p>

</div>

This is the code for [Stateless Language Agents: Scaling Long-Horizon Automated Research](https://arxiv.org/abs/2610.07625).
It runs SLA on the Anthropic kernel, FrontierSWE, SOL-ExecBench and
Structured-LWE tasks. The baselines and ablations are not included for now; we will release them in the next version.

## How it works

<div align="center">
<img src="assets/workflow.png" width="850" alt="The SLA loop: the Advisor assigns work to parallel Workers, the evaluator scores their candidates, and the harness records outcomes and rebuilds the context for the next epoch.">
</div>

- **The harness owns the research state:** candidate solutions and their measured
  outcomes. No agent carries its conversation from one call to the next.
- **A fresh Advisor plans each epoch.** It reads a summary of that state and
  assigns one experiment to each parallel Worker.
- **A fresh Worker runs each trial.** It sees only its assignment and the context
  it needs. The harness scores the result and keeps the best candidate.

## Quick start

This runs the Anthropic kernel task, which is scored on your machine. You need:

- Linux x86-64 with Landlock ABI 4+, and a root shell
- Python 3.11+, `uv`, Git and GCC
- a logged-in `codex` or `claude` CLI, installed at `/usr/local/bin/codex` or
  `/usr/local/bin/claude` (not a link into `/root`)

```bash
# Once per machine: the account that Workers run as
useradd --system --create-home --shell /bin/bash slaagent

# Install and check the environment
uv sync
uv run python scripts/check_environment.py --backend codex

# Smoke run: one Advisor call, one Worker, one trial
uv run python -m sla.run --task anthropic-takehome --backend codex \
  --workers 1 --steps 1 --iterations 1 --name smoke

# Full run
uv run python -m sla.run --task anthropic-takehome --backend codex
```

Use `--backend claude` for Claude Code. Codex runs use GPT-5.5 and Claude Code runs
use Claude Opus 4.8, both at high reasoning effort. If your Codex account cannot use
GPT-5.5, add `--model gpt-5.6-terra`. The paper used Codex CLI 0.152.1 and Claude
Code 2.1.258; other versions may behave differently.

> [!WARNING]
> Full runs are long and expensive: each uses 200M to 1B tokens and can take more
> than a day. Do a smoke run first, start full runs in `tmux`, and use
> `--max-total-tokens` for a shorter run.

## Tasks

| Tasks | Scored on | Run as | Extra setup |
|---|---|---|---|
| Anthropic kernel | this machine | root | `slaagent` account |
| FrontierSWE | Modal | any user | Modal deploy, verifier tests, toolchains |
| SOL-ExecBench | Modal, B200 GPU | any user | Modal deploy |
| Structured-LWE | this machine | any user | public task files, `fplll` |

Open a task below for its setup. [docs/environment.md](docs/environment.md) covers
sandbox requirements, system packages, and troubleshooting.

<details>
<summary><b>FrontierSWE setup</b></summary>

```bash
uv sync --extra frontier-swe
uv run --extra frontier-swe modal setup                     # once per Modal account
scripts/sync_frontier_swe_tests.sh                          # fetch the pinned verifier tests
for task in libexpat-to-x86asm git-to-zig dart-haskell lua-native-compiler; do
  uv run --extra frontier-swe modal deploy "benchmarks/frontier-swe/$task/modal_eval.py"
done

# Local toolchains. Run the `export` lines these print in your experiment shell.
uv run python scripts/prepare_frontier_references.py        # lua and libexpat reference files
uv run python scripts/prepare_git_to_zig.py                 # git-to-zig only
uv run python scripts/prepare_dart_toolchain.py             # dart-haskell only; needs Docker

uv run --extra frontier-swe python scripts/check_environment.py --task all --backend codex
```

libexpat also needs `nasm` and `strace`, and Lua needs glibc 2.34 or newer (for
example Ubuntu 22.04). To set up a single task, name it in place of the
list above and in `--task`.

</details>

<details>
<summary><b>SOL-ExecBench setup</b></summary>

```bash
uv sync --extra sol-execbench
uv run --extra sol-execbench modal setup                    # once per Modal account
for task in attn-bwd moe-sort add-rmsnorm; do
  uv run --extra sol-execbench modal deploy "benchmarks/sol-execbench/$task/modal_eval.py"
done
uv run --extra sol-execbench python scripts/check_environment.py --task attn-bwd --backend codex
```

</details>

<details>
<summary><b>Structured-LWE setup</b></summary>

Follow [docs/environment.md](docs/environment.md#frontier-cs-2), then:

```bash
uv run python scripts/check_environment.py --task lwe-structured-recovery --backend codex
```

</details>

<details>
<summary><b>Running as root or as an ordinary user, and CLI logins</b></summary>

**As root**, Workers run as the separate `slaagent` account from the quick start.
It cannot enter `/root`, so the CLI must be installed where it can run it.

**As an ordinary user**, you need Bubblewrap with `--disable-userns` and
unprivileged user namespaces, which default Docker containers block. The kernel
task does not support this mode.

Every run copies your CLI login at the start. Log in again before a long run if
the login is old; SLA stops at startup if a Codex login has expired.

</details>

<details>
<summary><b>Full-run commands for every task</b></summary>

```bash
# Anthropic kernel
uv run python -m sla.run --task anthropic-takehome --backend codex
uv run python -m sla.run --task anthropic-takehome --backend claude

# FrontierSWE
uv run --extra frontier-swe python -m sla.run --task frontier-swe/libexpat-to-x86asm --backend codex
uv run --extra frontier-swe python -m sla.run --task frontier-swe/git-to-zig --backend codex
uv run --extra frontier-swe python -m sla.run --task frontier-swe/dart-haskell --backend codex
uv run --extra frontier-swe python -m sla.run --task frontier-swe/lua-native-compiler --backend codex

# SOL-ExecBench and FrontierCS Structured-LWE
uv run --extra sol-execbench python -m sla.run --task sol-execbench/attn-bwd --backend codex
uv run --extra sol-execbench python -m sla.run --task sol-execbench/moe-sort --backend codex
uv run --extra sol-execbench python -m sla.run --task sol-execbench/add-rmsnorm --backend codex
uv run python -m sla.run --task frontier-cs/lwe-structured-recovery --backend codex
```


To smoke-test any of these, add `--workers 1 --steps 1 --iterations 1 --name smoke`.
[commands.md](commands.md) also has Claude Code commands for FrontierSWE and
SOL-ExecBench.

</details>

The defaults (3 Workers, 3 trials per Worker per epoch, and a token budget for each
task) follow the paper's protocol.

## Read the results

Each run writes to `runs/<timestamp>_<name>/` and prints that path when it
finishes:

| File | Contents |
|---|---|
| `summary.md` | every trial, its metric, and the best so far |
| `best/` | the best candidate |
| `token_usage.json` | Advisor and Worker token counts |
| `run_manifest.json` | the settings used |

The metric in `summary.md` depends on the task:

| Task | Metric | Better |
|---|---|---|
| Anthropic kernel | cycles | lower |
| FrontierSWE | `frontier_reward`, from 0 to 1 | higher |
| SOL-ExecBench | SOL cost; the SOL score is 1 − cost / 1000 | lower |
| Structured-LWE | score | higher |

## Options

| Flag | Meaning |
|---|---|
| `--workers`, `--steps` | parallel Workers, and trials per Worker per epoch |
| `--max-total-tokens`, `--hours`, `--iterations` | stop at a token, time, or epoch limit |
| `--name` | run name |
| `--model` | Codex model: `gpt-5.5` (default) or `gpt-5.6-terra` |
| `--resume-from-run DIR --resume-after-round N` | continue an earlier run after completed epoch N |

Defaults are in each task's `task.toml`; `--help` lists every flag. Limits are
checked between trials, so a run can slightly exceed them. Runs with the same
task, backend, workers and steps share a workspace: do not run them at the same
time unless each has its own `--workspace-root`.

## Pumpkin support

SLA can run its Workers in [Pumpkin](https://github.com/FrontierCS/Pumpkin), which
runs each agent of a workflow in its own sandbox. Support is experimental and
currently covers the Anthropic kernel task with the Codex backend. Turn it on with
`--pumpkin-config`; see [docs/pumpkin.md](docs/pumpkin.md) for setup.

## Repository layout

```text
sla/          search loop, agent backends, and sandbox (entry point: sla/run.py)
benchmarks/   one directory per task: task.toml, prompts/, and evaluator
scripts/      environment checks and asset preparation
docs/         detailed setup guides
tests/        uv run --extra frontier-swe --extra sol-execbench pytest -q
```

To add a benchmark, create `benchmarks/<suite>/<task>/task.toml` with the
prompts, workspace, evaluation command and metric. An optional `task.py` adds
hooks, documented in `sla/tasks.py`.

## Citation

```bibtex
@article{zhang2026stateless,
  title={Stateless language agents: Scaling long-horizon automated research},
  author={Zhang, Qizheng and Ji, Changxiu and Sun, Isaac and Li, Yuetai and Upasani, Shubhangi and Ruan, Sherry and Ma, Boyuan and Hong, Fenglu and Kamanuru, Vamsidhar and Lee, Yoonho and others},
  journal={arXiv preprint arXiv:2610.07625},
  year={2026}
}
```
