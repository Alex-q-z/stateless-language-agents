# Local Pumpkin workers for the Anthropic take-home

Use `--pumpkin-config` with `--task anthropic-takehome --backend codex` to select this runtime. Omitting the flag keeps the original native runtime. The search, advisor reset, prompt files, snapshot selection and sealed evaluator are shared. The native adapter names the guest workspace `/workspace`.

Each attempt starts a separate local Pumpkin workflow. Its UID 1000 agent runs the SLA Landlock helper and the reviewed Codex command inside a containerd container. It gets two read-only reference files, a writable copy of its own candidate, a fresh Git baseline and the assignment on stdin. Its network has only loopback. The only allowed model destination is Pumpkin's local Responses route. The host owns the key. The worker receives no CLI login and no host directories.

The entry point exports only `perf_takehome.py` (a single regular file, at most 1,000,000 bytes). The manager reads the result after sandbox cleanup. Only the original sealed evaluator can assign a score. The manager retains SLA's changed-checkpoint policy on nonzero CLI exit. The CLI gets its normal 1,800 seconds. Pumpkin reserves another 15 seconds for checkpoint export and the host wrapper allows up to 180 additional seconds in total for startup and teardown.

## Machine setup

Use a trusted checkout on a dedicated Linux x86-64 machine. The sealed evaluator needs root and the container engine grants root-equivalent privileges. This setup uses Python 3.11+, Git, GCC, pytest, containerd, BuildKit with a containerd worker, and Codex CLI 0.172.0 on the manager. The version in `pumpkin/.pumpkinversion` matches FrontierCS-2 on 2026-12-18. The workflow uses Pumpkin's pinned Codex layer.

On a fresh host with those dependencies installed, install the launcher and pin under a root-owned directory. Run from the SLA repository root.

```bash
d=/var/lib/sla-pumpkin
sudo install -d -m 700 "$d"
curl -fsSL https://github.com/FrontierCS/Pumpkin/releases/download/2026-12-08/pumpkin -o /tmp/sla-pumpkin-launcher
echo '5a855f5f62d2207273e454badd9c25b1becf93acc23882ea3586fc7c83a42d55  /tmp/sla-pumpkin-launcher' | sha256sum -c - &&
  sudo install -m 755 /tmp/sla-pumpkin-launcher "$d/pumpkin"
sudo install -m 644 pumpkin/.pumpkinversion "$d/.pumpkinversion"
sudo "$d/pumpkin" --version
```

The advisor looks for Codex in `/opt/sla-codex-0.172.0/bin`, then the system PATH. On the development host BuildKit 0.35.2 runs as a transient service. After a reboot, if the BuildKit socket is unavailable, start the same worker again.

```bash
sudo systemctl start containerd
sudo systemd-run --unit=sla-buildkit /usr/local/bin/buildkitd \
  --oci-worker=false --containerd-worker=true --containerd-worker-namespace=pumpkin
sudo buildctl debug workers
```

## Check without model spend

```bash
python3 -m pytest -q
sudo env SLA_PUMPKIN_TEST=1 python3 -m pytest -q tests/test_pumpkin_live.py
```

The opt-in test uses a local HTTP fixture. First use downloads the pinned images. Real Codex CLIs run one advisor round and three steps on each of three parallel lanes. The fixture requests shell edits that remove one unused header load per step. Lane markers verify snapshot continuity and scratch files must disappear. The sealed scores must be 147734, 147732, 147730 and 147728 cycles. This is a deterministic integration test. Its scripted usage and metrics do not measure model performance.

## One live advisor round

Copy `pumpkin/containerd.toml` to a private configuration outside the checkout, for example `/var/lib/sla-pumpkin/live.toml`. Append the following tables with an approved Responses API base URL and a path to its plain-text bearer key. Use a root-only key file. The provider receives task prompts, candidate code, tool outputs and evaluation feedback. Verify that it serves GPT-5.5 and accepts Codex native tools before starting a paid run.

```toml
[upstreams.research]
url = "https://your-approved-provider.example/v1"
key_file = "/var/lib/sla-pumpkin/model.key"

[[upstreams.research.models]]
name = "gpt-5.5"
upstream_name = "gpt-5.5"
```

The advisor uses the same upstream directly through its read-only Codex CLI. The worker uses the Pumpkin model route. Both select GPT-5.5 high. This mode does not use the manager's ChatGPT login or `--home-source`.

```bash
sudo python3 -m sla.run --task anthropic-takehome --backend codex \
  --pumpkin-config /var/lib/sla-pumpkin/live.toml --iterations 1
```

Use `runs/<run>/summary.md`, `token_usage.json`, and the per-experiment evaluation and stderr files to check all nine attempts. Each worker stderr identifies its Pumpkin record under `/var/lib/sla-pumpkin/records`. These private records include prompts, candidates and model exchanges even when SLA prompt capture is off. Check free disk space before a long run. SLA checks the total token cap between work steps, so parallel attempts can exceed it. Omitting the one-round override selects the task limits of 1,000 rounds, 120 hours and 1,000,000,000 total tokens.

## Codex subscription smoke run

The separate `--pumpkin-subscription` mode selects GPT-5.6 Terra high for both roles. Its results should be labeled with that model. Keep the default GPT-5.5 API experiment separate.

The manager starts a fresh subscription CLI in each worker attempt under the unprivileged `slaagent` UID and the native SLA Landlock, seccomp and domain proxy policy. It connects that CLI to the Codex execution service inside the attempt's Pumpkin container. Only the manager can initiate the connection over the local containerd socket. The local client uses a random loopback WebSocket URL for each attempt. The container has no model egress. Its execution server runs the shell, edits and tests as UID 1000. File changes travel back through the same Pumpkin output and sealed evaluator as in API mode. No subscription credentials enter the image, Starlark inputs or worker container.

The CLI uses workspace-write permissions and automatic review for commands that require approval. The subscription adapter asks workers to respect denials. The original SLA search and task policy still apply. Token counts in this mode come from the CLI's JSON events. Pumpkin reports zero model requests because the CLI handles the subscription on the manager. Account usage may include extra review requests outside the CLI's reported total.

The development host has matching Codex 0.172.0 clients in `/opt/sla-codex-0.172.0` and the pinned Pumpkin image, the default containerd socket and namespace `pumpkin`, a non-login `slaagent` account, a root-owned empty `/workspace` directory (the client's working directory), and `/var/lib/sla-agent-state` for isolated temporary homes. Keep the host `/workspace` empty. Run the manager from the trusted checkout and select the logged-in user's CLI home explicitly. Model inputs include task prompts, candidate code, tool output and evaluation feedback.

For a single approved round use the following command from the repository root.

```bash
sudo python3 -m sla.run --task anthropic-takehome --backend codex \
  --pumpkin-subscription --home-source "$HOME/.codex" \
  --workers 3 --steps 3 --iterations 1 --name pumpkin-terra-high-round1
```

The subscription mode requires a model available on that account. Runtime permissions are still subject to the account's managed requirements. In the SLA run directory verify `run_manifest.json`, `token_usage.json` and the nine `experiments/*/evaluation.json` files. Check the corresponding Pumpkin record in each worker's stderr for a finished workflow and deleted sandboxes.

### Long runs and recovery

For the 1000M subscription experiment, set `--pumpkin-effort medium` for the advisor and all three workers. The task's default limits of 120 hours and 1,000 rounds still apply. SLA checks time and token limits between batches, so an in-flight batch can finish after a limit is reached.

To reproduce the long run from scratch, start from the repository root with no other manager using the same workspaces.

```bash
sudo python3 -u -m sla.run --task anthropic-takehome --backend codex \
  --pumpkin-subscription --pumpkin-effort medium --home-source "$HOME/.codex" \
  --workers 3 --steps 3 --max-total-tokens 1000000000 \
  --name sla-pumpkin-terra-medium-1000m
```

If you start the long run as a transient systemd service that logs to the path below, closing SSH leaves it running, but a host reboot stops it. Check status and high-level progress with these commands.

```bash
systemctl is-active sla-pumpkin-terra-medium-1000m
sudo grep -E '^\[advisor epoch|^\[worker[0-9]+ experiment|^run complete' \
  /var/lib/sla-pumpkin/sla-pumpkin-terra-medium-1000m.log | tail -15
```

For recovery, first verify the former manager is stopped, containerd and BuildKit are active, and the previous run directory still contains its events, advisor rounds and candidates. Find the last fully completed advisor round from the experiment log. An advisor proposal by itself does not complete a round. For a normal full round expect three steps of three workers. Account for paused lanes if present.

Launch with the same model, effort, workers, steps and overall token cap, adding `--resume-from-run /absolute/path/to/previous/run --resume-after-round N` where N is the completed round number. A new run replays the saved events through N, reconstructs the lane and best candidates and token counters, then starts round N+1. It ignores subsequent partial work. Previously consumed subscription usage from discarded work is still charged. Specify remaining wall time with `--hours` to preserve a deadline across restarts. With no completed round, restart from the pinned baseline.
