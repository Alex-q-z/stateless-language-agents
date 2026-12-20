```bash
# Run from this repository's root. Every command uses the paper's protocol:
# 1 advisor + 3 workers, 3 worker steps per advisor round. Token caps,
# wall-clock caps, and iteration limits come from each task's task.toml.

# Anthropic take-home / SLA / GPT-5.5 high
uv run python -m sla.run --task anthropic-takehome --backend codex

# Anthropic take-home / SLA / Claude Opus 4.8 high
uv run python -m sla.run --task anthropic-takehome --backend claude

# Git-to-Zig / SLA / GPT-5.5 high
uv run --extra frontier-swe python -m sla.run --task frontier-swe/git-to-zig --backend codex

# Git-to-Zig / SLA / Claude Opus 4.8 high
uv run --extra frontier-swe python -m sla.run --task frontier-swe/git-to-zig --backend claude

# Lua Native Compiler / SLA / GPT-5.5 high
uv run --extra frontier-swe python -m sla.run --task frontier-swe/lua-native-compiler --backend codex

# Lua Native Compiler / SLA / Claude Opus 4.8 high
uv run --extra frontier-swe python -m sla.run --task frontier-swe/lua-native-compiler --backend claude

# Libexpat-to-x86asm / SLA / GPT-5.5 high
uv run --extra frontier-swe python -m sla.run --task frontier-swe/libexpat-to-x86asm --backend codex

# Libexpat-to-x86asm / SLA / Claude Opus 4.8 high
uv run --extra frontier-swe python -m sla.run --task frontier-swe/libexpat-to-x86asm --backend claude

# Dart-to-Haskell / SLA / GPT-5.5 high
uv run --extra frontier-swe python -m sla.run --task frontier-swe/dart-haskell --backend codex

# Dart-to-Haskell / SLA / Claude Opus 4.8 high
uv run --extra frontier-swe python -m sla.run --task frontier-swe/dart-haskell --backend claude

# Frontier-CS 2 Structured-LWE / SLA / GPT-5.5 high
uv run python -m sla.run --task frontier-cs/lwe-structured-recovery --backend codex

# SOL-ExecBench Add + RMSNorm / SLA / GPT-5.5 high
uv run --extra sol-execbench python -m sla.run --task sol-execbench/add-rmsnorm --backend codex

# SOL-ExecBench Add + RMSNorm / SLA / Claude Opus 4.8 high (300M tokens / 36 h)
uv run --extra sol-execbench python -m sla.run --task sol-execbench/add-rmsnorm --backend claude --max-total-tokens 300000000 --hours 36

# SOL-ExecBench Attention backward / SLA / GPT-5.5 high
uv run --extra sol-execbench python -m sla.run --task sol-execbench/attn-bwd --backend codex

# SOL-ExecBench Attention backward / SLA / Claude Opus 4.8 high (300M tokens / 36 h)
uv run --extra sol-execbench python -m sla.run --task sol-execbench/attn-bwd --backend claude --max-total-tokens 300000000 --hours 36

# SOL-ExecBench MoE sort / SLA / GPT-5.5 high
uv run --extra sol-execbench python -m sla.run --task sol-execbench/moe-sort --backend codex

# SOL-ExecBench MoE sort / SLA / Claude Opus 4.8 high (300M tokens / 36 h)
uv run --extra sol-execbench python -m sla.run --task sol-execbench/moe-sort --backend claude --max-total-tokens 300000000 --hours 36
```
