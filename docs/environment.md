# Minimal environment

Run from the repository root. Native workers require Linux x86-64, Python 3.11+
(use a current patch release), `uv`, Git, GCC, and the selected `codex` or
`claude` CLI installed and authenticated on your `PATH`. Run experiments as the
same user that owns those credentials.

```bash
uv sync
uv run python scripts/check_environment.py --backend codex
# Or:
uv run python scripts/check_environment.py --backend claude
```

The check compiles the native helper and probes the actual sandbox; it does
not call a model or modify login state. Check the selected CLI's login separately.
Anthropic take-home evaluates locally and needs no Modal account.

Ordinary users need Landlock ABI 4+, Bubblewrap with `--disable-userns`, and
permission to create unprivileged user, PID, mount, IPC, and UTS namespaces.
The checker reports the host's actual probe error. Installing Bubblewrap alone
cannot enable namespaces blocked by the host/container policy. Root launches
use the existing separate-UID backend and need `setpriv` and a non-root
`slaagent` account.
No setup script installs system packages or creates accounts.

Anthropic take-home's sealed evaluator requires a root manager for its chroot
and privilege drop; that boundary is preserved in this minimal repository.
Use the ordinary-user workflow for Frontier tasks. For Anthropic on a new
host, an administrator can provision the worker account once:

```bash
useradd --system --create-home --shell /bin/bash slaagent
```

Then run Anthropic from a root shell with the selected CLI installed and
authenticated for the manager. The host check reports a clear failure for
non-root Anthropic runs. A root check does not need Bubblewrap; its workers
run under the separate non-root account with the existing Landlock policy.

Keep mutable workspace and runtime directories on the same filesystem because
workers share public references using hard links. Ordinary-user credential state
lives under `${XDG_STATE_HOME:-$HOME/.local/state}/sla/agent-state`; it is not
an experiment output. The runtime cache is under
`${XDG_CACHE_HOME:-$HOME/.cache}/sla/native`.

## Frontier SWE

The four Frontier tasks use native local workers and remote Modal scoring.
Install the optional client, authenticate it once, fetch verifier fixtures, and
deploy each evaluator you will use:

```bash
uv sync --extra frontier-swe
uv run --extra frontier-swe modal setup
scripts/sync_frontier_swe_tests.sh
uv run --extra frontier-swe modal deploy benchmarks/frontier-swe/git-to-zig/modal_eval.py
uv run --extra frontier-swe modal deploy benchmarks/frontier-swe/lua-native-compiler/modal_eval.py
uv run --extra frontier-swe modal deploy benchmarks/frontier-swe/libexpat-to-x86asm/modal_eval.py
uv run --extra frontier-swe modal deploy benchmarks/frontier-swe/dart-haskell/modal_eval.py
```

The sync script accepts individual task names. It fetches only the verifier
subtrees at the commits pinned by `modal_eval.py`; Git and Dart also verify their
existing content digest pins before replacing local files. Lua and libexpat
retain their upstream commit pins without adding a new digest. Fetched tests
are ignored by Git and remain manager/evaluator assets. Official scoring uses
the task images, pinned by digest, including their own build dependencies.

Redeploy an evaluator after its `modal_eval.py` changes.

### Lua and libexpat

```bash
uv run python scripts/prepare_frontier_references.py
```

The script downloads the reference files the official images give the agent and
checks their digests: the Lua interpreter, headers and two static libraries, and
the libexpat 2.6.4 source. It needs no Docker or login and installs under
`~/.cache/sla/frontier-public`. Set `SLA_FRONTIER_SWE_LUA_PUBLIC_ROOT` or
`SLA_FRONTIER_SWE_EXPAT_PUBLIC_ROOT` to use another location.

**Lua.** Provide the normal C/C++ build tools (`gcc`, `g++`, `make`, binutils).
The official `lua` needs glibc 2.34 or newer and `libreadline.so.8`, for example
Ubuntu 22.04. SLA refuses to start the task on a host that cannot run it.

**libexpat.** The official image removes the C compiler, Python and libexpat, so
that the port has to be written in assembly. SLA reproduces this for the worker:
it can run only the host programs named in
`benchmarks/frontier-swe/libexpat-to-x86asm/official_commands.txt`, and cannot
read any other compiler, Python or libexpat on the host. Install `nasm`,
binutils, `make` and `strace`. The evaluator builds each submission as an
unprivileged user that cannot read the hidden tests or a compiler, in a fresh
container.

### Git to Zig

```bash
uv run python scripts/prepare_git_to_zig.py
```

Copy the two printed `export` commands into the shell that launches SLA. The
script fetches the [public Git source at the pinned Frontier commit](https://github.com/Proximal-Labs/frontier-swe/tree/111464af7933002a9192240798cbcf65d2790296/tasks/git-to-zig/environment/git-src)
and Zig 0.14.0. It checks the reviewed source-tree digest and Zig archive SHA-256,
then installs the source under your cache directory and Zig under
`~/.local/share/sla/toolchains`, or `/opt/sla/toolchains` when run as root, because
the separate worker account cannot enter root's home. Existing installations are
validated and reused; a mismatched existing directory is not overwritten.

On an already provisioned host, skip downloading and select the reviewed assets:

```bash
export SLA_FRONTIER_SWE_GIT_PUBLIC_ROOT=/opt/frontier-public/git-2.47.0-v4
export SLA_FRONTIER_SWE_GIT_ZIG_ROOT=/opt/zig-linux-x86_64-0.14.0
```

### Dart to Haskell

Dart requires GHC 9.6.7, cabal-install 3.14.1.1 and the exact 32-package offline
store from the pinned v4 image. Installing arbitrary current Haskell packages
does not reproduce its package-ID digest.

On a fresh host, the following optional setup needs Docker access and several
GB of disk space. Docker is used only to pull the image and copy its public
compiler/package directories; the container is never started and Docker is not
needed for experiments afterwards.

```bash
uv run python scripts/prepare_dart_toolchain.py
```

Copy its printed `export SLA_FRONTIER_SWE_DART_TOOLCHAIN_ROOT=...` into your
experiment shell. The script pins the same image digest as `modal_eval.py`,
relocates GHC launchers and Cabal package metadata, rebuilds package caches,
checks both tool versions and the reviewed package-set digest, and runs an
offline package smoke check. It copies no task solution, verifier, or login
configuration. Source paths match the pinned image's GHC installation and
[public Cabal setup](https://github.com/Proximal-Labs/frontier-swe/blob/111464af7933002a9192240798cbcf65d2790296/tasks/dart-style-haskell/environment/Dockerfile).

The copied Linux compiler still needs host C development tools and libraries:
GCC/binutils, GNU Make, libc development headers, GMP, libffi, NUMA, terminfo,
and zlib development libraries. On Debian/Ubuntu these are provided by
`build-essential libgmp-dev libffi-dev libnuma-dev libtinfo-dev zlib1g-dev`.

An already provisioned host can reuse its existing installation:

```bash
export SLA_FRONTIER_SWE_DART_TOOLCHAIN_ROOT=/workspace/.frontier-toolchains/ghc-9.6.7
uv run python scripts/prepare_dart_toolchain.py --root "$SLA_FRONTIER_SWE_DART_TOOLCHAIN_ROOT"
```

The existing directory is checked and left unchanged. Do not simply move a
prepared toolchain: GHC wrappers and package metadata contain absolute paths.

After provisioning the tasks you need:

```bash
uv run --extra frontier-swe python scripts/check_environment.py --task all --backend codex
# Or check just one task:
uv run --extra frontier-swe python scripts/check_environment.py --task dart-haskell --backend claude
```

These checks verify native prerequisites and reviewed public assets; they do not
authenticate to providers, query deployed evaluators, or spend model tokens.

## Frontier-CS 2

Structured-LWE needs NumPy/SciPy, `fplll-tools`, and the pinned public task assets.
Prepare them before using the LWE command in `commands.md`:

```bash
sudo apt-get install fplll-tools python3-numpy python3-scipy tmux
git clone --filter=blob:none --no-checkout https://github.com/FrontierCS/Frontier-CS.git /tmp/Frontier-CS
git -C /tmp/Frontier-CS fetch origin 15ce5cc28f69a79bc3555bc4c8de65424360b77f
python3 scripts/prepare_lwe.py /tmp/Frontier-CS
```

For SSH runs, start `tmux new -s sla-lwe`, then run the LWE command with
`> sla-lwe.log 2>&1` appended. SLA also saves run artifacts under `runs/`.
