#!/usr/bin/env bash
# Fetch the four verifier suites from each evaluator's pinned upstream commit.
# Usage: scripts/sync_frontier_swe_tests.sh [--repo URL] [task ...]
# Default tasks: git-to-zig dart-haskell lua-native-compiler libexpat-to-x86asm
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
UPSTREAM="https://github.com/Proximal-Labs/frontier-swe.git"
if [[ "${1:-}" == "--help" || "${1:-}" == "-h" ]]; then
  sed -n '2,4p' "${BASH_SOURCE[0]}"
  exit 0
fi
if [[ "${1:-}" == "--repo" ]]; then
  UPSTREAM="${2:?--repo requires a URL}"
  shift 2
fi
if [[ "$#" -eq 0 ]]; then
  set -- git-to-zig dart-haskell lua-native-compiler libexpat-to-x86asm
fi
for task in "$@"; do
  case "$task" in
    git-to-zig|dart-haskell|lua-native-compiler|libexpat-to-x86asm) ;;
    *) echo "Unknown task: $task" >&2; exit 2 ;;
  esac
done
WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT
for task in "$@"; do
  task_dir="$task"
  [[ "$task" != "dart-haskell" ]] || task_dir="dart-style-haskell"
  evaluator="$REPO_ROOT/benchmarks/frontier-swe/$task/modal_eval.py"
  commit="$(python3 - "$evaluator" <<'PY'
import ast, sys
tree = ast.parse(open(sys.argv[1]).read())
for node in tree.body:
    if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "UPSTREAM_FRONTIER_SWE_COMMIT" for t in node.targets):
        print(ast.literal_eval(node.value))
        break
else:
    raise SystemExit("Evaluator is missing its pinned upstream commit")
PY
)"
  checkout="$WORK/$task"
  git init -q "$checkout"
  git -C "$checkout" remote add origin "$UPSTREAM"
  # Older Git (< 2.27) only allows --filter once the repo is marked partial.
  git -C "$checkout" config remote.origin.promisor true
  git -C "$checkout" config remote.origin.partialclonefilter blob:none
  git -C "$checkout" config extensions.partialClone origin
  git -C "$checkout" sparse-checkout init --cone
  git -C "$checkout" sparse-checkout set "tasks/$task_dir/tests"
  git -C "$checkout" fetch -q --filter=blob:none --depth 1 origin "$commit"
  git -C "$checkout" checkout -q FETCH_HEAD
  python3 - "$evaluator" "$checkout/tasks/$task_dir/tests" "$REPO_ROOT/benchmarks/frontier-swe/$task/tasks/$task_dir/tests" <<'PY'
import ast, hashlib, shutil, sys
from pathlib import Path
evaluator, source, destination = map(Path, sys.argv[1:])
if not source.is_dir() or not any(source.iterdir()):
    raise SystemExit(f"Missing upstream tests: {source}")
expected = None
for node in ast.parse(evaluator.read_text()).body:
    if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "EXPECTED_TESTS_DIGEST" for t in node.targets):
        expected = ast.literal_eval(node.value)
digest = hashlib.sha256()
for path in sorted(source.rglob("*")):
    if path.is_file():
        digest.update(b"F\0" + path.relative_to(source).as_posix().encode() + b"\0")
        digest.update(path.read_bytes())
if expected is not None and digest.hexdigest() != expected:
    raise SystemExit(f"Verifier digest mismatch for {evaluator.parent.name}; existing tests unchanged")
destination.parent.mkdir(parents=True, exist_ok=True)
if destination.exists():
    shutil.rmtree(destination)
shutil.copytree(source, destination)
print(f"{evaluator.parent.name}: synced pinned verifier" + ("; digest verified" if expected else "; upstream commit verified (no separate digest pin)"))
PY
done
