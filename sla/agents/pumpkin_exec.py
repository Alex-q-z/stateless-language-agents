"""Trusted manager-side CLI bridge. Runs with -I in a single SLA lane."""

import json
import os
from pathlib import Path
import shutil
import stat
import subprocess
import sys
import tempfile
import tomllib
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[2]
WORKFLOW = ROOT / "pumpkin"
PIN = WORKFLOW / ".pumpkinversion"
INSTALL = Path("/var/lib/sla-pumpkin")
RECORDS = INSTALL / "records"
CANDIDATE = "perf_takehome.py"
FILESYSTEM = (
    "sla-landlock-exec-worker",
    "--ro", "/usr", "--ro", "/etc", "--ro", "/proc", "--ro", "/sys",
    "--ro", "/dev/random", "--ro", "/dev/urandom", "--ro", "/harness",
    "--rw", "/workspace", "--rw", "/pumpkin/home", "--rw", "/tmp",
    "--rw", "/dev/null", "--rw", "/dev/zero",
)
LANDLOCK = (*FILESYSTEM, "--connect-port", "11235", "--")
EXEC_SERVER = (*FILESYSTEM, "--bind-port", "0", "--bind-port", "11455", "--")


def check_install(config: Path, *, subscription: bool = False) -> None:
    if os.geteuid() != 0:
        raise RuntimeError("Anthropic's sealed evaluator needs a root manager")
    if not os.access(INSTALL / "pumpkin", os.X_OK) or (
        (INSTALL / ".pumpkinversion").read_bytes() != PIN.read_bytes()
    ):
        raise RuntimeError(f"install the pinned Pumpkin launcher in {INSTALL}")
    if subscription:
        if config != (WORKFLOW / "containerd.toml").resolve():
            raise ValueError("subscription requires local containerd")
    else:
        model_route(config)


def model_route(config: Path) -> tuple[str, Path]:
    settings = tomllib.loads(config.read_text())
    providers = settings.get("providers", {})
    if settings.get("controllers") or not providers or any(
        set(provider) != {"containerd"} for provider in providers.values()
    ):
        raise ValueError("SLA Pumpkin requires a local containerd config")
    routes = [
        (upstream, model)
        for upstream in settings.get("upstreams", {}).values()
        for model in upstream.get("models", [])
        if model.get("name") == "gpt-5.5"
    ]
    if len(routes) != 1 or routes[0][1].get("upstream_name") != "gpt-5.5":
        raise ValueError("configure exactly one gpt-5.5 upstream without a model alias")
    upstream, _ = routes[0]
    url = upstream.get("url", "").rstrip("/")
    parsed = urlsplit(url)
    local = parsed.scheme == "http" and parsed.hostname in ("127.0.0.1", "::1")
    if (parsed.scheme != "https" and not local) or not parsed.hostname or (
        parsed.username is not None or parsed.query or parsed.fragment
    ):
        raise ValueError("expected HTTPS or loopback HTTP without credentials, query or fragment")
    key = config.parent / upstream.get("key_file", "")
    if not key.is_file() or not key.stat().st_size:
        raise ValueError(f"missing or empty Pumpkin upstream key file: {key}")
    return url, key


def stage(directory: Path, argv: list[str], prompt: str, timeout: int, *, subscription: bool = False) -> None:
    launcher = EXEC_SERVER if subscription else LANDLOCK
    if tuple(argv[:len(launcher) + 1]) != (*launcher, "codex"):
        raise ValueError("expected the Landlocked Codex worker command")
    for name in ("PUMPKIN.star", "task.star", "final.star"):
        shutil.copyfile(WORKFLOW / name, directory / name)
    image = directory / "image"
    image.mkdir()
    for name in ("Dockerfile", "entry.py"):
        shutil.copyfile(WORKFLOW / "image" / name, image / name)
    shutil.copyfile(WORKFLOW / "image/relay.py", image / "relay.py")
    shutil.copyfile(ROOT / "sla/landlock_exec.c", image / "landlock_exec.c")
    for name in ("problem.py", "Readme.md"):
        shutil.copyfile(name, image / name)
    # Only these literals vary between attempts. They are never Dockerfile
    # input, command-line flags on the host, or interpolated into shell code.
    command = argv
    if subscription:
        command = [*EXEC_SERVER, "codex",
                   "exec-server", "--listen", "ws://127.0.0.1:11455"]
    effort = next((part.split("=", 1)[1].strip('"') for part in argv
                   if part.startswith("model_reasoning_effort=")), "high")
    if effort not in ("medium", "high"):
        raise ValueError("unsupported reasoning effort")
    inputs = {
        "EFFORT": effort,
        "MODEL": argv[argv.index("--model") + 1],
        "ARGV": command, "TIMEOUT": timeout,
        "PROMPT": prompt, "CANDIDATE": Path(CANDIDATE).read_text(),
    }
    (directory / "inputs.star").write_text(f"SUBSCRIPTION = {subscription}\n" + "".join(
        f"{key} = {json.dumps(value, ensure_ascii=False)}\n" for key, value in inputs.items()
    ))


def collect(record: Path) -> int:
    outcome = json.loads((record / "outcome.json").read_text())
    agent = record / "agents/worker"
    for suffix, stream in (("stdout", sys.stdout), ("stderr", sys.stderr)):
        path = agent / "log" / f"command.{suffix}"
        if path.is_file():
            log = path.read_text(errors="replace")
            if suffix == "stderr":
                log = log.replace("SLA_AGENT_USAGE_JSON=", "[worker usage] ")
            stream.write(log)
    usage = outcome.get("usage", {})
    # Codex may not produce its last JSON event on timeout. Use driver
    # accounting whenever it has usage for the routed Responses requests.
    tokens = usage.get("tokens", {})
    if tokens.get("responses"):
        payload = {
            "source": "pumpkin:responses",
            "input_tokens": tokens["input"],
            "output_tokens": tokens["output"],
            "cached_input_tokens": tokens.get("cached", 0),
            "reasoning_output_tokens": tokens.get("reasoning", 0),
        }
        print("\nSLA_AGENT_USAGE_JSON=" + json.dumps(payload), file=sys.stderr)
    if any(place.get("undeleted") for place in usage.get("sandboxes", [])):
        raise RuntimeError("Pumpkin could not remove all sandboxes")
    if outcome["state"] != "finished" or outcome["verdict"]["kind"] != "returned":
        raise RuntimeError("Pumpkin did not finish successfully")
    worker, = outcome["agents"]
    end = worker["work_end"]
    if worker["role"] != "worker" or end["kind"] != "agent_exited":
        raise RuntimeError(f"worker did not exit normally: {end}")
    code = end["status"]["code"]
    exported = agent / "out" / CANDIDATE
    info = exported.lstat()
    if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or info.st_size > 1_000_000:
        raise ValueError("invalid Pumpkin candidate file")
    data = exported.read_bytes()
    data.decode("utf-8")
    # Preserve SLA's changed-checkpoint-on-nonzero policy. Only the sealed
    # evaluator may assign a metric, including for successful CLI exits.
    with tempfile.NamedTemporaryFile(dir=".", delete=False) as f:
        f.write(data)
    os.replace(f.name, CANDIDATE)
    return code


def main() -> int:
    config = Path(sys.argv[1])
    timeout = int(sys.argv[2])
    prompt = sys.stdin.read()
    if sys.argv[3] == "--subscription":
        sys.path.insert(0, str(ROOT))
        from sla.agents.pumpkin_subscription import attempt
        return attempt(config, Path(sys.argv[4]), timeout, sys.argv[5:], prompt)
    check_install(config)
    RECORDS.mkdir(mode=0o700, exist_ok=True)
    runs = Path(tempfile.mkdtemp(dir=RECORDS, prefix="attempt-"))
    with tempfile.TemporaryDirectory(dir=INSTALL) as tmp:
        task = Path(tmp)
        stage(task, sys.argv[3:], prompt, timeout)
        result = subprocess.run([
            str(INSTALL / "pumpkin"), "run", str(task / "task.star"),
            "--config", str(config), "--runs", str(runs), "--wait",
        ], cwd=INSTALL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        records = list(runs.glob("*/outcome.json"))
        if len(records) != 1:
            raise RuntimeError(f"Pumpkin run failed: {result.stdout[-3000:]}")
        record = records[0].parent
        print(f"Pumpkin record: {record}", file=sys.stderr)
        if result.returncode:
            print(result.stdout[-1500:], file=sys.stderr)
        return collect(record)


if __name__ == "__main__":
    sys.exit(main())
