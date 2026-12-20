"""Pair an authenticated SLA Codex client with one isolated Pumpkin exec-server."""

from contextlib import contextmanager
import json
from pathlib import Path
import pwd
import secrets
import shutil
import socket
import socketserver
import subprocess
import sys
import tempfile
import threading
import time

from sla.agents import codex, pumpkin_exec as bridge

CODEX = Path("/opt/sla-codex-0.172.0")


def container_command(record: Path, mode: str) -> list[str]:
    # The pinned local provider uses <run id>.agent-0 for the only agent.
    return [
        "ctr", "-n", "pumpkin", "tasks", "exec", "--exec-id", secrets.token_hex(12),
        "--user", "1000:1000", "--cwd", "/workspace", record.name + ".agent-0",
        "/usr/local/bin/python3", "-I", "/opt/sla/relay.py", mode,
    ]


@contextmanager
def endpoint(record: Path):
    # Accept only this attempt's random WebSocket query on host loopback.
    token = secrets.token_urlsafe(32)
    connected = threading.Event()

    class Relay(socketserver.BaseRequestHandler):
        def handle(self):
            sock = self.request
            sock.settimeout(5)
            prefix = f"GET /?{token} ".encode()
            if sock.recv(len(prefix), socket.MSG_PEEK | socket.MSG_WAITALL) != prefix:
                return
            sock.settimeout(None)
            connected.set()
            subprocess.run(container_command(record, "relay"), stdin=sock, stdout=sock)

    with socketserver.ThreadingTCPServer(("127.0.0.1", 0), Relay) as server:
        server.daemon_threads = True
        threading.Thread(target=server.serve_forever, daemon=True).start()
        try:
            yield f"ws://127.0.0.1:{server.server_address[1]}/?{token}", connected
        finally:
            server.shutdown()


def client(auth: Path, url: str, argv: list[str], prompt: str, timeout: int) -> int:
    account = pwd.getpwnam(codex.DEFAULT_ISOLATION_USER)
    if not account.pw_uid:
        raise RuntimeError("Codex client requires an unprivileged account")
    with tempfile.TemporaryDirectory(dir="/var/lib/sla-agent-state") as tmp:
        home = Path(tmp)
        shutil.copyfile(auth, home / "auth.json")
        profile = codex._profile_text(worker=True).replace(
            'approval_policy = "never"', 'approval_policy = "on-request"\napprovals_reviewer = "auto_review"'
        ).replace('"danger-full-access"', '"workspace-write"')
        (home / "config.toml").write_text(profile + "\n[sandbox_workspace_write]\nexclude_slash_tmp = true\n[agents]\nenabled = false\n")
        (home / "tmp").mkdir()
        codex._chown_tree(home, account.pw_uid, account.pw_gid)
        proxy = codex.DomainAllowlistProxy()
        port = proxy.start()
        try:
            env = {
                "CODEX_HOME": tmp, "HOME": tmp, "TMPDIR": str(home / "tmp"),
                "USER": account.pw_name, "LANG": "C.UTF-8",
                "PATH": f"{CODEX}/bin:/usr/bin:/bin",
                "CODEX_EXEC_SERVER_URL": url,
                "HTTPS_PROXY": f"http://127.0.0.1:{port}",
                "HTTP_PROXY": f"http://127.0.0.1:{port}",
                "NO_PROXY": "127.0.0.1,localhost",
            }
            cmd = [str(codex.compile_landlock_helper()), "--isolate-ipc"]
            for path in ("/usr", "/etc", "/proc", "/sys", "/dev/random", "/dev/urandom", "/workspace", str(CODEX)):
                cmd.extend(["--ro", path])
            for path in (tmp, "/dev/null", "/dev/zero"):
                cmd.extend(["--rw", path])
            cmd.extend(["--connect-port", str(port), "--connect-port", url.split(":")[2].split("/")[0],
                        "--bind-port", "0", "--", *argv])
            result = subprocess.run(
                cmd, input=prompt, text=True, timeout=timeout, env=env, cwd="/workspace",
                user=account.pw_uid, group=account.pw_gid, extra_groups=[],
            )
            return result.returncode
        except subprocess.TimeoutExpired:
            return 124
        finally:
            proxy.stop()


def verify_worker(record: Path) -> None:
    """Only attach to the intended, unprivileged, offline Pumpkin executor."""
    info = json.loads((record / "agents/worker/sandbox.json").read_text())
    providers = json.loads((record / "provider.json").read_text())["providers"]
    report = providers["local"]["report"]
    role = json.loads((record / "ir.json").read_text())["roles"][0]
    agent = role["runtime"]["agent"]
    command = agent["command"]
    if (
        info["provider"] != "local"
        or info["id"] != record.name + ".agent-0"
        or report["runtime"] != "containerd"
        or report["namespace"] != "pumpkin"
        or report["socket"] != "/run/containerd/containerd.sock"
        or role["name"] != "worker"
        or role["user"] != {"uid": 1000, "gid": 1000}
        or role.get("assets") or agent.get("egress") or agent.get("grants")
        or command["cwd"] != "/workspace"
        or command["argv"][5:] != [
            *bridge.EXEC_SERVER, "codex", "exec-server", "--listen", "ws://127.0.0.1:11455",
        ]
    ):
        raise RuntimeError("Pumpkin worker isolation check failed")


def attempt(config: Path, auth: Path, timeout: int, argv: list[str], prompt: str) -> int:
    bridge.check_install(config, subscription=True)
    bridge.RECORDS.mkdir(mode=0o700, exist_ok=True)
    runs = Path(tempfile.mkdtemp(dir=bridge.RECORDS, prefix="subscription-"))
    pumpkin = str(bridge.INSTALL / "pumpkin")
    with tempfile.TemporaryDirectory(dir=bridge.INSTALL) as tmp:
        task = Path(tmp)
        bridge.stage(task, argv, "", timeout, subscription=True)
        launch = subprocess.run([
            pumpkin, "run", str(task / "task.star"), "--config", str(config), "--runs", str(runs),
        ], cwd=bridge.INSTALL, stdout=subprocess.PIPE, text=True, check=True)
        record = runs / launch.stdout.strip()
        if record.parent != runs or not record.is_dir():
            raise RuntimeError(f"missing Pumpkin record under {runs}")
        print(f"Pumpkin record: {record}", file=sys.stderr, flush=True)
        try:
            for _ in range(150):
                if (record / "outcome.json").exists():
                    raise RuntimeError("exec-server exited during startup")
                if (record / "agents/worker/sandbox.json").exists():
                    break
                time.sleep(0.2)
            else:
                raise RuntimeError("timed out waiting for Pumpkin worker")
            verify_worker(record)
            with endpoint(record) as (url, connected):
                status = client(auth, url, argv[len(bridge.EXEC_SERVER):], prompt, timeout)
                if not connected.is_set():
                    raise RuntimeError("Codex never connected to the Pumpkin exec-server")
            subprocess.run(container_command(record, "finish"), check=True, timeout=10)
            subprocess.run([pumpkin, "wait", "--runs", str(runs), record.name],
                           cwd=bridge.INSTALL, stdout=sys.stderr, timeout=60, check=True)
            return bridge.collect(record) or status
        finally:
            if not (record / "outcome.json").exists():
                subprocess.run([pumpkin, "cancel", "--runs", str(runs), record.name],
                               cwd=bridge.INSTALL, stdout=sys.stderr, timeout=60)
