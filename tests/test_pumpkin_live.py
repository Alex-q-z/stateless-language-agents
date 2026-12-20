"""Opt-in, model-free end-to-end test with a real sandbox and Codex CLI."""

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
import re
import threading

import pytest

from sla import run, tasks

pytestmark = pytest.mark.skipif(
    os.environ.get("SLA_PUMPKIN_TEST") != "1", reason="needs root and local Pumpkin"
)

PROBE = r"""set -eu
test "$(id -u)" = 1000
test ! -e /root/.codex/auth.json
test ! -e "$CODEX_HOME/auth.json"
test ! -e /workspace/tests
test ! -e /workspace/evaluator
test ! -e /workspace/worker1
test ! -e /run/containerd/containerd.sock
test ! -e /var/lib/sla-pumpkin
test ! -w problem.py
test ! -w Readme.md
test ! -f scratch
test "$(ls /sys/class/net)" = lo
touch scratch
git diff --exit-code
rg -q "class KernelBuilder" perf_takehome.py
python3 - <<'PYTHON'
from pathlib import Path
file = Path("perf_takehome.py")
source = file.read_text()
lane, step = LANE_NUMBER, STEP_NUMBER
# Skip one more unused header load per step. A wrong snapshot fails here.
for i in range(3):
    for j in range(1, 4):
        marker = f"# lane {i}, step {j}"
        assert (marker in source) == (i == lane and j < step)
index = [0, 2, 3][step - 1]
loop = "for i, v in enumerate(init_vars):"
guard = f"if i == {index}:  # lane {lane}, step {step}\n                continue"
file.write_text(source.replace(loop, loop + "\n            " + guard, 1))
PYTHON
python3 perf_takehome.py Tests.test_kernel_cycles
echo isolation-ok
"""


class LocalResponses(BaseHTTPRequestHandler):
    """Only the model is scripted. Ask Codex to use its own shell tool."""

    def do_GET(self):
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(b'{"models":[]}')

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        assert self.headers["Authorization"] == "Bearer offline-test-only"
        assert body["reasoning"]["effort"] == "high"
        advisor = "Mini-epoch local trial:" not in json.dumps(body["input"])
        assert body["model"] == "gpt-5.5"
        outputs = [item for item in body["input"] if item["type"] == "function_call_output"]
        if not advisor and not outputs:
            prompt = json.dumps(body["input"])
            lane = re.search(r"Worker: worker([0-2])", prompt)[1]
            step = re.search(r"Mini-epoch local trial: ([1-3])/3", prompt)[1]
            probe = PROBE.replace("LANE_NUMBER", lane).replace("STEP_NUMBER", step)
            item = dict(type="function_call", id="fc_1", call_id="call_1",
                        name="exec_command", arguments=json.dumps({"cmd": probe, "yield_time_ms": 30000}))
        else:
            if advisor:
                text = "## PROPOSALS\n" + "".join(
                    f"### worker{i}\nREGIME: offline{i}\nExercise the public simulator.\n"
                    for i in range(3)
                )
            else:
                text = "probe passed" if "isolation-ok" in str(outputs[-1]["output"]) else "probe failed"
            item = dict(type="message", id="msg_1", role="assistant", status="completed",
                        content=[dict(type="output_text", text=text, annotations=[])])
        response = dict(id=f"resp_{len(outputs)}", model=body["model"], status="completed",
                        output=[item], usage=dict(input_tokens=100, output_tokens=20, total_tokens=120))
        events = [
            dict(type="response.created", response={**response, "status":"in_progress", "output":[]}),
            dict(type="response.output_item.added", output_index=0, item=item),
            dict(type="response.output_item.done", output_index=0, item=item),
            dict(type="response.completed", response=response),
        ]
        data = "".join(f"event: {e['type']}\ndata: {json.dumps(e)}\n\n" for e in events).encode()
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


def test_real_pumpkin_workers(tmp_path):
    task = tasks.load_task("anthropic-takehome")
    task.hook("preflight")(task)
    with ThreadingHTTPServer(("127.0.0.1", 0), LocalResponses) as server:
        threading.Thread(target=server.serve_forever, daemon=True).start()
        try:
            exercise(tmp_path, server.server_port)
        finally:
            server.shutdown()


def exercise(root, port):
    base = (tasks.ROOT / "pumpkin/containerd.toml").read_text()
    config = root / "pumpkin.toml"
    (root / "key").write_text("offline-test-only")
    config.write_text(base + f"""
[upstreams.test]
url = "http://127.0.0.1:{port}"
key_file = "key"
[[upstreams.test.models]]
name = "gpt-5.5"
upstream_name = "gpt-5.5"
""")
    assert run.main([
        "--task", "anthropic-takehome", "--backend", "codex",
        "--pumpkin-config", str(config), "--iterations", "1",
        "--runtime-root", str(root / "runtime"),
        "--workspace-root", str(root / "lanes"), "--runs-dir", str(root / "runs"),
        "--name", "offline-pumpkin",
    ]) == 0
    result, = (root / "runs").iterdir()
    usage = json.loads((result / "token_usage.json").read_text())
    assert usage["workers"]["total_tokens"] == 9 * 240
    assert usage["advisor"]["total_tokens"] == 120
    assert not list((root / "lanes").glob("*/scratch"))
    for index in range(9):
        experiment = result / "experiments" / f"{index+1:04d}"
        evaluation = json.loads((experiment / "evaluation.json").read_text())
        step = index // 3 + 1
        assert evaluation["success"] and evaluation["metric"] == 147734 - 2 * step
        assert "probe passed" in (experiment / f"worker{index%3}.txt").read_text()
        assert f"# lane {index%3}, step {step}" in (experiment / "candidate.patch").read_text()


def test_subscription_exec_server(tmp_path, monkeypatch):
    """Check real container identity and transport without a model or a login."""
    import base64
    import shutil
    import socket
    from urllib.parse import urlsplit
    from sla.agents import pumpkin_exec as bridge, pumpkin_subscription as sub

    task = tasks.load_task("anthropic-takehome")
    source = task.directory / "original_performance_takehome"
    for name in ("perf_takehome.py", "problem.py", "Readme.md"):
        shutil.copyfile(source / name, tmp_path / name)
    monkeypatch.chdir(tmp_path)

    def probe(auth, url, argv, prompt, timeout):
        addr = urlsplit(url)
        key = base64.b64encode(os.urandom(16)).decode()
        with socket.create_connection((addr.hostname, addr.port), timeout=15) as conn:
            conn.sendall((
                f"GET /?{addr.query} HTTP/1.1\r\nHost: {addr.netloc}\r\n"
                f"Connection: Upgrade\r\nUpgrade: websocket\r\nSec-WebSocket-Key: {key}\r\n"
                "Sec-WebSocket-Version: 13\r\n\r\n"
            ).encode())
            assert conn.recv(1024).startswith(b"HTTP/1.1 101")
        return 0

    monkeypatch.setattr(sub, "client", probe)
    command = [*bridge.EXEC_SERVER, "codex", "--model", "gpt-5.6-terra",
               "-c", 'model_reasoning_effort="medium"']
    assert sub.attempt(bridge.WORKFLOW / "containerd.toml", tmp_path / "unused", 60,
                       command, "") == 0
    assert (tmp_path / "perf_takehome.py").read_bytes() == (source / "perf_takehome.py").read_bytes()
