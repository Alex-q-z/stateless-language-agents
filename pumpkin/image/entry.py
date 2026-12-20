"""Run inside Pumpkin as the unprivileged agent. Only export a bounded file."""
import os
from pathlib import Path
import stat
import subprocess
import sys
import time

candidate = Path("perf_takehome.py")
os.environ["PATH"] = str(Path(sys.argv[1]).parent) + ":/usr/local/bin:/usr/bin:/bin"
os.environ.update(PYTHONHASHSEED="0", PYTHONDONTWRITEBYTECODE="1")
for args in (
    ["config", "--global", "--add", "safe.directory", "/workspace"],
    ["init", "-q"],
    ["config", "user.name", "SLA Worker"],
    ["config", "user.email", "sla-worker@invalid"],
    ["add", "--", "Readme.md", "problem.py", candidate.name],
    ["commit", "-q", "-m", "SLA lane baseline"],
):
    subprocess.run(["git", *args], check=True)

if "exec-server" in sys.argv[3:]:
    with subprocess.Popen(sys.argv[3:], stdin=subprocess.PIPE) as server:
        deadline = time.monotonic() + int(sys.argv[2]) + 20
        while not Path("/pumpkin/home/finish").exists():
            if server.poll() is not None:
                raise RuntimeError("exec-server exited early")
            if time.monotonic() > deadline:
                server.kill()
                raise RuntimeError("manager did not finish the attempt")
            time.sleep(0.2)
        server.terminate()
        server.wait(timeout=5)
        status = 0
else:
    try:
        status = subprocess.run(sys.argv[3:], timeout=int(sys.argv[2])).returncode
    except subprocess.TimeoutExpired:
        status = 124
fd = os.open(candidate, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
with os.fdopen(fd, "rb") as stream:
    info = os.fstat(fd)
    if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
        raise ValueError("candidate must be a single regular file")
    data = stream.read(1_000_000 + 1)
    if len(data) > 1_000_000:
        raise ValueError("oversized candidate")
Path("/pumpkin/out/perf_takehome.py").write_bytes(data)
sys.exit(status if status >= 0 else 128 - status)
