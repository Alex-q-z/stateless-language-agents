"""One fresh SLA attempt, with only the public workspace and a model route."""

load("@pumpkin//harness/codex/codex.star", "codex")
load("//final.star", "finish")
load("//inputs.star", "ARGV", "CANDIDATE", "EFFORT", "MODEL", "PROMPT", "SUBSCRIPTION", "TIMEOUT")

base = image("Dockerfile", context = "//image")
worker = codex(
    base,
    model = MODEL,
    effort = EFFORT,
    tools = "native",
    catalog_entry = None,
    workspace = "/workspace",
    prompt = PROMPT,
    finalize_grace_seconds = 0,
)
agent = worker["runtime"]["agent"]
command = agent["command"]
argv = ["python3", "-I", "/opt/sla/entry.py", command["argv"][0], str(TIMEOUT)] + ARGV
workflow(
    name = "sla/anthropic-takehome",
    # Reserve time to export a changed checkpoint after the CLI timeout.
    deadline_seconds = TIMEOUT + (35 if SUBSCRIPTION else 15),
    roles = [
        {
            "name": "worker",
            "image": worker["image"],
            "user": {"uid": 1000, "gid": 1000},
            "needs": {"cpu_millis": 2000, "memory_bytes": 4 * GiB},
            "runtime": {"agent": agent | {
                "command": command | {"argv": argv},
                "prepend_grant_help": False,
                "egress": {} if SUBSCRIPTION else agent["egress"],
                "files": agent["files"] + [{"path": "/workspace/perf_takehome.py", "mode": "0600", "content": CANDIDATE}],
                "grants": [],
            }},
        },
        {
            "name": "receipt",
            "image": base,
            "user": {"uid": 65532, "gid": 65532},
            "needs": {"cpu_millis": 500, "memory_bytes": 256 * MiB},
            "runtime": {"target": {"cwd": "/pumpkin/home"}},
        },
    ],
    final = {"target": "receipt", "body": finish, "payload_max_bytes": 1 * KiB, "timeout_seconds": 30},
)
