# python:3.14-trixie includes Git, GCC, and the static C runtime.
FROM python@sha256:40c1ebb9cd00eeb3d5d741f460f7dadeda104d878ea6ee80d3168273e37096f5
COPY landlock_exec.c /opt/sla/landlock_exec.c
RUN gcc -std=c11 -O2 -Wall -Wextra -Werror /opt/sla/landlock_exec.c -o /usr/local/bin/sla-landlock-exec-worker && mkdir -m 1777 /workspace
COPY problem.py Readme.md /workspace/
COPY entry.py relay.py /opt/sla/
# The remote login shell resets PATH. Use the pinned Codex layer’s ripgrep.
RUN chmod 0444 /workspace/problem.py /workspace/Readme.md \
    && ln -s /harness/codex-0.172.0/codex-path/rg /usr/bin/rg
