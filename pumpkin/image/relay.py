"""Carry one manager-initiated connection to this worker's loopback exec server."""

import os
import select
import socket
import sys
import time
from pathlib import Path

if sys.argv[1] == "finish":
    Path("/pumpkin/home/finish").touch()
    sys.exit(0)

for attempt in range(100):
    try:
        conn = socket.create_connection(("127.0.0.1", 11455), timeout=1)
        break
    except ConnectionRefusedError:
        time.sleep(0.1)
else:
    sys.exit("exec server unavailable")

with conn:
    conn.settimeout(None)
    while True:
        ready, _, _ = select.select([0, conn], [], [])
        for source in ready:
            data = os.read(0, 65536) if source == 0 else conn.recv(65536)
            if not data:
                sys.exit(0)
            if source == 0:
                conn.sendall(data)
            else:
                sys.stdout.buffer.write(data)
                sys.stdout.buffer.flush()
