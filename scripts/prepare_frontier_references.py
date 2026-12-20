#!/usr/bin/env python3
"""Download the public reference files the official Lua and libexpat tasks provide.

Both trees come straight from the pinned official v4 task images. Only the few
small layers that hold them are fetched (about 2 MB), anonymously and without
Docker, and every layer and the resulting tree are checked against a digest.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import sys
import tarfile
import tempfile
import urllib.request

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sla.tasks import load_task, tree_digest  # noqa: E402

REGISTRY = "https://ghcr.io"
# task -> (repository, directory inside the image, layers that write to it in order)
SOURCES = {
    "lua-native-compiler": (
        "proximal-labs/frontier-swe/lua-native-compiler",
        "reference",
        (
            "8f1d81cbad51aae564281d946bc62c04618b41d9f261f704f0989605c51cb5dd",
            "73563eb0d7126c0be7770b3578dfb19fdfc872c77a3e4fe0e6b07c09be8eb99c",
            "1c7e0495b1b3f1ee9b33964d434efd74fd56e70070757d5fc4a8725775b5a251",
            "64972320e64d77047ea6eca0f379e6ffe79cf6adee72ba62a2c7316b7f703bbb",
            "20e93041de0e254ae489faa64412ae3a6cd0205ec66f631508284f391fcac311",
            "408e5eaf5df58b09445838d5ca2d717d6ef1ce2f30295e090b5472ef126e8702",
            "e0f0b65d3bcfde42c6d1d03762b594daff4988dde3f62cdad9a63f4c8b9b9409",
            "66d442bc03a1dbea98801aeb660741d99632b71201fa64fa608b18aed77c6bf4",
        ),
    ),
    "libexpat-to-x86asm": (
        "proximal-labs/frontier-swe/libexpat-to-x86asm",
        "app/expat-src",
        ("dde8e1cb768f2de67f6ff81157dabe4a541bee971ae49e0d75c65948feef7ffb",),
    ),
}


def fetch_layer(repository: str, token: str, digest: str) -> bytes:
    request = urllib.request.Request(f"{REGISTRY}/v2/{repository}/blobs/sha256:{digest}")
    # Not forwarded when the registry redirects to its storage host.
    request.add_unredirected_header("Authorization", f"Bearer {token}")
    with urllib.request.urlopen(request, timeout=120) as response:
        data = response.read()
    if hashlib.sha256(data).hexdigest() != digest:
        raise RuntimeError(f"image layer digest mismatch: {digest}")
    return data


def apply_layer(data: bytes, prefix: str, destination: Path) -> None:
    """Apply one image layer's regular files and deletions below ``prefix``."""
    with tarfile.open(fileobj=io.BytesIO(data)) as archive:
        for member in archive:
            path = PurePosixPath(member.name)
            if not path.is_relative_to(prefix) or ".." in path.parts:
                continue
            target = destination / path.relative_to(prefix)
            if path.name.startswith(".wh."):
                target.with_name(path.name.removeprefix(".wh.")).unlink(missing_ok=True)
            elif member.isdir():
                target.mkdir(parents=True, exist_ok=True)
            elif member.isfile():
                target.parent.mkdir(parents=True, exist_ok=True)
                source = archive.extractfile(member)
                assert source is not None
                target.write_bytes(source.read())
                target.chmod(0o755 if member.mode & 0o111 else 0o644)
            else:
                raise RuntimeError(f"unexpected entry in image layer: {member.name}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tasks", nargs="*", metavar="TASK", help=f"default: {' '.join(SOURCES)}")
    args = parser.parse_args()
    if unknown := set(args.tasks) - set(SOURCES):
        parser.error(f"unknown task: {', '.join(sorted(unknown))}")
    for name in args.tasks or SOURCES:
        plugin = load_task(f"frontier-swe/{name}").plugin
        root = plugin.downloaded_reference_root(name)
        expected = plugin.REVIEWED_PUBLIC_REFERENCE_SHA256[name]
        if not root.exists():
            repository, prefix, layers = SOURCES[name]
            url = f"{REGISTRY}/token?scope=repository:{repository}:pull"
            with urllib.request.urlopen(url, timeout=60) as response:
                token = json.load(response)["token"]
            root.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(prefix=".reference-", dir=root.parent) as raw:
                staged = Path(raw) / "reference"
                staged.mkdir()
                for digest in layers:
                    apply_layer(fetch_layer(repository, token, digest), prefix, staged)
                if tree_digest(staged)[0] != expected:
                    raise RuntimeError(f"{name} reference digest mismatch")
                staged.chmod(0o755)
                staged.rename(root)
        # Never replace an existing tree; only confirm it is the reviewed one.
        elif tree_digest(root)[0] != expected:
            raise RuntimeError(f"{name} reference digest mismatch: {root}")
        print(f"{name}: {root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
