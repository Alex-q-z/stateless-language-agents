"""Setup regression checks without network, Docker, credentials, or model calls."""
from __future__ import annotations

import hashlib
import importlib.util
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]


def load_script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class EnvironmentSetupTests(unittest.TestCase):
    def test_dart_relocation_preserves_binary_and_rewrites_paths(self):
        module = load_script("prepare_dart_toolchain")
        with tempfile.TemporaryDirectory() as raw:
            base = Path(raw)
            staging = base / "staging"
            staging.mkdir()
            destination = base / "installed"
            launcher = staging / "ghc"
            launcher.write_text('#!/bin/sh\nexec /opt/ghc/9.6.7/lib/ghc "$@"\n')
            config = staging / "package.conf"
            config.write_text("library-dirs: /root/.local/state/cabal/store/ghc-9.6.7/heap/lib\n")
            binary = staging / "binary"
            binary.write_bytes(b"ELF\0/opt/ghc/9.6.7")
            link = staging / "link"
            link.symlink_to("/opt/ghc/9.6.7/bin/ghc")
            module.relocate(staging, destination)
            self.assertIn(str(destination / "lib/ghc"), launcher.read_text())
            self.assertIn(str(destination / "cabal/store/ghc-9.6.7/heap/lib"), config.read_text())
            self.assertEqual(binary.read_bytes(), b"ELF\0/opt/ghc/9.6.7")
            self.assertEqual(link.readlink(), destination / "bin/ghc")

    def test_fixture_sync_validates_before_replacing_existing_tests(self):
        with tempfile.TemporaryDirectory() as raw:
            base = Path(raw)
            upstream = base / "upstream"
            upstream.mkdir()
            tests = upstream / "tasks/git-to-zig/tests"
            tests.mkdir(parents=True)
            (tests / "test.sh").write_text("#!/bin/sh\nexit 0\n")
            for arguments in (["init", "-q"], ["add", "."], ["-c", "user.name=Fixture", "-c", "user.email=fixture@example.invalid", "commit", "-qm", "fixture"]):
                subprocess.run(["git", "-C", str(upstream), *arguments], check=True)
            commit = subprocess.check_output(["git", "-C", str(upstream), "rev-parse", "HEAD"], text=True).strip()
            repository = base / "clone"
            scripts = repository / "scripts"
            scripts.mkdir(parents=True)
            script = scripts / "sync_frontier_swe_tests.sh"
            shutil.copyfile(ROOT / "scripts" / script.name, script)
            task = repository / "benchmarks/frontier-swe/git-to-zig"
            destination = task / "tasks/git-to-zig/tests"
            destination.mkdir(parents=True)
            (destination / "sentinel").write_text("keep until verified")
            evaluator = task / "modal_eval.py"
            def set_digest(digest):
                evaluator.write_text(f'UPSTREAM_FRONTIER_SWE_COMMIT = "{commit}"\nEXPECTED_TESTS_DIGEST = "{digest}"\n')
            command = ["bash", str(script), "--repo", str(upstream), "git-to-zig"]
            set_digest("0" * 64)
            rejected = subprocess.run(command, capture_output=True, text=True)
            self.assertNotEqual(rejected.returncode, 0)
            self.assertIn("digest mismatch", rejected.stderr)
            self.assertTrue((destination / "sentinel").is_file())
            digest = hashlib.sha256(b"F\0test.sh\0" + (tests / "test.sh").read_bytes()).hexdigest()
            set_digest(digest)
            accepted = subprocess.run(command, capture_output=True, text=True)
            self.assertEqual(accepted.returncode, 0, accepted.stderr)
            self.assertEqual((destination / "test.sh").read_bytes(), (tests / "test.sh").read_bytes())
            self.assertFalse((destination / "sentinel").exists())


if __name__ == "__main__":
    unittest.main()
