"""Stage the pinned public LWE task from a Frontier-CS checkout."""
import argparse
import hashlib
from pathlib import Path
import shutil
import subprocess

HERE = Path(__file__).resolve().parents[1] / "benchmarks/frontier-cs/lwe-structured-recovery"
COMMIT = "15ce5cc28f69a79bc3555bc4c8de65424360b77f"
PROBLEM = "2.0/problems/lwe_structured_recovery"
CATALOG = "318f32b68e8a30c6bcd5867c89eb10d87a5472614401f4e6df0f55356cdc98a6"
PUBLIC_FILES = """catalog.jsonl catalog.sha256 lwe_instance.py
lwe_challenge/__init__.py lwe_challenge/evaluator_core.py lwe_challenge/ledger.py
lwe_challenge/matrix.py lwe_challenge/schema.py lwe_challenge/shake.py
lwe_challenge/strict_json.py lwe_challenge/submission.py lwe_challenge/verification.py""".split()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    source = parser.parse_args().source.resolve()
    files = ["readme", "evaluator.py", "harbor/app/add_solution.py", "harbor/app/solution.json"]
    files += ["harbor/app/public/" + name for name in PUBLIC_FILES]
    contents = {name: subprocess.check_output(
        ["git", "-C", str(source), "show", f"{COMMIT}:{PROBLEM}/{name}"]
    ) for name in files}
    if hashlib.sha256(contents["harbor/app/public/catalog.jsonl"]).hexdigest() != CATALOG:
        raise RuntimeError("Public catalog digest mismatch")
    if hashlib.sha256(contents["harbor/app/solution.json"]).hexdigest() != "8f42cea9ad1d68c3b3a9dff9a5fc50849142d779e7d20bcaa34dabb765fb601d":
        raise RuntimeError("Upstream seed is not the pinned empty ledger")
    for name, data in contents.items():
        target = HERE / "task" / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
    workspace = HERE / "workspace"
    shutil.copytree(HERE / "task/harbor/app/public", workspace / "public", dirs_exist_ok=True)
    shutil.copy2(HERE / "task/harbor/app/add_solution.py", workspace / "add_solution.py")
    (workspace / "problem.md").write_bytes(contents["readme"])
    print("Prepared Structured-LWE public assets; solution.json is unchanged.")


if __name__ == "__main__":
    main()
