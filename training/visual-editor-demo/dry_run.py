"""Dry-run the visual-editor-demo notebooks end-to-end with a fake S3 backend.

Loads each notebook, executes its code cells in order (skipping %pip magics),
with boto3 patched to an in-memory object store - simulating the S3 handoff
between Elyra nodes. Prints per-node status and the final metrics.
"""

import json
import os
from pathlib import Path

os.environ.setdefault("AWS_ACCESS_KEY_ID", "dryrun-key")
os.environ.setdefault("AWS_SECRET_ACCESS_KEY", "dryrun-secret")
os.environ.setdefault("DEMO_TAG", "dryrun")

HERE = Path(__file__).resolve().parent

# In-memory S3 backend shared across all "nodes" (this is the artifact store)
STORE = {}


class FakeBody:
    def __init__(self, data):
        self._data = data

    def read(self):
        return self._data


class FakeS3:
    def put_object(self, Bucket, Key, Body):
        STORE[Key] = bytes(Body)
        return {}

    def get_object(self, Bucket, Key):
        if Key not in STORE:
            raise KeyError(Key)
        return {"Body": FakeBody(STORE[Key])}


def patch_boto3():
    import sys
    import types

    fake = types.SimpleNamespace(client=lambda *a, **k: FakeS3())
    sys.modules["boto3"] = fake


def run_notebook(path, env_overrides=None):
    nb = json.loads(path.read_text())
    env = dict(os.environ)
    env.update(env_overrides or {})
    ns = {"__name__": "__main__"}
    patch_boto3()
    saved_env = dict(os.environ)
    os.environ.clear()
    os.environ.update(env)
    try:
        for cell in nb["cells"]:
            if cell["cell_type"] != "code":
                continue
            src = "".join(cell["source"])
            lines = [
                ln
                for ln in src.splitlines()
                if not ln.strip().startswith(("%pip", "!"))
            ]
            exec(compile("\n".join(lines), path.name, "exec"), ns)
    finally:
        os.environ.clear()
        os.environ.update(saved_env)


def main():
    notebooks = sorted(HERE.glob("0*.ipynb"))
    assert len(notebooks) == 4, f"expected 4 notebooks, found {[n.name for n in notebooks]}"
    for nb in notebooks:
        print(f"\n===== running {nb.name} =====")
        run_notebook(nb)
    print("\n===== artifact store contents =====")
    for key in sorted(STORE):
        print(f"  {key}  ({len(STORE[key]):,} bytes)")
    metrics = json.loads(STORE["editor-demo/dryrun/metrics.json"])
    assert metrics["n_holdout"] > 0
    assert 0.0 <= metrics["directional_accuracy"] <= 1.0
    assert STORE["editor-demo/dryrun/report.png"][:8] == b"\x89PNG\r\n\x1a\n"
    print("\nDRY RUN OK - all four nodes executed, handoffs verified, PNG valid")


if __name__ == "__main__":
    main()
