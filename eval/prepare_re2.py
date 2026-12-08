"""Ingest every extracted RE2-SS case into the event store.

    python -m eval.prepare_re2
"""
import contextlib
import io
from pathlib import Path

from backend.ingest import re2ss_adapter

if __name__ == "__main__":
    runs = sorted(p for p in Path("data/re2_ss").glob("*/*") if p.is_dir())
    for i, run_dir in enumerate(runs, 1):
        with contextlib.redirect_stdout(io.StringIO()):
            re2ss_adapter._main(["re2ss_adapter", str(run_dir)])
        print(f"{i}/{len(runs)} {run_dir.parent.name}-{run_dir.name}", flush=True)
