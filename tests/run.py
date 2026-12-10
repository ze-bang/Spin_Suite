"""Run every test_* function in tests/test_*.py without pytest (for environments that lack it):
    python tests/run.py        -> one line per test, a summary, exit code 1 if any failed"""
import importlib.util
import sys
import traceback
import unittest
from pathlib import Path

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here))
n_ok, failed, skipped = 0, [], []
for f in sorted(here.glob("test_*.py")):
    spec = importlib.util.spec_from_file_location(f.stem, f)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    for name in sorted(n for n in dir(mod) if n.startswith("test_") and callable(getattr(mod, n))):
        try:
            getattr(mod, name)()
            n_ok += 1
            print(f"PASS {f.name}::{name}")
        except unittest.SkipTest as e:
            skipped.append(f"{f.name}::{name}")
            print(f"SKIP {f.name}::{name} ({e})")
        except Exception:  # noqa: BLE001
            failed.append(f"{f.name}::{name}")
            print(f"FAIL {f.name}::{name}\n{traceback.format_exc()}")
print(f"{n_ok} passed, {len(failed)} failed, {len(skipped)} skipped" + (": " + ", ".join(failed) if failed else ""))
sys.exit(1 if failed else 0)
