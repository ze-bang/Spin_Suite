"""Helpers so the tests run under pytest or, where pytest is missing, under tests/run.py."""
import contextlib
import os
import tomllib
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


@contextlib.contextmanager
def raises(exc, match=None):
    try:
        yield
    except exc as e:
        if match is not None and match not in str(e):
            raise AssertionError(f"{exc.__name__} raised, but {match!r} not in its message: {e}") from None
        return
    raise AssertionError(f"{exc.__name__} not raised")


def skip(reason):
    """Skip the calling test (pytest and tests/run.py both treat unittest.SkipTest as a skip)."""
    raise unittest.SkipTest(reason)


def private_profile() -> Path:
    """The private cluster profile, for the tests that check it: $SPIN_SUITE_PROFILE, else a profile.toml with a
    [cluster] table in a top-level folder of the development checkout (such folders are never part of a release).
    Skips the test when there is none, as in a public copy."""
    cands = [Path(os.environ["SPIN_SUITE_PROFILE"])] if os.environ.get("SPIN_SUITE_PROFILE") else []
    cands += sorted(p for p in ROOT.glob("*/profile.toml") if p.parent.name not in ("docs", "examples"))
    for p in cands:
        try:
            if p.is_file() and "cluster" in tomllib.loads(p.read_text()):
                return p
        except (OSError, tomllib.TOMLDecodeError):
            continue
    skip("no private cluster profile here")
