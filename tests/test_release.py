"""Release consistency (1.0.1): one version everywhere a release states it, and install lines a user can follow.

1.0.0's README installed DMRG_Spin without its `models` extra, so that environment had no `spin_model` and DMRG_Spin
could not read a model file (the planner reported an error for it); its code pip lines also named no release."""
import re
import tomllib
from pathlib import Path

from spin_suite import __version__
from spin_suite import manifest

ROOT = Path(__file__).resolve().parent.parent
INSTALL_DOCS = ["README.md", "examples/square_heisenberg/profile.example.toml"]


def _pip_lines(text):
    """{distribution: requirement} of the code pip lines (`pip install "<dist>[extras] @ git+URL@TAG"`)."""
    out = {}
    for req in re.findall(r'pip install "((?:qmc-spin|dmrg-spin)[^"]*)"', text):
        out[re.match(r"[a-z-]+", req).group(0)] = req
    return out


def test_release_versions_agree():
    pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]["version"]
    citation = re.search(r'^version: "([^"]+)"', (ROOT / "CITATION.cff").read_text(), re.M).group(1)
    changelog = re.search(r"^## (\d+\.\d+\.\d+)", (ROOT / "CHANGELOG.md").read_text(), re.M).group(1)
    assert pyproject == __version__ == citation == changelog == manifest.load()["suite"]["version"]


def test_install_lines_name_tested_releases_with_spin_model():
    lines = [_pip_lines((ROOT / f).read_text()) for f in INSTALL_DOCS]
    assert lines[0] == lines[1], "README and the example profile give different install lines"
    qmc, dmrg = lines[0]["qmc-spin"], lines[0]["dmrg-spin"]
    for req in (qmc, dmrg):
        assert re.search(r"@ git\+https://github\.com/ze-bang/\w+@v\d+\.\d+\.\d+$", req), req
    extras = re.match(r"dmrg-spin\[([^\]]*)\]", dmrg).group(1).split(",")
    assert "models" in extras and "tenpy" in extras, dmrg
