import json
import os
import subprocess
import sys
import venv
import zipfile
from email.parser import BytesParser
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def run(*args, cwd):
    result = subprocess.run(
        [str(arg) for arg in args], cwd=cwd, capture_output=True, text=True,
        encoding="utf-8", timeout=120, check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    return result.stdout


@pytest.fixture(scope="module")
def wheel(tmp_path_factory):
    destination = tmp_path_factory.mktemp("wheel")
    run(sys.executable, "-m", "pip", "wheel", "--no-index", "--no-deps",
        "--no-build-isolation", "--wheel-dir", destination, ROOT, cwd=destination)
    wheels = list(destination.glob("*.whl"))
    assert len(wheels) == 1
    return wheels[0]


def test_wheel_has_only_product_code_and_distribution_metadata(wheel):
    with zipfile.ZipFile(wheel) as archive:
        names = archive.namelist()
        assert sorted(name for name in names if not name.startswith("plaino-0.1.0.dist-info/")) == [
            "plaino/__init__.py", "plaino/context.py",
        ]
        metadata = BytesParser().parsebytes(archive.read("plaino-0.1.0.dist-info/METADATA"))
    assert metadata["Name"] == "plaino"
    assert metadata["Version"] == "0.1.0"
    assert all("extra ==" in requirement for requirement in metadata.get_all("Requires-Dist", []))


def test_repeated_build_produces_identical_wheel(wheel, tmp_path):
    run(sys.executable, "-m", "pip", "wheel", "--no-index", "--no-deps",
        "--no-build-isolation", "--wheel-dir", tmp_path, ROOT, cwd=tmp_path)
    assert (tmp_path / wheel.name).read_bytes() == wheel.read_bytes()


def test_local_wheel_installs_and_runs_outside_checkout_without_runtime_dependencies(wheel, tmp_path):
    environment = tmp_path / "environment"
    venv.EnvBuilder(with_pip=False).create(environment)
    executable = environment / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    run(sys.executable, "-m", "pip", "--python", executable, "install", "--no-index", "--no-deps", wheel, cwd=tmp_path)
    probe = """
import json
from importlib.metadata import version
from pathlib import Path
import plaino
from plaino import Record, Source, assemble, select

original = Record(Source('batch', 'notes.txt', 'old-2', 'document'), 'omit|Keep café.|omit')
context = assemble('other', selected=[select(original, start=5, end=15)], max_items=1, max_bytes=11)
print(json.dumps({
    'version': version('plaino'),
    'file': str(Path(plaino.__file__).resolve()),
    'items': [(item.kind, item.passage.source.role, item.passage.text) for item in context],
    'plaina_loaded': 'plaina' in __import__('sys').modules,
}))
"""
    result = json.loads(run(executable, "-I", "-c", probe, cwd=tmp_path))
    assert result["version"] == "0.1.0"
    assert Path(result["file"]).is_relative_to(environment)
    assert result["items"] == [["evidence", "document", "Keep café."]]
    assert result["plaina_loaded"] is False

    output = run(executable, "-I", "-X", "utf8", ROOT / "examples/context.py", cwd=tmp_path)
    assert output.splitlines() == [
        "Available originals: 4; selected items: 3",
        "instruction (user, decision@2): Keep this catalogue offline.",
        "evidence (document, notes.txt@saved-1): Store labels as UTF-8.",
        "message (user, question@1): How should labels be stored?",
        "Independent batch: What is 2 + 2?",
    ]
