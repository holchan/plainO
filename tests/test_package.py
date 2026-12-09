import hashlib
import json
import os
import subprocess
import sys
import tarfile
import venv
import zipfile
from email.parser import BytesParser
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
DIST_INFO = "plaino-0.1.0.dist-info/"

# Product responsibilities, independently specified from the build configuration.
# New modules need no inventory edit; new resource kinds require an explicit rule.
SOURCE_PATTERNS = (
    "src/plaino/**/*.py", "src/plaino/graphs/*.json",
    "src/plaino/web/*.html", "src/plaino/web/*.css", "src/plaino/web/*.js",
    "examples/**/*.py", "docs/*.md",
    "tests/**/*.py", "tests/**/*.js", "tests/**/*.mjs",
    "LICEN[CS]E*", "NOTICE*", "COPYING*", "AUTHORS*",
)
REQUIRED_SOURCE = {
    "pyproject.toml", "README.md", ".gitignore", "docs/context.md", "examples/context.py",
    "src/plaino/__init__.py", "src/plaino/context.py",
    "tests/test_context.py", "tests/test_package.py",
}
CANARIES = (
    ".codex/conversation.json", ".env", ".env.local", "conversation.jsonl",
    "conversations/session.json", "src/plaino/conversations/session.py",
    "src/plaino/private/notes.py", "src/plaino/.codex/session.py",
    "src/plaino/__pycache__/context.pyc", "src/plaino/notes.txt",
    "src/plaino/graphs/.codex/session.json", "src/plaino/graphs/credentials.json",
    "src/plaino/graphs/secrets.json", "src/plaino/web/.env.local",
    "src/plaino/graphs/nested/unowned.json", "src/plaino/web/nested/unowned.js",
    "docs/.codex/notes.md", "docs/conversation.json", "examples/.private.py",
    "tests/.private.py", "scratch.py",
)
CANARY_BYTES = b"PRIVATE-PACKAGE-CANARY-do-not-distribute\x00"


def expected_source():
    paths = {"pyproject.toml", "README.md", ".gitignore"}
    for pattern in SOURCE_PATTERNS:
        for path in ROOT.glob(pattern):
            relative = path.relative_to(ROOT)
            if path.is_file() and not any(
                part.startswith(".") or part in {"private", "conversations", "__pycache__"}
                for part in relative.parts
            ) and path.name not in {"credentials.json", "secrets.json"}:
                paths.add(relative.as_posix())
    assert REQUIRED_SOURCE <= paths
    return {name: (ROOT / name).read_bytes() for name in sorted(paths)}


def assert_contents(actual, expected):
    assert set(actual) == set(expected)
    assert actual
    for name, content in actual.items():
        assert hashlib.sha256(content).digest() == hashlib.sha256(expected[name]).digest(), name


def run(*args, cwd):
    result = subprocess.run(
        [str(arg) for arg in args], cwd=cwd, capture_output=True, text=True,
        encoding="utf-8", timeout=120, check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    return result.stdout


@pytest.fixture(scope="module")
def package_source(tmp_path_factory):
    source = tmp_path_factory.mktemp("source")
    for name, content in expected_source().items():
        target = source / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(content)
    # VCS exclusions are disabled in pyproject: the packaging rules must exclude these.
    for name in CANARIES:
        target = source / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(CANARY_BYTES + name.encode("utf-8"))
    return source


@pytest.fixture(scope="module")
def wheel(tmp_path_factory, package_source):
    destination = tmp_path_factory.mktemp("wheel")
    run(sys.executable, "-m", "pip", "wheel", "--no-index", "--no-deps",
        "--no-build-isolation", "--wheel-dir", destination, package_source, cwd=destination)
    wheels = list(destination.glob("*.whl"))
    assert len(wheels) == 1
    return wheels[0]


def test_wheel_has_only_product_code_and_distribution_metadata(wheel):
    with zipfile.ZipFile(wheel) as archive:
        names = archive.namelist()
        assert len(names) == len(set(names))
        expected = {
            name.removeprefix("src/"): content
            for name, content in expected_source().items() if name.startswith("src/plaino/")
        }
        assert_contents({name: archive.read(name) for name in names if not name.startswith(DIST_INFO)}, expected)
        legal = {
            DIST_INFO + "licenses/" + name: content
            for name, content in expected_source().items()
            if "/" not in name and name.startswith(("LICENSE", "LICENCE", "NOTICE", "COPYING", "AUTHORS"))
        }
        assert set(name for name in names if name.startswith(DIST_INFO)) == {
            DIST_INFO + "METADATA", DIST_INFO + "WHEEL", DIST_INFO + "RECORD", *legal,
        }
        if legal:
            assert_contents({name: archive.read(name) for name in legal}, legal)
        assert all(CANARY_BYTES not in archive.read(name) for name in names)
        metadata = BytesParser().parsebytes(archive.read(DIST_INFO + "METADATA"))
    assert metadata["Name"] == "plaino"
    assert metadata["Version"] == "0.1.0"
    assert all("extra ==" in requirement for requirement in metadata.get_all("Requires-Dist", []))


def test_repeated_build_produces_identical_wheel(wheel, package_source, tmp_path):
    run(sys.executable, "-m", "pip", "wheel", "--no-index", "--no-deps",
        "--no-build-isolation", "--wheel-dir", tmp_path, package_source, cwd=tmp_path)
    assert (tmp_path / wheel.name).read_bytes() == wheel.read_bytes()


def test_source_archive_keeps_product_sources_examples_guides_and_tests(package_source, tmp_path):
    run(sys.executable, "-m", "hatchling", "build", "-t", "sdist", "-d", tmp_path, cwd=package_source)
    archives = list(tmp_path.glob("*.tar.gz"))
    assert len(archives) == 1
    with tarfile.open(archives[0]) as archive:
        members = archive.getmembers()
        assert all(member.isfile() for member in members)
        names = [member.name for member in members]
        assert len(names) == len(set(names))
        assert all(name.startswith("plaino-0.1.0/") for name in names)
        contents = {member.name.removeprefix("plaino-0.1.0/"): archive.extractfile(member).read() for member in members}
    metadata = BytesParser().parsebytes(contents.pop("PKG-INFO"))
    assert metadata["Name"] == "plaino"
    assert metadata["Version"] == "0.1.0"
    assert_contents(contents, expected_source())
    assert all(CANARY_BYTES not in content for content in contents.values())


def test_wheel_rebuilt_from_source_archive_matches_direct_build(wheel, package_source, tmp_path):
    run(sys.executable, "-m", "hatchling", "build", "-t", "sdist", "-d", tmp_path, cwd=package_source)
    archive = next(tmp_path.glob("*.tar.gz"))
    run(sys.executable, "-m", "pip", "wheel", "--no-index", "--no-deps",
        "--no-build-isolation", "--wheel-dir", tmp_path, archive, cwd=tmp_path)
    assert (tmp_path / wheel.name).read_bytes() == wheel.read_bytes()


def test_local_wheel_installs_and_runs_outside_checkout_without_runtime_dependencies(wheel, tmp_path):
    environment = tmp_path / "environment"
    venv.EnvBuilder(with_pip=False).create(environment)
    executable = environment / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    run(sys.executable, "-m", "pip", "--python", executable, "install", "--no-index", "--no-deps", wheel, cwd=tmp_path)
    probe = """
import json
from importlib.metadata import metadata, version
from pathlib import Path
import plaino
from plaino import Record, Source, assemble, select

original = Record(Source('batch', 'notes.txt', 'old-2', 'document'), 'omit|Keep café.|omit')
context = assemble('other', selected=[select(original, start=5, end=15)], max_items=1, max_bytes=11)
print(json.dumps({
    'version': version('plaino'),
    'file': str(Path(plaino.__file__).resolve()),
    'items': [(item.kind, item.passage.source.role, item.passage.text) for item in context],
    'runtime_dependencies': [
        requirement for requirement in metadata('plaino').get_all('Requires-Dist', [])
        if 'extra ==' not in requirement
    ],
}))
"""
    result = json.loads(run(executable, "-I", "-c", probe, cwd=tmp_path))
    assert result["version"] == "0.1.0"
    assert Path(result["file"]).is_relative_to(environment)
    assert result["items"] == [["evidence", "document", "Keep café."]]
    assert result["runtime_dependencies"] == []

    output = run(executable, "-I", "-X", "utf8", ROOT / "examples/context.py", cwd=tmp_path)
    assert output.splitlines() == [
        "Available originals: 4; selected items: 3",
        "instruction (user, decision@2): Keep this catalogue offline.",
        "evidence (document, notes.txt@saved-1): Store labels as UTF-8.",
        "message (user, question@1): How should labels be stored?",
        "Independent batch: What is 2 + 2?",
    ]
