"""Regression checks for the installed CLI wheel fixture lifecycle."""

import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

import test_cli


ROOT = Path(__file__).resolve().parents[1]


def test_cli_wheel_is_built_once_for_three_importing_modules(tmp_path):
    audit = tmp_path / "pip-commands.json"
    environment = {**os.environ, "PLAINO_CLI_PIP_AUDIT": str(audit)}
    command = [
        sys.executable, "-B", "-m", "pytest", "-q", "-p", "no:cacheprovider",
        "tests/test_authority.py::test_installed_compare_reviewed_history_before_governed_chat",
        "tests/test_direct_failure.py::test_failed_plain_chat_to_durable_stream",
        "tests/test_proposal_search.py::test_find_shared_rationale_after_cli_reopen",
    ]
    result = subprocess.run(command, cwd=ROOT, env=environment, capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stdout + result.stderr
    assert result.stderr == ""
    commands = json.loads(audit.read_text(encoding="utf-8"))
    assert [command[3] for command in commands] == ["wheel", "install", "install", "install"]
    assert len({Path(command[command.index("--target") + 1]) for command in commands[1:]}) == 3
    assert len({Path(command[command.index("--wheel-dir") + 1]) for command in commands[:1]}) == 1
    assert all("CHAT_KEY" not in command for command in commands for argument in command)

    second_audit = tmp_path / "second-pip-commands.json"
    second_environment = {**environment, "PLAINO_CLI_PIP_AUDIT": str(second_audit)}
    second_command = command.copy()
    second = subprocess.run(second_command, cwd=ROOT, env=second_environment,
                            capture_output=True, text=True, timeout=120)
    assert second.returncode == 0, second.stdout + second.stderr
    second_commands = json.loads(second_audit.read_text(encoding="utf-8"))
    assert [entry[3] for entry in second_commands] == ["wheel", "install", "install", "install"]
    assert second_commands[0][second_commands[0].index("--wheel-dir") + 1] != commands[0][commands[0].index("--wheel-dir") + 1]


def test_built_cli_wheel_rejects_changed_source_or_artifact(tmp_path):
    wheel = test_cli._build_cli_wheel(tmp_path / "wheel")
    wheel.verify()
    wheel.path.write_bytes(wheel.path.read_bytes() + b"tampered")
    with pytest.raises(AssertionError, match="artifact changed"):
        wheel.verify()


def test_built_cli_wheel_rejects_changed_source(tmp_path, monkeypatch):
    wheel = test_cli._build_cli_wheel(tmp_path / "wheel")
    monkeypatch.setattr(test_cli, "_wheel_source_digest", lambda: "changed")
    with pytest.raises(AssertionError, match="source changed"):
        wheel.verify()


def test_failed_cli_wheel_build_does_not_supply_an_artifact(tmp_path, monkeypatch):
    class Failed:
        returncode = 1
        stdout = "wheel stdout"
        stderr = "wheel stderr"

    monkeypatch.setattr(test_cli, "_run_cli_pip", lambda arguments, cwd: Failed())
    with pytest.raises(AssertionError, match="wheel stdoutwheel stderr"):
        test_cli._build_cli_wheel(tmp_path / "wheel")
