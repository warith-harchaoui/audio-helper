"""
Every JSON the CLI prints is one envelope, ``{ok, data, error}``.

The suite settled the contract on 2026-12-28 (see
:mod:`audio_helper.envelope`). ``separate`` prints its stems inside it. A
missing ``[demucs]`` extra still exits 2, now with ``ok`` false and the
``ImportError`` named in ``error``, where it used to print a bare line that a
program could not tell from a result. Nothing here runs Demucs.
"""

from __future__ import annotations

import json

import pytest
from click.testing import CliRunner

import audio_helper.cli as cli_module
from audio_helper.cli import cli


def test_separate_is_wrapped(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    track = tmp_path / "a.wav"
    track.write_bytes(b"")
    monkeypatch.setattr(cli_module, "separate_sources", lambda **_kw: {"vocals": "v.mp3"})
    result = CliRunner().invoke(cli, ["separate", str(track)])
    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout) == {"ok": True, "data": {"vocals": "v.mp3"}, "error": None}


def test_a_missing_extra_exits_2_with_a_failed_envelope(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    track = tmp_path / "a.wav"
    track.write_bytes(b"")

    def missing(**_kw):
        raise ImportError("pip install 'audio-helper[demucs]'")

    monkeypatch.setattr(cli_module, "separate_sources", missing)
    result = CliRunner().invoke(cli, ["separate", str(track)])
    assert result.exit_code == 2
    assert json.loads(result.stdout) == {
        "ok": False,
        "data": None,
        "error": {"type": "ImportError", "message": "pip install 'audio-helper[demucs]'"},
    }
