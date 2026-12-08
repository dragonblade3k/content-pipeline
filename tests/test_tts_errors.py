"""
Tests for how the voice stage reports a backend that will not run.

The synthesis itself still is not mocked, same reasoning as the rest of
the subprocess backed stages, see README. What is covered here is the
error contract around it: when espeak-ng or piper is missing or exits
non-zero, the caller has to be told what happened and what to do, the
way every other external dependency in this project already does.
"""

import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pytest

import pipeline.tts as tts
from pipeline.tts import EspeakVoice, _run_voice_tool


def test_run_voice_tool_surfaces_the_tools_own_stderr():
    with pytest.raises(RuntimeError) as excinfo:
        _run_voice_tool(
            ["sh", "-c", "echo 'unknown voice en-zz' >&2; exit 3"],
            install_hint="unused here",
        )
    message = str(excinfo.value)
    assert "unknown voice en-zz" in message
    assert "3" in message


def test_run_voice_tool_names_a_missing_binary_and_how_to_install_it():
    with pytest.raises(FileNotFoundError) as excinfo:
        _run_voice_tool(
            ["definitely-not-a-real-binary-xyz"],
            install_hint="Install it with: sudo apt-get install -y espeak-ng",
        )
    message = str(excinfo.value)
    assert "definitely-not-a-real-binary-xyz" in message
    assert "sudo apt-get install -y espeak-ng" in message


def test_run_voice_tool_still_passes_stdin_to_the_process(tmp_path):
    """
    Piper takes its line on stdin rather than in argv. If that route
    ever stopped being wired through, the failure would be silent
    narration rather than an error, so it gets its own guard.
    """
    target = tmp_path / "captured.txt"
    _run_voice_tool(
        ["sh", "-c", f"cat > {target}"],
        install_hint="unused here",
        stdin=b"the line to speak",
    )
    assert target.read_text() == "the line to speak"


def test_espeak_voice_tells_you_to_install_espeak_when_it_is_absent(monkeypatch, tmp_path):
    def missing_binary(*args, **kwargs):
        raise FileNotFoundError(2, "No such file or directory", "espeak-ng")

    monkeypatch.setattr(subprocess, "run", missing_binary)

    with pytest.raises(FileNotFoundError) as excinfo:
        EspeakVoice().synthesize_lines(["one line"], tmp_path / "audio")
    assert "apt-get install -y espeak-ng" in str(excinfo.value)


def _write_silent_wav(path: Path) -> None:
    """A real, readable wav so _wav_duration has something to measure."""
    import wave

    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(22050)
        w.writeframes(b"\x00\x00" * 2205)


def _capture_espeak_argv(monkeypatch, write_wav: bool = True, stderr: bytes = b""):
    """
    Stand in for the espeak-ng process and hand back the argv it was
    called with. The real binary is not installed in CI, and the
    synthesis itself is deliberately not mocked anywhere else in this
    file, so what is checked here is the command the stage builds.
    """
    calls = []

    def fake_run(cmd, input=None, check=False, capture_output=False):
        calls.append(cmd)
        if write_wav:
            out = Path(cmd[cmd.index("-w") + 1])
            _write_silent_wav(out)
        return subprocess.CompletedProcess(cmd, 0, b"", stderr)

    monkeypatch.setattr(subprocess, "run", fake_run)
    return calls


def test_espeak_hands_the_line_over_after_an_option_terminator(monkeypatch, tmp_path):
    """
    espeak-ng takes its text as the last argument, so a line that opens
    with a dash is read as a flag instead. "--" has to sit between the
    options and the text for a line to be narrated as written.
    """
    calls = _capture_espeak_argv(monkeypatch)

    EspeakVoice().synthesize_lines(["Senna took pole that afternoon."], tmp_path / "audio")

    argv = calls[0]
    assert argv[-2] == "--"
    assert argv[-1] == "Senna took pole that afternoon."
    # Every option the stage sets still precedes the terminator.
    assert set(["-v", "-s", "-w"]).issubset(set(argv[: argv.index("--")]))


def test_espeak_narrates_a_line_that_reads_like_an_option(monkeypatch, tmp_path):
    """
    The two reachable spellings. A body line of literal "---" survives
    the JSON script parser, which drops only blank lines, and a model
    that opens a hook or a fact with a bullet produces the other. Both
    used to reach espeak-ng as an option.
    """
    calls = _capture_espeak_argv(monkeypatch)

    EspeakVoice().synthesize_lines(["---", "- Senna took pole."], tmp_path / "audio")

    for argv, expected in zip(calls, ["---", "- Senna took pole."]):
        assert argv[argv.index("--") + 1] == expected
        assert argv[-1] == expected


def test_run_voice_tool_reports_a_backend_that_exits_zero_and_writes_nothing(tmp_path):
    """
    The mode that made the original bug unreadable: espeak-ng answers an
    argument it cannot parse on stderr and exits 0, so check=True sees a
    success. Without this the run died in wave.open instead, naming a
    temporary path and nothing else.
    """
    missing = tmp_path / "line_00.wav"
    with pytest.raises(RuntimeError) as excinfo:
        _run_voice_tool(
            ["sh", "-c", "echo \"unrecognized option '---'\" >&2; exit 0"],
            install_hint="unused here",
            expect_file=missing,
        )
    message = str(excinfo.value)
    assert str(missing) in message
    assert "unrecognized option '---'" in message


def test_run_voice_tool_is_satisfied_when_the_backend_wrote_the_file(tmp_path):
    written = tmp_path / "line_00.wav"
    _run_voice_tool(
        ["sh", "-c", f"touch {written}"],
        install_hint="unused here",
        expect_file=written,
    )
    assert written.exists()


def test_espeak_raises_a_backend_failure_not_a_missing_file_error(monkeypatch, tmp_path):
    """
    End of the same path, through the stage rather than the helper. A
    rejected line has to come back as a described espeak-ng failure, so
    a FileNotFoundError out of the duration read is itself the
    regression.
    """
    _capture_espeak_argv(monkeypatch, write_wav=False, stderr=b"unrecognized option '---'")

    with pytest.raises(RuntimeError) as excinfo:
        EspeakVoice().synthesize_lines(["---"], tmp_path / "audio")
    message = str(excinfo.value)
    assert "espeak-ng" in message
    assert "unrecognized option '---'" in message


def test_piper_also_checks_that_a_wav_appeared(monkeypatch, tmp_path):
    """
    Piper takes its text on stdin, so it cannot hit the option parsing
    bug, but a backend reporting success without rendering is not
    specific to how the text got there.
    """
    model = tmp_path / "voice.onnx"
    model.write_bytes(b"not a real model, only its presence is checked")

    def fake_run(cmd, input=None, check=False, capture_output=False):
        return subprocess.CompletedProcess(cmd, 0, b"", b"could not load the model")

    monkeypatch.setattr(subprocess, "run", fake_run)

    with pytest.raises(RuntimeError) as excinfo:
        tts.PiperVoice(model).synthesize_lines(["one line"], tmp_path / "audio")
    assert "could not load the model" in str(excinfo.value)
