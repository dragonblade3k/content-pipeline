"""
Tests for the background renderer and its environment wiring. The
subprocess backed pieces (ffmpeg encoding) are exercised by actually
running the CLI, same reasoning as tts.py and the rest of video.py,
see README. These tests cover the pure logic: frame generation is
deterministic given a seed, and the env-driven factories pick the
right implementation.
"""

import os
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pytest
from PIL import Image

import pipeline.video as video
from pipeline.video import SolidBackground, VoxelDropBackground, WIDTH, HEIGHT


def test_solid_background_is_flat_and_static():
    bg = SolidBackground()
    assert bg.frame_rate() == 1
    img = bg.frame(0, 0.0)
    assert img.size == (WIDTH, HEIGHT)
    # same pixel everywhere for a flat color card
    assert img.getpixel((0, 0)) == img.getpixel((WIDTH - 1, HEIGHT - 1))


def test_voxel_background_is_animated():
    bg = VoxelDropBackground(seed=1)
    assert bg.frame_rate() > 1
    img = bg.frame(0, 0.0)
    assert isinstance(img, Image.Image)
    assert img.size == (WIDTH, HEIGHT)


def test_voxel_background_is_deterministic_for_same_seed():
    a = VoxelDropBackground(seed=42).frame(5, 0.4)
    b = VoxelDropBackground(seed=42).frame(5, 0.4)
    assert a.tobytes() == b.tobytes()


def test_voxel_background_differs_by_seed():
    a = VoxelDropBackground(seed=1).frame(0, 2.0)
    b = VoxelDropBackground(seed=2).frame(0, 2.0)
    assert a.tobytes() != b.tobytes()


def _settled_skyline(bg, elapsed_seconds):
    """The skyline a frame actually shows: for each column, its block's
    colour and the top edge of that block's run down the column's centre
    line. The 6px gutter between columns is background whatever rows the
    blocks rest on, so it gives a reliable sample of the background shade
    to measure the runs against."""
    px = bg.frame(0, elapsed_seconds).load()
    background = px[bg._CELL - 3, HEIGHT // 2]
    skyline = []
    for col in range(bg._COLS):
        x = col * bg._CELL + bg._CELL // 2
        block = [y for y in range(HEIGHT) if px[x, y] != background]
        assert block, f"column {col} draws no block at {elapsed_seconds}s"
        skyline.append((px[x, block[0]], block[0]))
    return skyline


def test_voxel_background_settles_after_drop_window():
    """
    Past the drop window the skyline stops moving as a whole and only
    idle-bounces, so two frames a full second apart show the same columns
    in the same colours, each still within its own row.

    This used to assert `early.size == later.size`, which is true of any
    two frames from a fixed size renderer and would have passed on a
    renderer that threw the skyline away and drew a new one every second.
    The drop window is the one thing frame() branches on, so the settled
    branch is worth an assertion about the thing it exists to do.

    A whole cell of movement is the threshold because that is a column
    changing row. The idle bounce is a fraction of a cell by construction,
    and the test stays out of the business of knowing which fraction.
    """
    for seed in range(6):
        bg = VoxelDropBackground(seed=seed)
        early = _settled_skyline(bg, 5.0)
        later = _settled_skyline(bg, 6.0)
        assert [colour for colour, _ in early] == [colour for colour, _ in later], (
            f"seed {seed} recoloured the skyline between 5s and 6s"
        )
        for col, ((_, early_top), (_, later_top)) in enumerate(zip(early, later)):
            assert abs(early_top - later_top) < bg._CELL, (
                f"seed {seed} column {col} moved {abs(early_top - later_top)}px "
                f"between 5s and 6s, a whole row or more: that is a redrawn "
                f"skyline, not an idle bounce"
            )


def _column_block_spans(bg, elapsed_seconds):
    """Each column's block as the frame actually shows it: the top and bottom
    edge of its run down the column's centre line, clipped to the frame. Same
    sampling as _settled_skyline, the 6px gutter between columns is
    background whatever the blocks are doing, so it gives a reliable shade to
    measure each run against."""
    px = bg.frame(0, elapsed_seconds).load()
    background = px[bg._CELL - 3, HEIGHT // 2]
    spans = []
    for col in range(bg._COLS):
        x = col * bg._CELL + bg._CELL // 2
        block = [y for y in range(HEIGHT) if px[x, y] != background]
        assert block, f"column {col} draws no block at {elapsed_seconds}s"
        spans.append((block[0], block[-1]))
    return spans


def test_voxel_blocks_reach_the_skyline_from_above():
    """
    Mid drop every block has to sit above where it comes to rest, because
    the blocks drop onto the skyline rather than rise into it.

    The interpolation ran the other way. It started each column at row -2,
    two rows below the bottom of the frame, and eased upward to the resting
    row, so the field assembled itself from underneath the bottom edge. The
    class is named for a drop, _DROP_SECONDS and drop_progress time one, the
    ease-out curve decelerates into the rest the way a falling block does,
    and the class docstring, the README's upgrade section and its closing
    notes all describe blocks dropping in and settling into a skyline.

    Nothing downstream could catch it: a column that rises into row 7 and
    one that falls into row 7 settle identically, so every frame past the
    drop window matches either way and only the first 1.2 seconds of each
    caption card were inverted. That is also why it is worth an assertion
    rather than a glance, the settled frames every other voxel test looks at
    are exactly the frames that cannot tell the two apart.

    Measured on the bottom edge rather than the top, since a block still
    partly above the frame has its top edge clipped to y=0 while its bottom
    edge is on frame and travelling the whole way. Checked on rendered
    pixels so the assertion is about what the frame shows and not about a
    copy of the geometry living in the test.
    """
    for seed in range(12):
        bg = VoxelDropBackground(seed=seed)
        mid = _column_block_spans(bg, bg._DROP_SECONDS * 0.4)
        settled = _column_block_spans(bg, 4.0)
        for col, ((_, mid_bottom), (_, rest_bottom)) in enumerate(zip(mid, settled)):
            assert mid_bottom < rest_bottom, (
                f"seed {seed} column {col} sits at y{mid_bottom} partway "
                f"through the drop and rests at y{rest_bottom}, so it reached "
                f"the skyline from below instead of dropping onto it"
            )


def test_voxel_blocks_start_the_drop_clear_of_the_frame():
    """
    The opening frame of a caption card shows the skyline not yet arrived,
    so no column may already be sitting in it.

    This is the other half of the start row: it has to be outside the frame,
    not merely above the resting row, or the drop begins with blocks part
    way down and the first caption card opens mid animation. The old start
    row satisfied this on the wrong side of the frame, which is how a drop
    running backwards still looked deliberate in a thumbnail.
    """
    for seed in range(12):
        bg = VoxelDropBackground(seed=seed)
        px = bg.frame(0, 0.0).load()
        background = px[bg._CELL - 3, HEIGHT // 2]
        for col in range(bg._COLS):
            x = col * bg._CELL + bg._CELL // 2
            drawn = [y for y in range(HEIGHT) if px[x, y] != background]
            assert not drawn, (
                f"seed {seed} column {col} already draws {len(drawn)}px of "
                f"block in the frame at 0s, so its drop starts inside the "
                f"frame instead of clear of it"
            )


def test_background_from_env_defaults_to_solid(monkeypatch):
    monkeypatch.delenv("PIPELINE_BACKGROUND", raising=False)
    from pipeline.config import background_from_env

    assert isinstance(background_from_env(), SolidBackground)


def test_background_from_env_selects_voxel(monkeypatch):
    monkeypatch.setenv("PIPELINE_BACKGROUND", "voxel")
    from pipeline.config import background_from_env

    assert isinstance(background_from_env(), VoxelDropBackground)


def test_background_from_env_rejects_unknown_choice(monkeypatch):
    monkeypatch.setenv("PIPELINE_BACKGROUND", "bogus")
    from pipeline.config import background_from_env

    with pytest.raises(ValueError):
        background_from_env()


def test_music_path_from_env_defaults_to_none(monkeypatch):
    monkeypatch.delenv("PIPELINE_MUSIC_PATH", raising=False)
    from pipeline.config import music_path_from_env

    assert music_path_from_env() is None


def test_music_path_from_env_returns_path(monkeypatch, tmp_path):
    monkeypatch.setenv("PIPELINE_MUSIC_PATH", str(tmp_path / "track.mp3"))
    from pipeline.config import music_path_from_env

    assert music_path_from_env() == tmp_path / "track.mp3"


# The three selectors below are the rest of what this module's docstring
# promises, and until now they had no tests at all: only the background
# and music wiring above was covered. They are pure functions over the
# environment, so there is no excuse for them being the untested ones,
# and they are the functions that decide which implementation every run
# of the pipeline uses.


def test_fact_source_from_env_defaults_to_static(monkeypatch):
    monkeypatch.delenv("PIPELINE_FACTS", raising=False)
    from pipeline.config import fact_source_from_env
    from pipeline.research import StaticF1FactSource

    assert isinstance(fact_source_from_env(), StaticF1FactSource)


def test_fact_source_from_env_selects_live(monkeypatch):
    monkeypatch.setenv("PIPELINE_FACTS", "live")
    from pipeline.config import fact_source_from_env
    from pipeline.research import LiveF1ApiFactSource

    assert isinstance(fact_source_from_env(), LiveF1ApiFactSource)


def test_fact_source_from_env_rejects_unknown_choice(monkeypatch):
    """The message has to quote the value it was given, not just the valid
    set. A typo is the whole reason this error exists, and "expected
    'static' or 'live'" on its own leaves the reader looking for the
    variable without being told what it currently holds."""
    monkeypatch.setenv("PIPELINE_FACTS", "statik")
    from pipeline.config import fact_source_from_env

    with pytest.raises(ValueError, match="PIPELINE_FACTS='statik'"):
        fact_source_from_env()


def test_fact_source_from_env_treats_an_empty_value_as_a_mistake(monkeypatch):
    """`PIPELINE_FACTS=` in a shell sets the variable to the empty string
    rather than leaving it unset, and os.environ.get only substitutes the
    default when the key is absent. So an exported-but-blank selector is
    refused instead of quietly meaning "static". Pinned because rewriting
    the lookup as `os.environ.get(...) or "static"` looks like a tidy-up
    and would silently turn a blank setting into the default."""
    monkeypatch.setenv("PIPELINE_FACTS", "")
    from pipeline.config import fact_source_from_env

    with pytest.raises(ValueError, match="PIPELINE_FACTS=''"):
        fact_source_from_env()


def test_script_generator_from_env_defaults_to_template(monkeypatch):
    monkeypatch.delenv("PIPELINE_SCRIPT", raising=False)
    from pipeline.config import script_generator_from_env
    from pipeline.script_gen import TemplateScriptGenerator

    assert isinstance(script_generator_from_env(), TemplateScriptGenerator)


def test_script_generator_from_env_selects_ollama_and_passes_no_overrides(monkeypatch):
    """The selector constructs OllamaScriptGenerator with no arguments, which
    is what leaves OLLAMA_MODEL and OLLAMA_HOST in charge. Passing a literal
    here instead would make those two variables silently dead."""
    monkeypatch.setenv("PIPELINE_SCRIPT", "ollama")
    monkeypatch.setenv("OLLAMA_MODEL", "mistral")
    monkeypatch.setenv("OLLAMA_HOST", "http://box:11434/")
    from pipeline.config import script_generator_from_env
    from pipeline.script_gen import OllamaScriptGenerator

    gen = script_generator_from_env()
    assert isinstance(gen, OllamaScriptGenerator)
    assert gen._model == "mistral"
    assert gen._host == "http://box:11434"


def test_script_generator_from_env_selects_anthropic_without_checking_for_a_key(monkeypatch):
    """Documents rather than endorses where the missing-key failure lands.
    Selection succeeds with ANTHROPIC_API_KEY unset and the complaint only
    arrives at generate(), which is one stage after research has already
    run. voice_from_env refuses piper without PIPER_MODEL_PATH at selection
    time instead, so the two selectors disagree about when a missing
    credential should be reported. If that asymmetry is ever resolved in
    favour of failing early, this test is the one that should change."""
    monkeypatch.setenv("PIPELINE_SCRIPT", "anthropic")
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    from pipeline.config import script_generator_from_env
    from pipeline.script_gen import AnthropicScriptGenerator

    gen = script_generator_from_env()
    assert isinstance(gen, AnthropicScriptGenerator)
    with pytest.raises(RuntimeError, match="ANTHROPIC_API_KEY"):
        gen.generate("senna", [])


def test_anthropic_model_defaults_when_nothing_names_one(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_MODEL", raising=False)
    from pipeline.script_gen import (
        AnthropicScriptGenerator,
        _DEFAULT_ANTHROPIC_MODEL,
    )

    assert AnthropicScriptGenerator()._model == _DEFAULT_ANTHROPIC_MODEL


def test_anthropic_model_honours_the_environment_override(monkeypatch):
    """ANTHROPIC_MODEL is documented in config.py as the override, and the
    config path constructs this class with no argument, so the environment
    is the only thing naming a model there."""
    monkeypatch.setenv("ANTHROPIC_MODEL", "claude-haiku-4-5")
    from pipeline.script_gen import AnthropicScriptGenerator

    assert AnthropicScriptGenerator()._model == "claude-haiku-4-5"


def test_anthropic_model_argument_beats_the_environment(monkeypatch):
    """The caller's own argument is the more specific of the two and the one
    written at the call site, so it wins. Read as
    os.environ.get("ANTHROPIC_MODEL", model) the environment won instead,
    and the argument was accepted, ignored, and never mentioned."""
    monkeypatch.setenv("ANTHROPIC_MODEL", "claude-haiku-4-5")
    from pipeline.script_gen import AnthropicScriptGenerator

    assert AnthropicScriptGenerator("claude-opus-4-1")._model == "claude-opus-4-1"


def test_both_llm_generators_resolve_their_model_the_same_way(monkeypatch):
    """The two implementations of ScriptGenerator that take a model used to
    disagree about how the argument and the environment compose: Ollama let
    the argument win, Anthropic let the environment win. Same interface,
    same kind of setting, opposite precedence, which is the part that made
    it a bug rather than a preference."""
    monkeypatch.setenv("ANTHROPIC_MODEL", "env-anthropic")
    monkeypatch.setenv("OLLAMA_MODEL", "env-ollama")
    from pipeline.script_gen import AnthropicScriptGenerator, OllamaScriptGenerator

    assert AnthropicScriptGenerator()._model == "env-anthropic"
    assert OllamaScriptGenerator()._model == "env-ollama"
    assert AnthropicScriptGenerator("passed")._model == "passed"
    assert OllamaScriptGenerator("passed")._model == "passed"


def test_script_generator_from_env_rejects_unknown_choice(monkeypatch):
    monkeypatch.setenv("PIPELINE_SCRIPT", "claude")
    from pipeline.config import script_generator_from_env

    with pytest.raises(ValueError, match="PIPELINE_SCRIPT='claude'") as excinfo:
        script_generator_from_env()
    # all three accepted values, so the reader does not have to open config.py
    assert "template" in str(excinfo.value)
    assert "ollama" in str(excinfo.value)
    assert "anthropic" in str(excinfo.value)


def test_voice_from_env_defaults_to_espeak(monkeypatch):
    monkeypatch.delenv("PIPELINE_VOICE", raising=False)
    from pipeline.config import voice_from_env
    from pipeline.tts import EspeakVoice

    assert isinstance(voice_from_env(), EspeakVoice)


def test_voice_from_env_selects_piper_and_derives_the_config_path(monkeypatch, tmp_path):
    """PIPER_MODEL_PATH names the .onnx only. Piper needs its .json config
    too, and the single variable is enough because PiperVoice derives the
    second path from the first, which is only true while the selector keeps
    passing one argument."""
    model = tmp_path / "en_US-lessac-medium.onnx"
    model.write_bytes(b"not a real model")
    monkeypatch.setenv("PIPELINE_VOICE", "piper")
    monkeypatch.setenv("PIPER_MODEL_PATH", str(model))
    from pipeline.config import voice_from_env
    from pipeline.tts import PiperVoice

    voice = voice_from_env()
    assert isinstance(voice, PiperVoice)
    assert voice._model_path == model
    assert voice._config_path == Path(str(model) + ".json")


def test_voice_from_env_refuses_piper_without_a_model_path(monkeypatch):
    monkeypatch.setenv("PIPELINE_VOICE", "piper")
    monkeypatch.delenv("PIPER_MODEL_PATH", raising=False)
    from pipeline.config import voice_from_env

    with pytest.raises(RuntimeError, match="PIPER_MODEL_PATH"):
        voice_from_env()


def test_voice_from_env_refuses_piper_with_an_empty_model_path(monkeypatch):
    """`if not model_path` rather than `if model_path is None` is what makes
    an exported-but-blank PIPER_MODEL_PATH say what to set, instead of
    building a PiperVoice on Path("") and reporting a model missing from the
    current directory."""
    monkeypatch.setenv("PIPELINE_VOICE", "piper")
    monkeypatch.setenv("PIPER_MODEL_PATH", "")
    from pipeline.config import voice_from_env

    with pytest.raises(RuntimeError, match="PIPER_MODEL_PATH"):
        voice_from_env()


def test_voice_from_env_refuses_piper_when_the_model_file_is_missing(monkeypatch, tmp_path):
    """A path that points nowhere fails while the pipeline is still being
    assembled, before any narration is synthesized, and the message names
    the path that was tried."""
    missing = tmp_path / "voices" / "absent.onnx"
    monkeypatch.setenv("PIPELINE_VOICE", "piper")
    monkeypatch.setenv("PIPER_MODEL_PATH", str(missing))
    from pipeline.config import voice_from_env

    with pytest.raises(FileNotFoundError, match="absent.onnx"):
        voice_from_env()


def test_voice_from_env_rejects_unknown_choice(monkeypatch):
    monkeypatch.setenv("PIPELINE_VOICE", "elevenlabs")
    from pipeline.config import voice_from_env

    with pytest.raises(ValueError, match="PIPELINE_VOICE='elevenlabs'"):
        voice_from_env()


def _text_height(font, text="Ayrton Senna"):
    from PIL import ImageDraw

    draw = ImageDraw.Draw(Image.new("RGB", (10, 10)))
    top, bottom = draw.textbbox((0, 0), text, font=font)[1::2]
    return bottom - top


def test_load_font_fallback_keeps_requested_size_and_warns(monkeypatch):
    """With DejaVu missing, the fallback used to be Pillow's ~10px default,
    so a 64px caption silently rendered unreadably small. It must now warn
    and still come back at roughly the size asked for."""
    real_truetype = video.ImageFont.truetype

    def missing(font=None, *args, **kwargs):
        # Only file lookups fail; load_default(size=...) itself goes
        # through truetype() with an in-memory font and must still work.
        if isinstance(font, (str, Path)):
            raise OSError("cannot open resource")
        return real_truetype(font, *args, **kwargs)

    monkeypatch.setattr(video.ImageFont, "truetype", missing)
    with pytest.warns(RuntimeWarning, match="DejaVuSans-Bold.ttf"):
        font = video._load_font(64, bold=True)
    assert _text_height(font) > 32


def test_load_font_does_not_warn_when_dejavu_loads(monkeypatch, recwarn):
    sentinel = object()
    monkeypatch.setattr(video.ImageFont, "truetype", lambda *a, **k: sentinel)
    assert video._load_font(40) is sentinel
    assert not [w for w in recwarn if issubclass(w.category, RuntimeWarning)]


def _stub_line(tmp_path):
    from pipeline.tts import VoiceLine

    return VoiceLine(text="Senna took pole", wav_path=tmp_path / "line_00.wav", duration_seconds=1.0)


def test_one_skyline_is_shared_by_every_line_in_a_clip(monkeypatch, tmp_path):
    """The block layout is seeded once per clip, not once per line.

    The class docstring used to claim a skyline "unique to each line
    (seeded by line index)" while assemble_video has only ever built one
    renderer and handed that same instance to every segment, and nothing
    passes a line index into frame() at all. Nothing asserted the real
    scope, so the wrong claim sat there against a README and a
    pipeline.py comment that both describe per topic seeding. Pinning it
    here means widening it to per line variation has to be a deliberate
    change to the BackgroundRenderer contract rather than something that
    drifts in unnoticed.
    """
    seen = []

    def record_segment(vl, label, background, work_dir, index):
        seen.append(background)
        return tmp_path / f"segment_{index}.mp4"

    monkeypatch.setattr(video, "_render_line_segment", record_segment)
    monkeypatch.setattr(
        video.subprocess, "run",
        lambda cmd, **kwargs: subprocess.CompletedProcess(cmd, 0, b"", b""),
    )

    background = VoxelDropBackground(seed=99)
    video.assemble_video(
        [_stub_line(tmp_path) for _ in range(3)],
        label="senna",
        work_dir=tmp_path / "frames",
        out_path=tmp_path / "out.mp4",
        background=background,
    )

    assert len(seen) == 3
    assert all(bg is background for bg in seen)
    # Same instance, and _render_line_segment restarts elapsed at zero for
    # every line, so the opening frame of the first and last caption card
    # are the same image rather than two different skylines.
    assert seen[0].frame(0, 0.0).tobytes() == seen[-1].frame(0, 0.0).tobytes()


def test_assemble_video_rejects_missing_music_before_rendering(monkeypatch, tmp_path):
    """The music path used to be checked only at mix time, i.e. after every
    frame had been drawn, encoded and concatenated. A bad path must now be
    reported before the first segment is rendered."""
    rendered = []
    monkeypatch.setattr(video, "_render_line_segment", lambda *a, **k: rendered.append(a))

    with pytest.raises(FileNotFoundError, match="doesn't exist"):
        video.assemble_video(
            [_stub_line(tmp_path)],
            label="senna",
            work_dir=tmp_path / "frames",
            out_path=tmp_path / "out.mp4",
            music_path=tmp_path / "nope.mp3",
        )

    assert rendered == []
    assert not (tmp_path / "frames").exists()


def test_resolve_music_path_rejects_a_directory(tmp_path):
    """exists() is true for a directory, so the old check let one through to
    ffmpeg, which failed at the very end of the run instead."""
    with pytest.raises(FileNotFoundError, match="is a directory"):
        video._resolve_music_path(tmp_path)


def test_resolve_music_path_accepts_a_real_file(tmp_path):
    track = tmp_path / "track.mp3"
    track.write_bytes(b"not really an mp3, but it is a file")
    assert video._resolve_music_path(str(track)) == track


def _mix_argv(monkeypatch, tmp_path):
    """The argv _mix_in_music hands ffmpeg, with ffmpeg itself stubbed out.
    The mix is one pass over two decoded audio streams, so what it does to
    the narration is decided entirely by the filter graph in here."""
    seen = {}
    monkeypatch.setattr(video, "_run_ffmpeg", lambda cmd: seen.setdefault("cmd", cmd))
    video._mix_in_music(
        tmp_path / "clip.mp4", tmp_path / "track.mp3", tmp_path / "out.mp4"
    )
    return seen["cmd"]


def test_music_mix_does_not_let_amix_halve_the_narration(monkeypatch, tmp_path):
    """amix divides its sum by the number of inputs unless normalize is
    turned off, so two inputs cost the narration 6.0 dB against the same
    clip rendered without music, whatever the track held, silence
    included. Ducking the music never came into it."""
    cmd = _mix_argv(monkeypatch, tmp_path)
    graph = cmd[cmd.index("-filter_complex") + 1]
    assert "normalize=0" in graph


def test_music_mix_keeps_the_voice_on_top_and_the_sum_in_range(monkeypatch, tmp_path):
    """With amix's division off the levels are this module's to get right:
    the music has to stay at its documented fraction of the narration, and
    the two together must not be able to sum past full scale."""
    assert video._MUSIC_GAIN / video._NARRATION_GAIN == pytest.approx(video._MUSIC_LEVEL)
    assert video._NARRATION_GAIN + video._MUSIC_GAIN == pytest.approx(1.0)

    cmd = _mix_argv(monkeypatch, tmp_path)
    graph = cmd[cmd.index("-filter_complex") + 1]
    assert f"volume={video._NARRATION_GAIN:.4f}" in graph
    assert f"volume={video._MUSIC_GAIN:.4f}" in graph


def test_music_mix_adds_the_track_without_dropping_the_narration(monkeypatch, tmp_path):
    """Both decoded audio streams reach the mix and the mixed result is what
    gets mapped out, so the narration is still in the finished clip rather
    than swapped out for the music. The picture is copied through
    untouched; only the audio is re-encoded."""
    cmd = _mix_argv(monkeypatch, tmp_path)
    graph = cmd[cmd.index("-filter_complex") + 1]
    assert "[0:a]" in graph
    assert "[1:a]" in graph
    assert cmd[cmd.index("-map") + 1] == "0:v"
    assert "[aout]" in cmd
    assert cmd[cmd.index("-c:v") + 1] == "copy"


def _caption_wrap(text):
    """_draw_caption's exact wrap setup: the 64px bold body face and the
    WIDTH - 160 text column it lays lines out in."""
    from PIL import ImageDraw

    draw = ImageDraw.Draw(Image.new("RGB", (WIDTH, HEIGHT)))
    font = video._load_font(64, bold=True)
    max_width = WIDTH - 160
    lines = video._wrap_text(draw, text, font, max_width)
    widths = [draw.textlength(line, font=font) for line in lines]
    return lines, widths, max_width


def test_wrap_text_keeps_ordinary_text_inside_the_column():
    lines, widths, max_width = _caption_wrap(
        "Ayrton Senna took pole at Monaco in 1988 by a margin nobody has "
        "come close to since, and he did it on his eleventh lap."
    )
    assert len(lines) > 1
    assert all(w <= max_width for w in widths)


def test_wrap_text_splits_a_word_too_wide_for_the_column():
    """A word wider than the text column used to be appended as its own
    line regardless. _draw_caption draws every line at a fixed x=80 with
    no clipping, so that line ran off the right edge of the 1080px frame
    with nothing reporting it. A URL in an LLM written hook is the
    realistic trigger."""
    text = "Watch the lap at youtube.com/watch?v=dQw4w9WgXcQ right now"
    lines, widths, max_width = _caption_wrap(text)
    assert all(w <= max_width for w in widths), [
        line for line, w in zip(lines, widths) if w > max_width
    ]
    # the URL could not have survived whole, so it must have been split
    assert not any("youtube.com/watch?v=dQw4w9WgXcQ" in line for line in lines)


def test_wrap_text_loses_no_characters_when_it_splits():
    """Splitting must be a reflow, not an edit: no character dropped and
    no hyphen or ellipsis invented, because in a URL or a hashtag an
    added character changes what the viewer reads the link or tag to be."""
    text = "Senna's #BrazilianGrandPrixNineteenNinetyOne drive was unreal"
    lines, _, _ = _caption_wrap(text)
    assert "".join(line.replace(" ", "") for line in lines) == "".join(text.split())


def test_wrap_text_does_not_split_a_word_that_fits_on_its_own_line():
    """The split path must only engage when starting a fresh line cannot
    help. A long-but-fitting word pushed onto its own line stays whole."""
    lines, widths, max_width = _caption_wrap("Senna Verstappen championship")
    assert all(w <= max_width for w in widths)
    assert "championship" in lines


def test_break_long_word_emits_no_empty_chunks_and_terminates():
    """A single character wider than the column has nothing left to
    split, so it is emitted as-is. The guard that allows that must not
    also let an empty chunk through, which would render as a blank
    caption line and consume vertical space for nothing."""
    from PIL import ImageDraw

    draw = ImageDraw.Draw(Image.new("RGB", (WIDTH, HEIGHT)))
    font = video._load_font(64, bold=True)
    chunks = video._break_long_word(draw, "WWWWW", font, max_width=1)
    assert chunks == list("WWWWW")
    assert all(chunks)


# A body the script generator handed over as one paragraph instead of one
# line per fact, which is a clean parse for the plain text parser and so
# arrives at the video stage as a single very long caption.
_PARAGRAPH_BODY = (
    "Ayrton Senna took pole position at Monaco in 1988 by one point four two "
    "seconds over Alain Prost in the identical McLaren, then crashed out of "
    "the race while leading by nearly a minute, and later said he had been "
    "driving on instinct in a way he never experienced again. He went on to "
    "win the championship that year with eight victories, a record at the "
    "time, and Monaco became the race he was asked about for the rest of his "
    "career, not for the win he threw away but for the lap that preceded it, "
    "a lap his own team principal described as the fastest anyone had driven "
    "a Formula 1 car around a street circuit."
)


def _body_text_rows(img):
    """Rows of the frame that contain caption body text, by its exact colour."""
    px = img.load()
    rows = []
    for y in range(video.HEIGHT):
        for x in range(video.WIDTH):
            if px[x, y] == video.TEXT_COLOR:
                rows.append(y)
                break
    return rows


def test_fit_caption_keeps_an_ordinary_caption_at_the_full_body_size():
    img = Image.new("RGB", (video.WIDTH, video.HEIGHT), video.BG_COLOR)
    draw = video.ImageDraw.Draw(img)

    font, lines, line_height = video._fit_caption(
        draw, "Senna took pole at Monaco in 1988 by one point four two seconds.",
        video.WIDTH - 160, video._CAPTION_BOTTOM - video._CAPTION_TOP,
    )

    assert line_height == 84
    assert lines
    assert line_height * len(lines) <= video._CAPTION_BOTTOM - video._CAPTION_TOP


def test_fit_caption_shrinks_a_caption_that_would_not_fit_the_frame():
    img = Image.new("RGB", (video.WIDTH, video.HEIGHT), video.BG_COLOR)
    draw = video.ImageDraw.Draw(img)
    max_width = video.WIDTH - 160
    area = video._CAPTION_BOTTOM - video._CAPTION_TOP

    full_size_lines = video._wrap_text(
        draw, _PARAGRAPH_BODY, video._load_font(64, bold=True), max_width
    )
    assert 84 * len(full_size_lines) > area, "fixture no longer overflows the frame"

    font, lines, line_height = video._fit_caption(draw, _PARAGRAPH_BODY, max_width, area)

    assert line_height < 84
    assert line_height * len(lines) <= area
    assert all(draw.textlength(line, font=font) <= max_width for line in lines)


def test_fit_caption_never_shrinks_below_the_readable_floor():
    img = Image.new("RGB", (video.WIDTH, video.HEIGHT), video.BG_COLOR)
    draw = video.ImageDraw.Draw(img)

    _, _, line_height = video._fit_caption(
        draw, _PARAGRAPH_BODY * 20, video.WIDTH - 160,
        video._CAPTION_BOTTOM - video._CAPTION_TOP,
    )

    assert line_height >= round(video._MIN_BODY_FONT_SIZE * video._LINE_HEIGHT_RATIO)


def test_draw_caption_keeps_a_long_caption_inside_the_text_area():
    img = video._draw_caption(
        SolidBackground().frame(0, 0.0), _PARAGRAPH_BODY, "senna",
    )

    rows = _body_text_rows(img)
    assert rows, "no caption body text was drawn at all"
    assert min(rows) >= video._CAPTION_TOP, "caption runs into the label or off the top"
    assert max(rows) < video._CAPTION_BOTTOM, "caption runs off the bottom of the frame"


def test_draw_caption_leaves_a_short_caption_where_it_always_was():
    text = "Senna took pole at Monaco in 1988 by one point four two seconds."
    img = video._draw_caption(SolidBackground().frame(0, 0.0), text, "senna")

    probe = Image.new("RGB", (video.WIDTH, video.HEIGHT), video.BG_COLOR)
    draw = video.ImageDraw.Draw(probe)
    lines = video._wrap_text(draw, text, video._load_font(64, bold=True), video.WIDTH - 160)
    expected_top = (video.HEIGHT - 84 * len(lines)) // 2

    rows = _body_text_rows(img)
    assert rows
    assert expected_top <= min(rows) < expected_top + 84


# A topic long enough that its drawn label overflows the text column.
# It is chosen so the label fits the column as typed and only overflows
# once uppercased, which is the measurement _fit_label has to make.
_LONG_TOPIC = "hamilton-schumacher-record-chase-2020"


def _label_text_columns(img):
    """
    x positions of label coloured pixels, read from the band between the
    frame top and the accent rule so the rule's own pixels stay out.
    """
    px = img.load()
    cols = []
    for x in range(video.WIDTH):
        for y in range(120, 198):
            if px[x, y] == video.ACCENT_COLOR:
                cols.append(x)
                break
    return cols


def test_fit_label_keeps_an_ordinary_topic_at_the_full_label_size():
    img = Image.new("RGB", (video.WIDTH, video.HEIGHT), video.BG_COLOR)
    draw = video.ImageDraw.Draw(img)

    font = video._fit_label(draw, "HAMILTON VERSTAPPEN 2021", video.WIDTH - 160)

    assert font.size == video._LABEL_FONT_SIZE


def test_fit_label_shrinks_a_topic_too_wide_for_the_column():
    img = Image.new("RGB", (video.WIDTH, video.HEIGHT), video.BG_COLOR)
    draw = video.ImageDraw.Draw(img)
    max_width = video.WIDTH - 160
    label = _LONG_TOPIC.replace("-", " ").upper()

    full_size = video._load_font(video._LABEL_FONT_SIZE, bold=True)
    assert draw.textlength(label, font=full_size) > max_width, (
        "fixture no longer overflows the column"
    )

    font = video._fit_label(draw, label, max_width)

    assert font.size < video._LABEL_FONT_SIZE
    assert draw.textlength(label, font=font) <= max_width


def test_fit_label_measures_the_label_as_it_will_be_drawn():
    img = Image.new("RGB", (video.WIDTH, video.HEIGHT), video.BG_COLOR)
    draw = video.ImageDraw.Draw(img)
    max_width = video.WIDTH - 160
    as_typed = _LONG_TOPIC.replace("-", " ")

    full_size = video._load_font(video._LABEL_FONT_SIZE, bold=True)
    assert draw.textlength(as_typed, font=full_size) <= max_width, (
        "fixture no longer distinguishes the typed label from the drawn one"
    )

    img = video._draw_caption(SolidBackground().frame(0, 0.0), "Body.", _LONG_TOPIC)

    cols = _label_text_columns(img)
    assert cols, "no label was drawn at all"
    assert max(cols) <= video.WIDTH - 80, "label runs past the right margin"


def test_fit_label_never_shrinks_below_the_readable_floor():
    img = Image.new("RGB", (video.WIDTH, video.HEIGHT), video.BG_COLOR)
    draw = video.ImageDraw.Draw(img)

    font = video._fit_label(draw, "LONG TOPIC " * 40, video.WIDTH - 160)

    assert font.size >= video._MIN_LABEL_FONT_SIZE


def test_draw_caption_keeps_a_long_label_inside_the_frame():
    img = video._draw_caption(
        SolidBackground().frame(0, 0.0),
        "Senna took pole at Monaco in 1988.",
        _LONG_TOPIC,
    )

    cols = _label_text_columns(img)
    assert cols, "no label was drawn at all"
    assert min(cols) >= 80, "label starts left of the margin"
    assert max(cols) < video.WIDTH, "label runs off the right edge of the frame"
    assert max(cols) <= video.WIDTH - 80, "label runs past the right margin"


def test_draw_caption_leaves_a_short_label_where_it_always_was():
    label = "senna"
    img = video._draw_caption(
        SolidBackground().frame(0, 0.0), "Senna took pole at Monaco in 1988.", label,
    )

    probe = Image.new("RGB", (video.WIDTH, video.HEIGHT), video.BG_COLOR)
    draw = video.ImageDraw.Draw(probe)
    expected = draw.textlength(
        label.upper(), font=video._load_font(video._LABEL_FONT_SIZE, bold=True)
    )

    cols = _label_text_columns(img)
    assert cols
    assert min(cols) >= 80
    assert abs(max(cols) - (80 + expected)) <= 4


# The concat demuxer's list file is written by assemble_video and read
# back by ffmpeg, so the only thing that matters about a path in it is
# that the demuxer's quote parser recovers the path byte for byte.
# shlex stands in for that parser here: both take a single quoted
# string and both accept '\'' as a literal quote inside one.


def _parsed_back(path):
    import shlex

    entry = video._concat_entry(Path(path))
    assert entry.endswith("\n")
    fields = shlex.split(entry.rstrip("\n"))
    assert fields[0] == "file"
    return fields[1]


def test_concat_entry_quotes_an_ordinary_path():
    assert video._concat_entry(Path("/tmp/work/segment_00.mp4")) == (
        "file '/tmp/work/segment_00.mp4'\n"
    )


def test_concat_entry_escapes_a_single_quote_in_the_path():
    # A repo checked out under a directory with an apostrophe in it. The
    # unescaped form closed the quoted string early and ffmpeg reported
    # "Impossible to open .../Shantanus", naming neither the real path
    # nor the apostrophe that broke it.
    entry = video._concat_entry(Path("/home/s/Shantanu's projects/seg_00.mp4"))
    assert entry == "file '/home/s/Shantanu'\\''s projects/seg_00.mp4'\n"


@pytest.mark.parametrize(
    "path",
    [
        "/tmp/outputs/_work/senna/segment_00.mp4",
        "/home/s/Shantanu's projects/content-pipeline/outputs/seg_01.mp4",
        "/tmp/it's/o'clock/seg_02.mp4",
        "/tmp/'leading/seg_03.mp4",
        "/tmp/trailing'/seg_04.mp4",
        "/tmp/a space/and-dash/seg_05.mp4",
    ],
)
def test_concat_entry_round_trips_every_path_unchanged(path):
    assert _parsed_back(path) == path

# ffmpeg failure reporting. Every pass in stage 4 captured ffmpeg's stderr
# and then dropped it, so the two ways a pass fails both arrived without the
# one piece of information that explains them. tts.py already settled what
# the answer looks like for a subprocess backed stage; these pin the same
# contract for this one.


def _ffmpeg_exiting(monkeypatch, returncode, stderr):
    """Stand in for a real ffmpeg that exits non-zero. A shell script cannot
    play ffmpeg here, because _run_ffmpeg passes -hide_banner and sh refuses
    it, so the failure under test is injected at subprocess.run instead."""
    def failing(cmd, **kwargs):
        raise subprocess.CalledProcessError(returncode, cmd, b"", stderr)

    monkeypatch.setattr(video.subprocess, "run", failing)


def test_run_ffmpeg_surfaces_ffmpegs_own_stderr(monkeypatch):
    """A failing pass used to arrive as an argv dump plus "returned non-zero
    exit status 1", with the line naming the actual problem discarded."""
    _ffmpeg_exiting(monkeypatch, 1, b"[mov] moov atom not found\nbad.mp4: Invalid data found")

    with pytest.raises(RuntimeError) as excinfo:
        video._run_ffmpeg(["ffmpeg", "-y", "-i", "bad.mp4", "out.mp4"])
    message = str(excinfo.value)
    assert "moov atom not found" in message
    assert "Invalid data found" in message
    assert "exit status 1" in message


def test_run_ffmpeg_keeps_only_the_tail_of_a_long_stderr(monkeypatch):
    """ffmpeg is chatty on the way to an error. The last lines are the ones
    that say what broke."""
    noise = b"\n".join(b"  configuration: --enable-everything" for _ in range(40))
    _ffmpeg_exiting(monkeypatch, 1, noise + b"\nheight not divisible by 2")

    with pytest.raises(RuntimeError) as excinfo:
        video._run_ffmpeg(["ffmpeg", "-y", "out.mp4"])
    message = str(excinfo.value)
    assert "height not divisible by 2" in message
    assert message.count("configuration") <= 9


def test_run_ffmpeg_names_the_output_of_the_pass_that_failed(monkeypatch):
    """Four different passes call ffmpeg. The output path is what tells them
    apart, and ffmpeg's own grammar puts it last."""
    _ffmpeg_exiting(monkeypatch, 1, b"some failure")

    with pytest.raises(RuntimeError, match=r"_no_music\.mp4"):
        video._run_ffmpeg(
            ["ffmpeg", "-y", "-f", "concat", "-i", "concat.txt", "/tmp/_no_music.mp4"]
        )


def test_run_ffmpeg_reports_an_empty_stderr_rather_than_an_empty_message(monkeypatch):
    _ffmpeg_exiting(monkeypatch, 2, b"")

    with pytest.raises(RuntimeError, match="wrote nothing to stderr"):
        video._run_ffmpeg(["ffmpeg", "-y", "out.mp4"])


def test_run_ffmpeg_names_a_missing_binary_and_how_to_install_it(monkeypatch):
    """ffmpeg is absent on a stock Windows or macOS machine, which used to
    surface as a bare FileNotFoundError naming the executable only."""
    def missing_binary(*args, **kwargs):
        raise FileNotFoundError(2, "No such file or directory", "ffmpeg")

    monkeypatch.setattr(video.subprocess, "run", missing_binary)

    with pytest.raises(FileNotFoundError) as excinfo:
        video._run_ffmpeg(["ffmpeg", "-y", "out.mp4"])
    message = str(excinfo.value)
    assert "ffmpeg" in message
    assert "apt-get install -y ffmpeg" in message


def test_run_ffmpeg_hides_the_banner_without_touching_the_rest_of_the_argv():
    """The banner would otherwise fill the captured tail and push the real
    error out of it. It goes in here so no call site has to remember it."""
    seen = {}

    def record(cmd, **kwargs):
        seen["cmd"] = cmd
        return subprocess.CompletedProcess(cmd, 0, b"", b"")

    original = video.subprocess.run
    video.subprocess.run = record
    try:
        video._run_ffmpeg(["ffmpeg", "-y", "-i", "in.png", "out.mp4"])
    finally:
        video.subprocess.run = original

    assert seen["cmd"] == ["ffmpeg", "-hide_banner", "-y", "-i", "in.png", "out.mp4"]


def test_assemble_video_reports_a_failing_concat_instead_of_an_argv_dump(monkeypatch, tmp_path):
    """The concat pass is the last thing in a run, so its message is the one
    a user is most likely to be left holding."""
    monkeypatch.setattr(
        video, "_render_line_segment",
        lambda vl, label, background, work_dir, index: tmp_path / f"segment_{index}.mp4",
    )

    def failing_ffmpeg(cmd, **kwargs):
        raise subprocess.CalledProcessError(1, cmd, b"", b"concat.txt: Invalid data found")

    monkeypatch.setattr(video.subprocess, "run", failing_ffmpeg)

    with pytest.raises(RuntimeError, match="Invalid data found"):
        video.assemble_video(
            [_stub_line(tmp_path)],
            label="senna",
            work_dir=tmp_path / "frames",
            out_path=tmp_path / "out.mp4",
        )


def _animated_frame_count(monkeypatch, tmp_path, duration_seconds, fps=12):
    """Render one animated segment with ffmpeg stubbed out and report how
    many frames the picture ended up being."""
    monkeypatch.setattr(video, "_run_ffmpeg", lambda cmd: None)
    monkeypatch.setattr(video, "_draw_caption", lambda img, text, label: img)

    class _Background(video.BackgroundRenderer):
        def frame_rate(self):
            return fps

        def frame(self, frame_index, elapsed_seconds):
            return Image.new("RGB", (8, 8), (0, 0, 0))

    from pipeline.tts import VoiceLine

    line = VoiceLine(
        text="Senna took pole",
        wav_path=tmp_path / "line_00.wav",
        duration_seconds=duration_seconds,
    )
    video._render_line_segment(line, "senna", _Background(), tmp_path / "work", 0)
    return len(list((tmp_path / "work" / "anim_00").glob("f_*.png")))


def test_animated_segment_is_never_shorter_than_its_narration(monkeypatch, tmp_path):
    """The frame sequence is a stream with a real end, so under -shortest the
    picture running out first truncates the spoken line with it. Rounding to
    nearest did exactly that: a 2.54s line at 12fps became 30 frames, 2.5s of
    picture, and the encoded segment carried 2.507s of the 2.54s of audio.
    The picture has to cover the line, which means rounding up."""
    fps = 12
    duration = 2.54
    frames = _animated_frame_count(monkeypatch, tmp_path, duration, fps=fps)
    assert frames == 31
    assert frames / fps >= duration


@pytest.mark.parametrize("duration", [0.01, 0.5, 1.0, 1.04, 2.54, 3.999, 7.3])
def test_animated_frame_count_covers_every_line_length(monkeypatch, tmp_path, duration):
    """One worked example proves the rounding direction; this pins the
    property itself across the line lengths espeak actually produces,
    including the exact multiples of a frame that must not gain a frame
    they don't need."""
    fps = 12
    frames = _animated_frame_count(monkeypatch, tmp_path, duration, fps=fps)
    assert frames / fps >= duration
    assert (frames - 1) / fps < duration


def test_animated_segment_renders_at_least_one_frame(monkeypatch, tmp_path):
    """A line whose wav is empty or near enough still has to produce a
    picture, otherwise ffmpeg is handed an image sequence with no images."""
    assert _animated_frame_count(monkeypatch, tmp_path, 0.0, fps=12) == 1


def test_every_voxel_column_is_visible_in_the_settled_skyline():
    """
    Every column's block has to come to rest somewhere the frame shows it.

    The resting row was drawn from randint(3, _ROWS - 1) against a _ROWS of
    17, where 1920px holds 16 rows of the 120px cell, and randint's bound is
    inclusive, so row 16 was reachable. A block drawn there spans y -120 to
    -6, entirely above the top edge: the column dropped to a rest it could
    not be seen at, and the idle bounce only ever pushed a few of its 114
    pixels back into frame before taking them out again. Nine columns drawn
    from fourteen rows meant close to half of all seeds lost a column from
    the skyline this way, the per topic seeds Pipeline.run derives included.

    Checked on the rendered pixels rather than on the row numbers, so the
    assertion is about what the frame shows and not about a copy of the
    geometry living in the test.
    """
    for seed in range(30):
        bg = VoxelDropBackground(seed=seed)
        px = bg.frame(0, 4.0).load()
        for col in range(bg._COLS):
            x = col * bg._CELL + bg._CELL // 2
            shades = {px[x, y] for y in range(HEIGHT)}
            assert len(shades) > 1, (
                f"seed {seed} column {col} (resting row {bg._targets[col]}) "
                f"draws no block anywhere in the frame"
            )
