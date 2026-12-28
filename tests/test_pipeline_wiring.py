"""
Tests for pipeline.py, the one module that knows all five stages.

Everything here is about wiring rather than rendering: which spelling of
a topic the pipeline names its own output from, which background instance
reaches the video stage, and what from_env builds. The subprocess backed
stages are driven through fakes, same reasoning as the rest of the suite,
so these run offline with no espeak-ng and no ffmpeg.
"""

import sys
import zlib
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pytest

import pipeline.pipeline as pipeline_module
from pipeline.pipeline import Pipeline, canonical_topic, caption_label
from pipeline.research import Fact, FactSource, StaticF1FactSource, LiveF1ApiFactSource
from pipeline.script_gen import Script, ScriptGenerator, TemplateScriptGenerator
from pipeline.tts import EspeakVoice, VoiceSynth
from pipeline.video import SolidBackground, VoxelDropBackground


class RecordingFactSource(FactSource):
    def __init__(self):
        self.topics_asked = []

    def get_facts(self, topic, limit=5):
        self.topics_asked.append(topic)
        return [Fact(text="Senna took pole by 1.4 seconds.", year=1988, category="record")]

    def topics(self):
        return ["senna"]


class RecordingScriptGenerator(ScriptGenerator):
    def __init__(self):
        self.topics_asked = []

    def generate(self, topic, facts):
        self.topics_asked.append(topic)
        return Script(hook="A hook.", lines=[f.text for f in facts], cta="A cta.")


class FakeVoice(VoiceSynth):
    def __init__(self):
        self.out_dirs = []

    def synthesize_lines(self, lines, out_dir):
        self.out_dirs.append(Path(out_dir))
        return [(line, Path(f"line_{i}.wav")) for i, line in enumerate(lines)]


@pytest.fixture
def captured_assembly(monkeypatch):
    """
    Replace assemble_video with a recorder. It is the one call that would
    otherwise render frames and shell out to ffmpeg, and every argument
    this module derives from the topic passes through it.
    """
    calls = []

    def recorder(voice_lines, label, work_dir, out_path, background, music_path=None):
        calls.append(
            {
                "voice_lines": voice_lines,
                "label": label,
                "work_dir": Path(work_dir),
                "out_path": Path(out_path),
                "background": background,
                "music_path": music_path,
            }
        )
        return Path(out_path)

    monkeypatch.setattr(pipeline_module, "assemble_video", recorder)
    return calls


def _pipeline(**kwargs):
    kwargs.setdefault("fact_source", RecordingFactSource())
    kwargs.setdefault("script_generator", RecordingScriptGenerator())
    kwargs.setdefault("voice_synth", FakeVoice())
    kwargs.setdefault("output_dir", Path("outputs"))
    return Pipeline(**kwargs)


# The four spellings used throughout. StaticF1FactSource resolves all of
# them to one set of facts, so by the project's own rule for topic
# sameness they are one topic, and the clip built from each is identical.
SPELLINGS = ["senna", "Senna", " senna ", "SENNA"]


def test_canonical_topic_folds_case_and_surrounding_whitespace():
    assert {canonical_topic(t) for t in SPELLINGS} == {"senna"}


def test_canonical_topic_leaves_the_inside_of_a_topic_alone():
    # Only the ends and the case are not load bearing. The dash in a live
    # topic and any inner spacing are part of the topic itself.
    assert canonical_topic("Max_Verstappen-2024") == "max_verstappen-2024"
    assert canonical_topic("  monaco 1984  ") == "monaco 1984"


def test_canonical_topic_matches_the_fact_sources_own_lookup_rule():
    # The two rules are spelled separately on purpose, see the docstring
    # on canonical_topic. This asserts they still agree, so that if one
    # ever moves the other is known to need a decision rather than
    # drifting quietly, which is the bug the static source already had.
    for spelling in SPELLINGS + ["Max_Verstappen-2024", "  monaco 1984  "]:
        assert canonical_topic(spelling) == StaticF1FactSource._topic_key(spelling)


def test_one_topic_spelled_four_ways_writes_one_file(captured_assembly):
    for spelling in SPELLINGS:
        _pipeline().run(spelling)

    written = {call["out_path"] for call in captured_assembly}
    assert written == {Path("outputs/senna.mp4")}


def test_one_topic_spelled_four_ways_builds_in_one_work_directory(captured_assembly):
    voice = FakeVoice()
    for spelling in SPELLINGS:
        _pipeline(voice_synth=voice).run(spelling)

    assert {call["work_dir"] for call in captured_assembly} == {
        Path("outputs/_work/senna/frames")
    }
    assert set(voice.out_dirs) == {Path("outputs/_work/senna/audio")}


def test_one_topic_spelled_four_ways_gets_one_skyline(captured_assembly):
    # The reseed comment in run() states the seed has to be the same on
    # every run for the same topic, which is why it is a crc32 and not
    # hash(). Keyed on the raw string it was not: a topic typed with
    # different capitalisation drew a different block field.
    for spelling in SPELLINGS:
        _pipeline(background=VoxelDropBackground()).run(spelling)

    skylines = {tuple(call["background"]._targets) for call in captured_assembly}
    assert len(skylines) == 1

    expected = VoxelDropBackground(seed=zlib.crc32(b"senna"))
    assert skylines == {tuple(expected._targets)}


def test_different_topics_still_get_different_skylines(captured_assembly):
    # The point of the reseed is that topics do not all share one layout,
    # so folding spellings together must not fold topics together.
    for topic in ["senna", "prost", "monaco-1984"]:
        _pipeline(background=VoxelDropBackground()).run(topic)

    skylines = {tuple(call["background"]._targets) for call in captured_assembly}
    assert len(skylines) == 3


def test_the_caption_label_carries_no_surrounding_whitespace(captured_assembly):
    _pipeline().run(" monaco-1984 ")
    assert captured_assembly[-1]["label"] == "monaco 1984"


def test_caption_label_leaves_a_topic_with_no_separators_alone():
    assert caption_label("senna") == "senna"


def test_the_caption_label_reads_every_topic_separator_as_a_word_break(captured_assembly):
    # The README's own worked example for the live fact source. Both
    # separators a topic is documented to hold are drawn as spaces, so
    # the card is headed with a name instead of with an identifier.
    _pipeline().run("max_verstappen-2024")
    assert captured_assembly[-1]["label"] == "max verstappen 2024"


def test_the_label_is_the_only_place_the_underscore_is_folded(captured_assembly):
    # The other two things the topic reaches are keys, not prose. The
    # hashtag may legally hold an underscore and that output is already
    # published, and the driverId has to stay the id the API knows.
    result = _pipeline().run("max_verstappen-2024")

    assert result.topic == "max_verstappen-2024"
    assert result.metadata.hashtags[-1] == "#Max_verstappen2024"


def test_the_stages_are_handed_the_callers_own_spelling(captured_assembly):
    # Deliberate, and the other half of the contract: what makes two
    # topics the same lookup or the same prompt belongs to the stage, not
    # to this module. The live source normalises nothing, so canonicalising
    # on its behalf here would be this module deciding its rule for it.
    facts = RecordingFactSource()
    scripts = RecordingScriptGenerator()
    _pipeline(fact_source=facts, script_generator=scripts).run(" Senna ")

    assert facts.topics_asked == [" Senna "]
    assert scripts.topics_asked == [" Senna "]


def test_the_result_reports_the_topic_it_actually_built(captured_assembly):
    result = _pipeline().run(" Senna ")

    assert result.topic == "senna"
    assert result.video_path == Path("outputs/senna.mp4")
    assert result.script.hook == "A hook."
    assert result.metadata.hashtags[-1] == "#Senna"


def test_a_background_that_is_not_a_voxel_field_is_passed_through(captured_assembly):
    # Only VoxelDropBackground is reseeded. Anything else has to arrive at
    # the video stage as the instance the caller handed over.
    background = SolidBackground()
    _pipeline(background=background).run("senna")

    assert captured_assembly[-1]["background"] is background


def test_a_voxel_seed_passed_to_the_constructor_is_still_discarded(captured_assembly):
    # Pinning what happens today, not what should. run() reseeds by
    # discarding the instance it was given, so an explicitly chosen seed
    # loses to the per topic one. Whether an explicit seed should outrank
    # per topic reproducibility is an open question on the one documented
    # way to inject a background; this is the test to change when it is
    # answered.
    _pipeline(background=VoxelDropBackground(seed=42)).run("senna")

    chosen = VoxelDropBackground(seed=42)
    per_topic = VoxelDropBackground(seed=zlib.crc32(b"senna"))
    arrived = captured_assembly[-1]["background"]

    assert tuple(arrived._targets) != tuple(chosen._targets)
    assert tuple(arrived._targets) == tuple(per_topic._targets)


def test_from_env_wires_the_documented_zero_setup_defaults(monkeypatch, tmp_path):
    for var in ("PIPELINE_FACTS", "PIPELINE_SCRIPT", "PIPELINE_VOICE",
                "PIPELINE_BACKGROUND", "PIPELINE_MUSIC_PATH"):
        monkeypatch.delenv(var, raising=False)

    built = Pipeline.from_env(output_dir=tmp_path)

    assert isinstance(built.fact_source, StaticF1FactSource)
    assert isinstance(built.script_generator, TemplateScriptGenerator)
    assert isinstance(built.voice_synth, EspeakVoice)
    assert isinstance(built.background, SolidBackground)
    assert built.music_path is None
    assert built.output_dir == tmp_path


def test_from_env_takes_every_selector_from_the_environment(monkeypatch, tmp_path):
    track = tmp_path / "bed.mp3"
    monkeypatch.setenv("PIPELINE_FACTS", "live")
    monkeypatch.setenv("PIPELINE_BACKGROUND", "voxel")
    monkeypatch.setenv("PIPELINE_MUSIC_PATH", str(track))
    monkeypatch.delenv("PIPELINE_SCRIPT", raising=False)
    monkeypatch.delenv("PIPELINE_VOICE", raising=False)

    built = Pipeline.from_env()

    assert isinstance(built.fact_source, LiveF1ApiFactSource)
    assert isinstance(built.background, VoxelDropBackground)
    assert built.music_path == track
    # Not passed, so the signature default rather than an env lookup.
    assert built.output_dir == Path("outputs")


def test_from_env_lets_a_bad_selector_fail_rather_than_defaulting(monkeypatch):
    monkeypatch.setenv("PIPELINE_FACTS", "api")

    with pytest.raises(ValueError, match="PIPELINE_FACTS='api'"):
        Pipeline.from_env()
