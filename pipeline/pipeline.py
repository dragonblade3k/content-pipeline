"""
pipeline.py

Wires the five stages together: research, script, voice, video, metadata.

This is the only file in the project that knows about all five stages.
Every stage module above only knows its own inputs and outputs, which
is the actual payoff of the interface pattern used throughout: dropping
in a live fact source, a real LLM, or a paid voice later is a one line
change here, not a rewrite spread across the codebase.
"""

import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from .research import FactSource, StaticF1FactSource
from .script_gen import ScriptGenerator, TemplateScriptGenerator, Script
from .tts import VoiceSynth, EspeakVoice
from .video import assemble_video, BackgroundRenderer, SolidBackground, VoxelDropBackground
from .metadata import generate_metadata, Metadata


@dataclass
class PipelineResult:
    topic: str
    script: Script
    metadata: Metadata
    video_path: Path


def canonical_topic(topic: str) -> str:
    """
    The one spelling of a topic that this file names its own output from.

    Surrounding whitespace and letter case do not make two topics into
    different topics, but everything run() derives from the topic itself
    used the caller's raw string: the mp4 it writes, the work directory it
    builds under, the label drawn on every caption card, and the per topic
    background seed. So "senna", "Senna" and " senna " built three files
    out of one topic, in three places, with three different block
    skylines, from facts, a script and a caption that were identical in
    all three. One of those three is also a file name with a space on
    either side of it.

    The seed is the part that was not merely untidy. The comment on the
    reseed in run() states that the seed has to come out the same on
    every run for the same topic, which is the whole reason it is a crc32
    of the topic rather than hash(). Keyed on the raw string it did not,
    for any topic typed a second time with different capitalisation.

    This is the same rule StaticF1FactSource._topic_key applies, and it is
    spelled separately here on purpose. That one answers what makes two
    topics the same lookup, which belongs to each fact source: the live
    source normalises nothing at all, and a source keyed on a case
    sensitive id would be within its rights. This one answers what makes
    two topics the same clip, which belongs here. They agree today.
    """
    return topic.strip().lower()


# The separators a topic is documented to hold, each read as a word break
# when the topic is shown to a viewer rather than used as a key.
_LABEL_SEPARATORS = str.maketrans({"-": " ", "_": " "})


def caption_label(topic: str) -> str:
    """
    The topic as it is drawn across the top of every caption card.

    A topic is an identifier, and the separators inside one are word
    breaks to a reader. Only the hyphen was spelled as one. The
    underscore is the other separator a topic is documented to hold: the
    live fact source takes "<driverId>-<season>" pairs, and the README's
    own worked example of one is "max_verstappen-2024", because Ergast
    disambiguates Max against his father Jos, who also raced. So every
    caption card of that clip was headed "MAX_VERSTAPPEN 2024", one
    separator read as a space and the other left sitting inside a name,
    on the very topic form the README puts in front of the reader first.

    Nothing else derived from the topic changes with it, and that split
    is the point. The hashtag keeps its underscore deliberately, since a
    tag may legally hold one and folding it would rewrite output already
    published, and the driverId in the API path has to stay the id the
    API knows it by. This is the only place the topic is text somebody
    reads instead of a key something is looked up by.
    """
    return topic.translate(_LABEL_SEPARATORS)


class Pipeline:
    def __init__(
        self,
        fact_source: Optional[FactSource] = None,
        script_generator: Optional[ScriptGenerator] = None,
        voice_synth: Optional[VoiceSynth] = None,
        output_dir: Path = Path("outputs"),
        background: Optional[BackgroundRenderer] = None,
        music_path: Optional[Path] = None,
    ):
        self.fact_source = fact_source or StaticF1FactSource()
        self.script_generator = script_generator or TemplateScriptGenerator()
        self.voice_synth = voice_synth or EspeakVoice()
        self.output_dir = Path(output_dir)
        self.background = background or SolidBackground()
        self.music_path = music_path

    @classmethod
    def from_env(cls, output_dir: Path = Path("outputs")) -> "Pipeline":
        """
        Build a Pipeline from PIPELINE_FACTS / PIPELINE_SCRIPT / PIPELINE_VOICE /
        PIPELINE_BACKGROUND / PIPELINE_MUSIC_PATH environment variables, see
        config.py for the full list and defaults. This is how you connect
        the free upgrades (live facts, a local Ollama model, neural voice,
        an animated background, background music) without editing any code.
        """
        from .config import (
            fact_source_from_env,
            script_generator_from_env,
            voice_from_env,
            background_from_env,
            music_path_from_env,
        )

        return cls(
            fact_source=fact_source_from_env(),
            script_generator=script_generator_from_env(),
            voice_synth=voice_from_env(),
            output_dir=output_dir,
            background=background_from_env(),
            music_path=music_path_from_env(),
        )

    def run(self, topic: str) -> PipelineResult:
        facts = self.fact_source.get_facts(topic)
        script = self.script_generator.generate(topic, facts)
        metadata = generate_metadata(topic, script)

        # The three stages above are handed the caller's own string,
        # because what makes two topics the same lookup or the same
        # prompt is each stage's rule and not this one's. Everything
        # below is this pipeline naming, placing, seeding and reporting
        # its own output, so it settles on one spelling first.
        topic = canonical_topic(topic)

        work_dir = self.output_dir / "_work" / topic
        voice_lines = self.voice_synth.synthesize_lines(script.all_lines(), work_dir / "audio")

        # Re-seed a per-topic layout so different topics don't all get the
        # identical block skyline. zlib.crc32 rather than hash() because
        # str hashing is randomized per process by default, this needs to
        # be the same seed on every run for the same topic.
        background = self.background
        if isinstance(background, VoxelDropBackground):
            background = VoxelDropBackground(seed=zlib.crc32(topic.encode()))

        out_path = self.output_dir / f"{topic}.mp4"
        video_path = assemble_video(
            voice_lines,
            label=caption_label(topic),
            work_dir=work_dir / "frames",
            out_path=out_path,
            background=background,
            music_path=self.music_path,
        )

        return PipelineResult(topic=topic, script=script, metadata=metadata, video_path=video_path)
