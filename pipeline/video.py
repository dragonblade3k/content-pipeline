"""
Stage 4: video.py

Turns synced voice lines into a finished vertical video, one caption
card per line, timed to that line's narration, concatenated into a
single mp4.

Same interface pattern as the rest of the pipeline: BackgroundRenderer
is the contract, SolidBackground is the default (a flat color card,
zero motion, zero risk) and VoxelDropBackground is the animated
upgrade, a procedurally generated field of colored blocks, drawn
entirely with Pillow and basic trig, no external assets. That
"colored blocks bouncing behind the text" look is deliberately generic
rather than a copy of any specific game's textures, characters, or
branding: real Minecraft footage (or any other copyrighted stock
footage) is exactly the exposure flagged as a real risk once a
pipeline like this runs across many clips, scraping "no copyright"
reuploads off YouTube doesn't actually clear that risk, it just hides
it. Generating the motion instead of sourcing it sidesteps the
question entirely, and it's also just a better fit for a from-scratch
portfolio piece than an unattributed clip would be.

assemble_video also optionally mixes a background music track under
the narration via ffmpeg. No track ships with this repo, on purpose:
music is exactly the kind of asset that's either real money
(licensing) or a real name attached (attribution), and neither of
those is something to bundle silently into someone else's repo. See
README "Adding background music" for where to get one for free and
how to point PIPELINE_MUSIC_PATH at it.
"""
from abc import ABC, abstractmethod
from pathlib import Path
from typing import List, Optional, Tuple
import math
import random
import subprocess
import warnings

from PIL import Image, ImageDraw, ImageFont

from .tts import VoiceLine

WIDTH, HEIGHT = 1080, 1920
BG_COLOR = (12, 14, 20)
ACCENT_COLOR = (226, 149, 77)
TEXT_COLOR = (237, 235, 230)

_FONT_DIR = "/usr/share/fonts/truetype/dejavu"

_BLOCK_COLORS = [
    (76, 175, 80), (33, 150, 243), (255, 152, 0),
    (156, 39, 176), (244, 67, 54), (0, 188, 212),
]


def _load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    """
    DejaVu is the intended caption face. If the absolute path misses,
    Pillow's truetype() also searches the system font directories by
    file name, so this only falls through when DejaVu isn't installed
    anywhere Pillow looks, which is the normal state of a stock Windows
    or macOS machine. The fallback must keep the requested size:
    load_default() with no argument is a roughly 10px face, which on a
    1080x1920 frame yields a finished mp4 whose captions nobody can
    read, with nothing reporting that anything went wrong.
    """
    name = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    try:
        return ImageFont.truetype(f"{_FONT_DIR}/{name}", size)
    except OSError:
        pass
    warnings.warn(
        f"{name} not found in {_FONT_DIR} or the system font directories, "
        "falling back to Pillow's built-in font. Captions will render, but "
        "install DejaVu (e.g. the fonts-dejavu-core package) for the "
        "intended typeface.",
        RuntimeWarning,
        stacklevel=2,
    )
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        # Pillow < 10.1 has no size parameter; requirements.txt still
        # allows 10.0, so degrade to the small bitmap face there.
        return ImageFont.load_default()


def _break_long_word(draw: ImageDraw.ImageDraw, word: str, font: ImageFont.FreeTypeFont,
                     max_width: int) -> List[str]:
    """
    Split a single word that cannot fit on a line of its own into
    chunks that each do. Breaks between characters rather than
    inserting a hyphen: these captions carry URLs and hashtags, where a
    hyphen would read as part of the text and change what the viewer
    thinks the link or tag actually is.

    A lone character wider than max_width is still emitted, since there
    is nothing left to split. That keeps the loop finite and bounds the
    damage at one character instead of a whole word.
    """
    chunks, current = [], ""
    for ch in word:
        trial = current + ch
        if current and draw.textlength(trial, font=font) > max_width:
            chunks.append(current)
            current = ch
        else:
            current = trial
    if current:
        chunks.append(current)
    return chunks


def _wrap_text(draw: ImageDraw.ImageDraw, text: str, font: ImageFont.FreeTypeFont, max_width: int) -> List[str]:
    """
    Greedy word wrap. Every returned line fits inside max_width, which
    is the whole contract: _draw_caption trusts it and draws each line
    at a fixed x with no clipping, so a line that is too wide leaves
    the frame rather than being cut off at the edge.
    """
    words = text.split()
    lines, current = [], ""
    for word in words:
        trial = f"{current} {word}".strip()
        if draw.textlength(trial, font=font) <= max_width:
            current = trial
            continue
        if current:
            lines.append(current)
            current = ""
        if draw.textlength(word, font=font) <= max_width:
            current = word
            continue
        # The word will not fit on an empty line either, so no amount of
        # starting a new line helps; it has to be split.
        *head, current = _break_long_word(draw, word, font, max_width)
        lines.extend(head)
    if current:
        lines.append(current)
    return lines


class BackgroundRenderer(ABC):
    """
    Contract for whatever sits behind the caption text. `frame_rate()`
    is the signal assemble_video uses to decide how to render a line:
    1 means "static", call frame() once and hold it for the whole
    line's audio; anything higher means "animated", render that many
    frames per second for the line's duration and encode them as an
    image sequence.
    """

    @abstractmethod
    def frame(self, frame_index: int, elapsed_seconds: float) -> Image.Image:
        raise NotImplementedError

    def frame_rate(self) -> int:
        return 1


class SolidBackground(BackgroundRenderer):
    """The original, default background. Flat color, no motion, no risk."""

    def frame(self, frame_index: int, elapsed_seconds: float) -> Image.Image:
        return Image.new("RGB", (WIDTH, HEIGHT), BG_COLOR)


class VoxelDropBackground(BackgroundRenderer):
    """
    An original, procedurally animated block field: colored squares
    drop in from above, settle into a skyline, and idle with a small
    sine wave bounce once settled. That's the "something moving behind
    the text" energy the solid card doesn't have, generated from
    scratch rather than sourced from anywhere, so there's no footage,
    texture, or trademark to reason about. A dark overlay is blended on
    top so the caption text stays readable over the motion.

    One skyline per clip, not per line. The column heights and colors
    are drawn once in __init__ from `seed`, Pipeline.run seeds that from
    the topic, and assemble_video hands this single instance to every
    line while _render_line_segment restarts elapsed_seconds at zero for
    each. So a clip's layout is its own and reproducible on rerun, and
    the same blocks replay the same drop at the top of every caption
    card.

    This docstring used to claim a skyline "unique to each line (seeded
    by line index)", which the README and pipeline.py both contradict
    and nothing ever implemented: frame() receives a frame index within
    the current line and the elapsed seconds, so no line identity
    reaches this class at all. Varying per line would mean widening the
    BackgroundRenderer contract, which is a deliberate change to make
    rather than something to read into this class as written.
    """

    _COLS = 9
    _CELL = WIDTH // _COLS
    _FPS = 12
    _DROP_SECONDS = 1.2
    # The highest row a column may settle on. Rows are numbered from zero at
    # the bottom and a block at row r is drawn with its top edge at
    # HEIGHT - r*_CELL - _CELL, so the frame holds HEIGHT // _CELL of them and
    # the last one that clears the top edge is one below that count.
    #
    # The bound used to be `_ROWS - 1` against a `_ROWS = 17` that was never
    # the number of rows 1920px holds at a 120px cell, which is 16, and
    # randint's upper bound is inclusive, so row 16 was reachable. A block
    # there spans y -120 to -6: entirely above the frame. That column dropped
    # to a rest it could not be seen at, and the idle bounce pushed at most 13
    # of its 114 pixels back over the top edge and took them out again every
    # cycle, so it read as a sliver flickering along the frame's top rather
    # than as part of the skyline. Nine columns drawn from fourteen rows put
    # it in close to half of all seeds, which includes the per topic seeds
    # Pipeline.run derives, so a topic either had a full skyline or quietly
    # rendered one column short for every clip it ever produced.
    #
    # Derived from the geometry rather than written down as a second number,
    # since a count that disagreed with the frame it describes is what went
    # wrong in the first place.
    _TOP_ROW = HEIGHT // _CELL - 1

    # The row a column starts its drop from, one clear cell above the frame.
    # A block at row r has its top edge at HEIGHT - r*_CELL - _CELL, so row
    # HEIGHT // _CELL rests its bottom edge exactly on the frame's top edge
    # and one past that clears it by a full cell, mirroring the clearance the
    # start row already had on the side it was on.
    #
    # It started at row -2, which is below the bottom edge, so every column
    # rose into place from underneath rather than dropping onto it. The class
    # is named for a drop, _DROP_SECONDS and drop_progress time one, the
    # ease-out curve in frame() decelerates into the rest the way a falling
    # block does, and the class docstring, the README's upgrade section and
    # its closing notes all describe blocks dropping in and settling into a
    # skyline. The animation was the only thing that disagreed, and it
    # disagreed silently: a column that rises into row 7 and one that falls
    # into row 7 settle identically, so every frame past _DROP_SECONDS
    # matches either way and nothing downstream could notice. Only the first
    # 1.2 seconds of each caption card ran backwards.
    _START_ROW = HEIGHT // _CELL + 1

    def __init__(self, seed: int = 0):
        rng = random.Random(seed)
        self._targets = [rng.randint(3, self._TOP_ROW) for _ in range(self._COLS)]
        self._colors = [rng.choice(_BLOCK_COLORS) for _ in range(self._COLS)]

    def frame_rate(self) -> int:
        return self._FPS

    def frame(self, frame_index: int, elapsed_seconds: float) -> Image.Image:
        img = Image.new("RGB", (WIDTH, HEIGHT), BG_COLOR)
        draw = ImageDraw.Draw(img)
        drop_progress = min(1.0, elapsed_seconds / self._DROP_SECONDS)
        eased = 1 - (1 - drop_progress) ** 3
        for col in range(self._COLS):
            target_row = self._targets[col]
            row = self._START_ROW - eased * (self._START_ROW - target_row)
            if drop_progress >= 1.0:
                row = target_row + math.sin(elapsed_seconds * 2.0 + col) * 0.15
            x0 = col * self._CELL
            y0 = HEIGHT - int(row * self._CELL) - self._CELL
            x1, y1 = x0 + self._CELL - 6, y0 + self._CELL - 6
            draw.rectangle([x0, y0, x1, y1], fill=self._colors[col])
        overlay = Image.new("RGB", (WIDTH, HEIGHT), (0, 0, 0))
        return Image.blend(img, overlay, 0.45)


# The caption's text area. _wrap_text bounds the horizontal axis; these
# bound the vertical one, which nothing used to. The top clears the topic
# label and its accent rule, the bottom keeps the last line off the frame
# edge.
_CAPTION_TOP = 260
_CAPTION_BOTTOM = HEIGHT - 140
_BODY_FONT_SIZE = 64
_MIN_BODY_FONT_SIZE = 28
# 84px of leading at the 64px body size, held proportional as the body
# shrinks so a fitted block stays tight instead of airy.
_LINE_HEIGHT_RATIO = 84 / 64
# The topic label's size. It is one line sitting between the frame top
# and the accent rule, so it is fitted by shrinking rather than
# wrapping, see _fit_label.
_LABEL_FONT_SIZE = 40
_MIN_LABEL_FONT_SIZE = 20


def _fit_caption(draw: ImageDraw.ImageDraw, text: str, max_width: int,
                 max_height: int) -> Tuple[ImageFont.FreeTypeFont, List[str], int]:
    """
    Pick the largest body size whose wrapped caption fits the text area
    and return that font together with the lines and leading to draw.

    _wrap_text's contract covers one axis: every line it hands back fits
    inside max_width. Nothing covered the other one. A caption that
    wrapped to more lines than the frame is tall was still drawn from a
    start y centred on the frame, which goes negative, so the opening
    lines were cut off by the top edge, the closing ones by the bottom,
    and the lines between them ran straight through the topic label. The
    clip encoded and concatenated without complaint, same as the word
    too wide for the column did before it was split.

    One spoken line is one caption card, and a spoken line is only as
    short as stage 2 made it. The plain text body parser splits on
    newlines, so a model that answers with the body as a single
    paragraph rather than one line per fact yields a caption several
    hundred characters long. That is a clean parse and an ordinary
    Script everywhere else in the pipeline, so this is the only place
    that can catch it.

    Shrinking rather than cropping, because the words are the clip and a
    smaller line still reads. Wrapping has to be redone at each size,
    since how many lines a caption takes depends on the face being
    measured. The floor stops the fit from reaching a size nobody could
    read on a phone; it sits well past any caption a script produces,
    thousands of characters, and _draw_caption clamps a block that
    somehow still does not fit instead of starting it off frame.
    """
    size = _BODY_FONT_SIZE
    while True:
        font = _load_font(size, bold=True)
        lines = _wrap_text(draw, text, font, max_width)
        line_height = round(size * _LINE_HEIGHT_RATIO)
        if line_height * len(lines) <= max_height or size <= _MIN_BODY_FONT_SIZE:
            return font, lines, line_height
        size -= 4


def _fit_label(draw: ImageDraw.ImageDraw, label: str,
               max_width: int) -> ImageFont.FreeTypeFont:
    """
    Pick the largest label size that fits the text column on one line.

    Both of the body's axes are bounded now, _wrap_text for the width
    and _fit_caption for the height, and the topic label was the last
    text in the frame still drawn at a fixed x in a fixed size with
    neither. It overflowed the same silent way: the label is drawn from
    x=80 with no clipping, so one wider than the column runs past the
    right margin and off the frame, and being a single short line it
    passed through every check the body has. The longest topic this repo
    ships, "hamilton-verstappen-2021", already measures 664 of the 920px
    available, so the headroom is about nine characters, and the live
    fact source takes open ended "<driverId>-<season>" topics that come
    from no fixed list at all.

    Shrinking rather than wrapping, for a different reason than
    _fit_caption's: the label occupying one line is the assumption
    _CAPTION_TOP is measured against, and the accent rule under it is at
    a fixed y, so a second label line would have to run through one or
    the other. A fitted label does sit a little higher above the rule
    than a full size one, which is the cost of keeping the words.

    Measured on the uppercased string, since that is what gets drawn.
    Measuring the label as passed would under-measure every lowercase
    topic, which is all of them, and let through exactly the labels this
    exists to catch.
    """
    size = _LABEL_FONT_SIZE
    while True:
        font = _load_font(size, bold=True)
        if draw.textlength(label, font=font) <= max_width or size <= _MIN_LABEL_FONT_SIZE:
            return font
        size -= 2


def _draw_caption(img: Image.Image, text: str, label: str) -> Image.Image:
    draw = ImageDraw.Draw(img)
    max_width = WIDTH - 160

    label_text = label.upper()
    draw.text((80, 140), label_text, font=_fit_label(draw, label_text, max_width),
              fill=ACCENT_COLOR)
    draw.rectangle([80, 200, 280, 205], fill=ACCENT_COLOR)

    body_font, lines, line_height = _fit_caption(
        draw, text, max_width, _CAPTION_BOTTOM - _CAPTION_TOP
    )
    total_height = line_height * len(lines)
    # Centred on the frame exactly as before, then clamped into the text
    # area. A caption that already fitted is drawn where it always was.
    y = (HEIGHT - total_height) // 2
    if y + total_height > _CAPTION_BOTTOM:
        y = _CAPTION_BOTTOM - total_height
    y = max(y, _CAPTION_TOP)
    for line in lines:
        draw.text((80, y), line, font=body_font, fill=TEXT_COLOR)
        y += line_height
    return img


def render_caption_frame(text: str, label: str, out_path: Path) -> Path:
    """Kept for the static/default path: one solid-background frame, captioned."""
    img = _draw_caption(SolidBackground().frame(0, 0.0), text, label)
    img.save(out_path)
    return out_path


def _run_ffmpeg(cmd: List[str]) -> None:
    """
    Run one ffmpeg pass and turn its two failure modes into the kind of
    error the rest of this project raises.

    Same shape, and for the same reason, as _run_voice_tool in tts.py.
    Every stage that leans on something external says what went wrong
    and what to do about it; the four ffmpeg passes in this module were
    the last place that did not. `capture_output=True` sends ffmpeg's
    own stderr somewhere nobody reads it, so a pass that failed
    surfaced as CalledProcessError's default string: a twenty element
    argv dump followed by "returned non-zero exit status 1", with the
    one line that said "Invalid data found when processing input"
    discarded. A missing binary surfaced as a bare FileNotFoundError
    naming the executable, which is the normal state of a stock Windows
    or macOS machine, where ffmpeg is not installed and the README's
    Setup block never said to install it.

    This stage is the worst one to lose a message in. Encoding is the
    end of a run, so on the voxel background hundreds of full 1080x1920
    frames per line are already drawn and spent by the time ffmpeg is
    reached.

    The output path identifies which of the four passes failed. ffmpeg's
    own grammar puts it last, so cmd[-1] is it. -hide_banner is added
    here rather than at the call sites: it drops the version and build
    banner that would otherwise fill the captured tail, and suppresses
    nothing else.
    """
    cmd = [cmd[0], "-hide_banner", *cmd[1:]]
    try:
        subprocess.run(cmd, check=True, capture_output=True)
    except FileNotFoundError as e:
        raise FileNotFoundError(
            f"'{cmd[0]}' is not installed or not on PATH. Every clip is "
            "encoded and stitched with it. Install it with: "
            "sudo apt-get install -y ffmpeg"
        ) from e
    except subprocess.CalledProcessError as e:
        detail = (e.stderr or b"").decode("utf-8", "replace").strip()
        tail = "\n".join(detail.splitlines()[-10:])
        raise RuntimeError(
            f"'{cmd[0]}' failed with exit status {e.returncode} while "
            f"writing {cmd[-1]}."
            + (f" It reported:\n{tail}" if tail else " It wrote nothing to stderr.")
        ) from e


def _render_line_segment(vl: VoiceLine, label: str, background: BackgroundRenderer,
                          work_dir: Path, index: int) -> Path:
    work_dir.mkdir(parents=True, exist_ok=True)
    segment_path = work_dir / f"segment_{index:02d}.mp4"
    fps = background.frame_rate()

    if fps <= 1:
        frame_path = work_dir / f"frame_{index:02d}.png"
        _draw_caption(background.frame(0, 0.0), vl.text, label).save(frame_path)
        _run_ffmpeg(
            [
                "ffmpeg", "-y",
                "-loop", "1", "-i", str(frame_path),
                "-i", str(vl.wav_path),
                "-c:v", "libx264", "-tune", "stillimage",
                "-c:a", "aac", "-b:a", "192k",
                "-pix_fmt", "yuv420p",
                "-shortest",
                str(segment_path),
            ]
        )
        return segment_path

    frame_dir = work_dir / f"anim_{index:02d}"
    frame_dir.mkdir(parents=True, exist_ok=True)
    # Round up, never to nearest. The frame sequence is a real stream with a
    # real end, unlike the static path's "-loop 1" single frame, so with
    # -shortest the output stops at whichever of picture and narration runs
    # out first. Rounding to nearest let the picture be the shorter one by up
    # to half a frame, and the end of the spoken line was cut off with it: a
    # 2.54s line at 12fps rounded to 30 frames, 2.5s of picture, and the
    # encoded segment carried 2.507s of the 2.54s of audio. Ceiling makes the
    # picture at least as long as the line every time, which puts narration
    # back in charge of the cut and leaves -shortest trimming the spare
    # fraction of a frame off the end of the picture instead.
    n_frames = max(1, math.ceil(vl.duration_seconds * fps))
    for f in range(n_frames):
        elapsed = f / fps
        img = _draw_caption(background.frame(f, elapsed), vl.text, label)
        img.save(frame_dir / f"f_{f:04d}.png")

    _run_ffmpeg(
        [
            "ffmpeg", "-y",
            "-framerate", str(fps), "-i", str(frame_dir / "f_%04d.png"),
            "-i", str(vl.wav_path),
            "-c:v", "libx264", "-tune", "stillimage",
            "-c:a", "aac", "-b:a", "192k",
            "-pix_fmt", "yuv420p",
            "-shortest",
            str(segment_path),
        ]
    )
    return segment_path


def _resolve_music_path(music_path) -> Path:
    """
    Validated up front by assemble_video, not at mix time. Mixing is the
    last thing assemble_video does, so checking the path there means a
    typo in PIPELINE_MUSIC_PATH is only reported after every caption
    frame has been drawn, encoded and concatenated. On the voxel
    background that is hundreds of full 1080x1920 frames per line, all
    of it discarded for a path that was knowable before the first frame.

    is_file() rather than exists(): a directory exists, so the old check
    passed one straight through to ffmpeg, which then failed at the end
    of the run with its own message about an invalid input instead.
    """
    path = Path(music_path)
    if not path.is_file():
        detail = "is a directory, not a file" if path.is_dir() else "doesn't exist"
        raise FileNotFoundError(
            f"PIPELINE_MUSIC_PATH points at {path}, which {detail}. "
            "See README 'Adding background music' for where to get a free track."
        )
    return path


# How far under the narration the music bed sits, as a fraction of it.
# This is a ratio between the two tracks rather than a level against
# full scale, because what the setting is for is keeping the voice on
# top of the music.
_MUSIC_LEVEL = 0.12

# amix sums its inputs and then, unless normalize is turned off, divides
# that sum by however many inputs there were. With two of them it halved
# the narration, so setting PIPELINE_MUSIC_PATH made the voice 6.0 dB
# quieter than the same clip rendered without music, measured on the
# encoded output. It did so no matter what the track held, silence
# included, because the divisor is the input count and has nothing to do
# with the music: ducking the music to 12% never entered into where the
# narration landed, which is the opposite of what this module and the
# README both describe. It is also the quietest kind of wrong, since the
# clip renders, encodes and plays, it just plays with the voice pulled
# halfway down behind a bed that was supposed to sit under it.
#
# normalize=0 leaves a plain sum, which puts the levels back in this
# module's hands, and the two gains below scale the pair so the loudest
# the sum can reach is full scale instead of 1.12 of it. The music keeps
# its 0.12 ratio against the voice, and the voice gives up 0.98 dB
# against the no-music render rather than 6.02 dB.
_NARRATION_GAIN = 1 / (1 + _MUSIC_LEVEL)
_MUSIC_GAIN = _MUSIC_LEVEL / (1 + _MUSIC_LEVEL)


def _mix_in_music(video_path: Path, music_path: Path, out_path: Path) -> Path:
    """
    Loops the track if it's shorter than the video, ducks it to well
    under the narration, and mixes rather than replaces the narration
    track. Video stream is copied untouched, only audio is re-encoded.

    Both tracks are scaled here before the mix rather than left to
    amix's own normalisation, see _NARRATION_GAIN above for what that
    normalisation was doing to the narration.
    """
    _run_ffmpeg(
        [
            "ffmpeg", "-y",
            "-i", str(video_path),
            "-stream_loop", "-1", "-i", str(music_path),
            "-filter_complex",
            f"[0:a]volume={_NARRATION_GAIN:.4f}[narr];"
            f"[1:a]volume={_MUSIC_GAIN:.4f}[bg];"
            "[narr][bg]amix=inputs=2:normalize=0:duration=first:"
            "dropout_transition=2[aout]",
            "-map", "0:v", "-map", "[aout]",
            "-c:v", "copy", "-c:a", "aac", "-b:a", "192k",
            "-shortest",
            str(out_path),
        ]
    )
    return out_path


def _concat_entry(path: Path) -> str:
    """
    One line of the ffmpeg concat demuxer's list file, with the path
    quoted the way that demuxer actually parses.

    `-safe 0` already lets an absolute path through, so the remaining
    assumption in writing "file '<path>'" was that the path contains no
    single quote. A single quote inside the quoted string closes it
    early, and the demuxer reads the rest of the line as further
    arguments: a repo checked out under "Shantanu's projects" turned
    every segment into "Impossible to open .../Shantanus" followed by
    "concat.txt: No such file or directory", which names the list file
    rather than the path that broke and points nowhere near the
    apostrophe. The concat step is the last one in the run, so the whole
    render is already spent by then.

    The demuxer takes the shell's escape for this, ending the quoted
    string, emitting an escaped quote, and reopening it, so a literal
    quote is written as '\''. Every other character is already safe
    inside single quotes, which is why this is the only one handled.
    """
    return "file '{}'\n".format(str(path).replace("'", "'\\''"))


def assemble_video(
    voice_lines: List[VoiceLine],
    label: str,
    work_dir: Path,
    out_path: Path,
    background: Optional[BackgroundRenderer] = None,
    music_path: Optional[Path] = None,
) -> Path:
    background = background or SolidBackground()
    # Before anything is rendered, see _resolve_music_path.
    music_path = _resolve_music_path(music_path) if music_path else None
    work_dir.mkdir(parents=True, exist_ok=True)

    segment_paths = [
        _render_line_segment(vl, label, background, work_dir, i)
        for i, vl in enumerate(voice_lines)
    ]

    # utf-8 explicitly: the demuxer reads this file as utf-8, while
    # open() defaults to the locale encoding, so a non-ascii segment path
    # is written in something else entirely on a stock Windows shell.
    concat_list = work_dir / "concat.txt"
    with open(concat_list, "w", encoding="utf-8") as f:
        for p in segment_paths:
            f.write(_concat_entry(p.resolve()))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    concat_target = out_path if not music_path else work_dir / "_no_music.mp4"
    _run_ffmpeg(
        ["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", str(concat_list),
         "-c", "copy", str(concat_target)]
    )

    if music_path:
        _mix_in_music(concat_target, music_path, out_path)

    return out_path
