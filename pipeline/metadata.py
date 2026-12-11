"""
Stage 5: metadata.py

Generates the title, caption, and hashtags that ship with the finished
clip. Template based and deterministic on purpose, a good caption here
is mostly consistent formatting and a stable hashtag set, not creative
writing, so it doesn't need an LLM call to do a solid job.
"""

import re
from dataclasses import dataclass
from typing import List, Optional

from .script_gen import Script

_BASE_HASHTAGS = ["#F1", "#Formula1", "#F1Facts", "#Motorsport"]

# A hashtag ends at the first character the platform doesn't read as part
# of the tag, so every character outside this set is a word boundary to
# split on rather than something to carry through into the tag. Underscore
# stays in deliberately: it is legal inside a tag, and the documented live
# topic form is "<driverId>-<season>" with driver ids like
# "max_verstappen", so folding it would silently rewrite existing output.
_TAG_BOUNDARY = re.compile(r"[^0-9A-Za-z_]+")

# The title cap platforms show without truncating, and the budget a cut
# title gets: three characters short of the cap, so the ellipsis that
# marks the cut fits inside it rather than pushing the title past it.
_TITLE_MAX = 60
_TITLE_CUT = 57


@dataclass
class Metadata:
    title: str
    caption: str
    hashtags: List[str]

    def caption_with_hashtags(self) -> str:
        return f"{self.caption}\n\n{' '.join(self.hashtags)}"


def _topic_hashtag(topic: str) -> Optional[str]:
    """
    Build the topic specific hashtag, or None if the topic holds nothing a
    hashtag can be made of. Returning None rather than a bare "#" keeps a
    character that isn't a tag out of the caption.
    """
    parts = [part for part in _TAG_BOUNDARY.split(topic) if part]
    if not parts:
        return None
    return "#" + "".join(part.capitalize() for part in parts)


def _single_line(text: str) -> str:
    """
    Collapse every run of whitespace to one space.

    The title is a single line field on every platform this clip is cut
    for, and the hook it is built from is not guaranteed to be one line.
    _split_script_response captures a HOOK section that spans newlines
    on purpose, so that a model answering with the hook on the line
    after the label, or wrapped across two lines, still parses. Both of
    those arrive here with a newline inside the hook, and the title went
    out carrying it: a two line title, which an upload field either
    rejects or silently mangles, with nothing in the pipeline looking at
    it again between here and the finished metadata.

    It also has to run before the length check, not after, because the
    check is what decides whether the title is cut at all, and a newline
    counted toward the 60 characters while contributing nothing a reader
    can see.
    """
    return " ".join(text.split())


def _shorten_title(title: str) -> str:
    """
    Cut an over long title to fit, preferring a word boundary.

    The boundary is a preference, not a rule, which is the part the
    first cut of this got wrong. Backing up to the last space in the
    budget avoids ending mid word, and that is worth losing one word
    for. It is not worth losing the title for, and backing up
    unconditionally did exactly that whenever the only space in the
    budget sat near the front: a hook opening with one very long
    token, the kind the body already splits captions for, came back as
    "A...", four characters standing in for a sixty-five character
    hook, and that string became the clip's title.

    So the boundary cut is kept only while it leaves more than half the
    budget standing. Past that the word being avoided is longer than
    the title itself, and a reader is better served by a legible cut
    mid word than by the one short word in front of it.

    A budget that already ends on a word boundary keeps every word in
    it, which is why the boundary is tested before the backing up
    happens rather than after trailing spaces are trimmed off: trimming
    first makes the budget look as though it ended mid word, and the
    last word in it, one that fitted whole, gets dropped for nothing.

    Trailing whitespace comes off before the ellipsis is appended, so
    that a budget ending inside a run of spaces does not produce
    "title ..." with the gap still in it.
    """
    head = title[:_TITLE_CUT]
    if head.endswith(" ") or title[_TITLE_CUT] == " ":
        cut = head.rstrip()
    elif " " in head:
        cut = head.rsplit(" ", 1)[0].rstrip()
    else:
        cut = head
    if len(cut) * 2 < _TITLE_CUT:
        cut = head.rstrip()
    return cut + "..."


def generate_metadata(topic: str, script: Script) -> Metadata:
    title = _single_line(script.hook).rstrip(".!?")
    if len(title) > _TITLE_MAX:
        title = _shorten_title(title)

    hashtags = list(_BASE_HASHTAGS)
    topic_tag = _topic_hashtag(topic)
    if topic_tag is not None:
        hashtags.append(topic_tag)

    return Metadata(title=title, caption=script.hook, hashtags=hashtags)
