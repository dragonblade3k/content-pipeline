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


def generate_metadata(topic: str, script: Script) -> Metadata:
    title = script.hook.rstrip(".!?")
    if len(title) > 60:
        title = title[:57].rsplit(" ", 1)[0] + "..."

    hashtags = list(_BASE_HASHTAGS)
    topic_tag = _topic_hashtag(topic)
    if topic_tag is not None:
        hashtags.append(topic_tag)

    return Metadata(title=title, caption=script.hook, hashtags=hashtags)
