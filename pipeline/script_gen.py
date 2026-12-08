"""
Stage 2: script_gen.py

Turns a topic's facts into a short spoken script for a 30 to 45 second clip.

Same interface pattern as research.py: ScriptGenerator is the contract.
TemplateScriptGenerator is a deterministic, fully offline implementation
that works today with zero setup, useful for testing the rest of the
pipeline without spending API credits. AnthropicScriptGenerator is a
real LLM backed implementation wired to an environment variable so it
drops in the moment a key is available. Nothing in tts.py or video.py
needs to know or care which one produced the script, they only see a
Script object.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import List, Optional
import os

from .research import Fact


@dataclass
class Script:
    hook: str
    lines: List[str]
    cta: str

    def full_text(self) -> str:
        return " ".join([self.hook, *self.lines, self.cta])

    def all_lines(self) -> List[str]:
        """Every spoken line in order, used for caption timing in video.py."""
        return [self.hook, *self.lines, self.cta]


class ScriptGenerator(ABC):
    @abstractmethod
    def generate(self, topic: str, facts: List[Fact]) -> Script:
        raise NotImplementedError


class TemplateScriptGenerator(ScriptGenerator):
    """
    Deterministic, offline, no API key required. The hook isn't going to
    be as sharp as an LLM written one, but the output is honest, fully
    inspectable, and it means the pipeline runs end to end today with
    nothing to sign up for.
    """

    _HOOKS = {
        "record": "Here's a Formula 1 record most fans get wrong.",
        "history": "This moment changed Formula 1 forever.",
        "rivalry": "This rivalry defined a generation of Formula 1.",
        "controversy": "This is still one of F1's most argued about moments.",
        "engineering": "Here's the engineering story behind this.",
        "legacy": "Here's why this still matters in Formula 1 today.",
    }
    _DEFAULT_HOOK = "Here's something worth knowing about Formula 1."

    def generate(self, topic: str, facts: List[Fact]) -> Script:
        if not facts:
            raise ValueError(f"No facts to build a script from for '{topic}'")
        lead_category = facts[0].category
        hook = self._HOOKS.get(lead_category, self._DEFAULT_HOOK)
        lines = [fact.text for fact in facts]
        cta = "Follow for more Formula 1 history, one fact at a time."
        return Script(hook=hook, lines=lines, cta=cta)


class AnthropicScriptGenerator(ScriptGenerator):
    """
    Real LLM backed script writer. Reads ANTHROPIC_API_KEY from the
    environment, a key is never hardcoded in source. Raises a clear
    error if the key is missing instead of failing silently or quietly
    falling back to something else.
    """

    def __init__(self, model: str = "claude-sonnet-4-5-20250929"):
        self._model = os.environ.get("ANTHROPIC_MODEL", model)

    def generate(self, topic: str, facts: List[Fact]) -> Script:
        api_key = os.environ.get("ANTHROPIC_API_KEY")
        if not api_key:
            raise RuntimeError(
                "ANTHROPIC_API_KEY is not set. Export it before using "
                "AnthropicScriptGenerator, or pass TemplateScriptGenerator "
                "to the pipeline instead."
            )
        import anthropic  # imported lazily, this module has no hard dependency on it

        client = anthropic.Anthropic(api_key=api_key)
        response = client.messages.create(
            model=self._model,
            max_tokens=400,
            messages=[{"role": "user", "content": _script_prompt(topic, facts)}],
        )
        return _split_script_response(response.content[0].text)


def _split_script_response(text: str) -> Script:
    r"""
    Looks for HOOK: / BODY: / CTA: labels anywhere in the text rather
    than assuming the whole response is exactly three '---' separated
    parts.

    That stricter version was the first cut and it broke the first
    time this was run against a real local model: Claude follows a
    "return exactly this, nothing else" instruction reliably, llama3
    does not, it prepends chatty preamble like "Here is a spoken
    script for a short form video:" before the actual content. Rather
    than fight every model into never doing that, the parser just
    finds the labeled sections and ignores whatever comes before them.

    A section's content is separated from its label by spaces and tabs
    only, never by the newline the next label is anchored to. Allowing
    \s there let a model that emitted a bare "HOOK:" line consume the
    newline in front of "BODY:", which hid that label from the section
    boundary and handed the body text back as the hook, label and all.
    Content on the line after a label still works, the capture itself
    spans newlines.

    Sections are also checked for being present but empty, the way
    _script_from_ollama_response checks the JSON path. An empty hook or
    cta is an incomplete script, not a script with a blank line in it:
    it reaches the voice stage as a line with nothing to narrate, and
    the hook additionally becomes the clip's title and caption.

    A body line is tested for emptiness after its bullet is stripped
    rather than before. The blank test used to read the raw line, so a
    line holding nothing but the characters that are about to be
    stripped away passed it and then became an empty string in the
    body: a "---" left over from the first cut's separator format, or a
    bullet with no sentence after it. That is the same line with
    nothing to narrate the hook and cta are checked for, and it carries
    further than they do, since every body line is also rendered as its
    own video segment, so an empty one is a silent segment captioned
    with nothing. The JSON path drops its blank body lines, so this is
    the two parsers agreeing rather than a new rule.
    """
    import re

    def _section(label: str, next_labels: List[str]) -> str:
        boundary = "|".join(next_labels) if next_labels else r"$(?!)"
        pattern = rf"{label}:[ \t]*(.*?)(?=\n(?:{boundary}):|\Z)"
        match = re.search(pattern, text, re.IGNORECASE | re.DOTALL)
        if not match:
            raise ValueError(f"Could not find a '{label}:' section in the model's response:\n{text}")
        return match.group(1).strip()

    hook = _section("HOOK", ["BODY", "CTA"])
    body = _section("BODY", ["CTA"])
    cta = _section("CTA", [])

    lines = [
        stripped
        for stripped in (line.strip("-• ").strip() for line in body.splitlines())
        if stripped
    ]
    if not lines:
        raise ValueError(f"BODY section parsed empty, raw response:\n{text}")
    for name, value in (("HOOK", hook), ("CTA", cta)):
        if not value:
            raise ValueError(
                f"The '{name}:' section is present but empty, so there is no "
                f"{name.lower()} to narrate, raw response:\n{text}"
            )
    return Script(hook=hook, lines=lines, cta=cta)


def _script_prompt(topic: str, facts: List[Fact]) -> str:
    fact_block = "\n".join(f"- {f.text}" for f in facts)
    return (
        f"Write a punchy 30 to 45 second spoken script about {topic} for a "
        f"short form video, using only these verified facts, do not invent "
        f"any new facts:\n{fact_block}\n\n"
        "Respond with exactly this format and nothing else, no preamble, "
        "no introduction, no commentary before or after:\n\n"
        "HOOK: <one sentence hook>\n"
        "BODY: <one short sentence per fact, same order, one per line>\n"
        "CTA: <one sentence call to action to follow for more>"
    )


_OLLAMA_SCRIPT_SCHEMA = {
    "type": "object",
    "properties": {
        "hook": {"type": "string"},
        "body": {"type": "array", "items": {"type": "string"}},
        "cta": {"type": "string"},
    },
    "required": ["hook", "body", "cta"],
}


def _ollama_script_prompt(topic: str, facts: List[Fact]) -> str:
    fact_block = "\n".join(f"{i + 1}. {f.text}" for i, f in enumerate(facts))
    return (
        f"Write a punchy 30 to 45 second spoken script about {topic} for a "
        f"short form video, using only these verified facts, do not invent "
        f"any new facts and do not skip any of them:\n{fact_block}\n\n"
        "hook: a one sentence hook.\n"
        f"body: exactly {len(facts)} sentences, one per fact above, same order.\n"
        "cta: a one sentence call to action to follow for more."
    )


class OllamaScriptGenerator(ScriptGenerator):
    """
    Real LLM backed script writer that runs fully local through Ollama,
    zero cost per call since it's your own hardware doing the inference,
    not a metered API. This is the best quality for free option in this
    project: better than the template, no key, no per token cost, and
    it reuses the exact tool you already run for the F1 discovery
    platform and AuraOS instead of introducing a new dependency.

    Needs Ollama running locally (`ollama serve`, or it's already
    running if you use the desktop app) with a model pulled first,
    e.g. `ollama pull llama3.1`. Uses only the standard library for the
    HTTP call, no extra pip install needed for this class specifically.

    This went through two real failed attempts before landing here,
    worth knowing for an interview. First cut asked for three '---'
    separated parts: llama3 prepended chatty preamble before the
    content. Second cut switched to HOOK:/BODY:/CTA: labels with a
    parser that ignores anything before them: on the very next run
    llama3 skipped the labels entirely and just wrote free prose, a
    different failure, not a smaller version of the first one. That
    ruled out "parse more leniently" as the fix, the model just isn't
    reliable at following a text formatting instruction at all.

    The actual fix: Ollama's `format` field accepts a JSON schema and
    constrains decoding to match it, so free prose stops being a
    possible answer, it's not a request the model can ignore. Verified
    end to end, valid JSON on every run. It is not a guarantee the
    parser can lean on, though, which is why
    _script_from_ollama_response validates the decoded shape rather
    than assuming it, see its docstring. Claude, by
    contrast, followed the plain text instruction correctly every
    time in this project, so AnthropicScriptGenerator above never
    needed this, that gap between the two is itself worth remembering.
    """

    def __init__(self, model: Optional[str] = None, host: Optional[str] = None):
        self._model = model or os.environ.get("OLLAMA_MODEL", "llama3.1")
        self._host = (host or os.environ.get("OLLAMA_HOST", "http://localhost:11434")).rstrip("/")

    def generate(self, topic: str, facts: List[Fact]) -> Script:
        import json
        import urllib.request
        import urllib.error

        payload = json.dumps({
            "model": self._model,
            "prompt": _ollama_script_prompt(topic, facts),
            "format": _OLLAMA_SCRIPT_SCHEMA,
            "stream": False,
        }).encode("utf-8")
        req = urllib.request.Request(
            f"{self._host}/api/generate",
            data=payload,
            headers={"Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                result = json.loads(resp.read())
        except urllib.error.HTTPError as e:
            # Must come first: HTTPError subclasses URLError, so the clause
            # below would otherwise catch every status Ollama answers with
            # and report a server that replied as one that is not running.
            # Same mistake, and same fix, as LiveF1ApiFactSource.get_facts.
            raise _ollama_http_failure(self._host, self._model, e) from e
        except (urllib.error.URLError, TimeoutError) as e:
            raise RuntimeError(
                f"Could not reach Ollama at {self._host}. Is it running? "
                f"Start it with `ollama serve`, or point OLLAMA_HOST at "
                f"wherever it is listening. Original error: {e}"
            ) from e

        return _script_from_ollama_response(result.get("response", ""))


def _ollama_http_failure(host: str, model: str, error) -> Exception:
    """
    Turn an HTTP status from Ollama into an error describing what actually
    went wrong. A status means Ollama answered, so none of these are "is it
    running" problems and none of them should send the caller to check that.

    404 is the model not being pulled, by far the most common one, and the
    one the old message guessed at while still leading with the wrong
    diagnosis. 400 is the request itself being rejected, which is what an
    Ollama too old to accept a JSON schema in `format` does with the schema
    this class sends, the exact limitation flagged in the class docstring
    and in _script_from_ollama_response.
    """
    detail = _ollama_error_detail(error)
    quoted = f' It reported: "{detail}"' if detail else ""
    if error.code == 404:
        return RuntimeError(
            f"Ollama is running at {host} but has no model named '{model}' "
            f"(404 from its API).{quoted} Pull it with `ollama pull {model}`, "
            f"or set OLLAMA_MODEL to a model you have already pulled."
        )
    if error.code == 400:
        return RuntimeError(
            f"Ollama at {host} rejected the request (400).{quoted} An Ollama "
            f"older than schema constrained decoding accepts only "
            f'format: "json" and refuses the schema object this class sends, '
            f"which is what that looks like, see the OllamaScriptGenerator "
            f"docstring."
        )
    return RuntimeError(
        f"Ollama at {host} returned HTTP {error.code} ({error.reason}).{quoted} "
        "Ollama is reachable, so this is its answer, not a connection fault."
    )


def _ollama_error_detail(error) -> str:
    """
    Ollama explains itself in a JSON body, {"error": "..."}, and that
    sentence is usually the whole diagnosis. Reading it must never be able
    to replace the HTTP failure with a failure of its own, so a body that
    is missing, unreadable, or not the expected shape simply means there is
    no detail to add to the status.
    """
    import json

    try:
        body = error.read()
    except (OSError, ValueError, AttributeError):
        return ""
    if not body:
        return ""
    try:
        parsed = json.loads(body)
    except (UnicodeDecodeError, json.JSONDecodeError):
        return body.decode("utf-8", "replace").strip()[:200]
    if isinstance(parsed, dict) and isinstance(parsed.get("error"), str):
        return parsed["error"].strip()
    return ""


def _script_from_ollama_response(raw_response: str) -> Script:
    """
    Pulled out of generate() so it's testable without a real Ollama call.

    Valid JSON is not the same thing as JSON in the shape
    _OLLAMA_SCRIPT_SCHEMA asks for, and this function has to check the
    shape itself rather than trust the schema. Schema constrained
    decoding only applies if the local Ollama is new enough to honour a
    schema object in the `format` field, an older one accepts only
    format: "json" and leaves the structure entirely up to the model.

    The shape that matters is `body`. A model writing the body as one
    string instead of an array of lines is valid JSON, and iterating a
    string yields its characters, so the old code turned that into one
    caption line per non blank character: a two sentence body became 28
    spoken lines, each a single letter, every one of them narrated and
    encoded into its own video segment. No error anywhere, just an
    unusable clip after minutes of rendering. A loud failure here costs
    one re-run instead.
    """
    import json

    try:
        parsed = json.loads(raw_response)
    except json.JSONDecodeError as e:
        raise ValueError(
            f"Ollama did not return valid JSON despite the format schema, "
            f"raw response:\n{raw_response}"
        ) from e

    if not isinstance(parsed, dict):
        raise ValueError(
            f"Ollama returned a JSON {type(parsed).__name__} where the script "
            f"schema asks for an object with hook, body and cta, raw response:"
            f"\n{raw_response}"
        )

    body = parsed.get("body")
    if not isinstance(body, list) or not all(isinstance(line, str) for line in body):
        raise ValueError(
            f"Ollama's 'body' must be a list of strings, one spoken line each, "
            f"got {type(body).__name__}: {body!r}"
        )

    hook = _ollama_text_field(parsed, "hook")
    cta = _ollama_text_field(parsed, "cta")
    lines = [line.strip() for line in body if line.strip()]
    if not hook or not lines or not cta:
        raise ValueError(f"Incomplete script from Ollama: {parsed}")
    return Script(hook=hook, lines=lines, cta=cta)


def _ollama_text_field(parsed: dict, key: str) -> str:
    """A missing field is incomplete, a field of the wrong type is malformed."""
    value = parsed.get(key)
    if value is None:
        return ""
    if not isinstance(value, str):
        raise ValueError(
            f"Ollama's '{key}' must be a string, got {type(value).__name__}: {value!r}"
        )
    return value.strip()
