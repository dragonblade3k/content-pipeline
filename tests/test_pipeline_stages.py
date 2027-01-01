"""
Unit tests for the parts of the pipeline that don't need a subprocess
call (espeak, ffmpeg). Run with: python3 -m pytest tests/ -v
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pytest

from pipeline.research import StaticF1FactSource, Fact
from pipeline.script_gen import TemplateScriptGenerator, Script, _split_script_response
from pipeline.metadata import generate_metadata


def test_static_fact_source_lists_topics():
    source = StaticF1FactSource()
    topics = source.topics()
    assert "senna" in topics
    assert topics == sorted(topics)


def test_static_fact_source_returns_facts_for_known_topic():
    source = StaticF1FactSource()
    facts = source.get_facts("senna", limit=3)
    assert len(facts) == 3
    assert all(isinstance(f, Fact) for f in facts)
    assert all(f.text for f in facts)


def test_static_fact_source_raises_on_unknown_topic():
    source = StaticF1FactSource()
    with pytest.raises(KeyError):
        source.get_facts("nonexistent-topic")


def _write_facts_file(tmp_path, mapping):
    path = tmp_path / "facts.json"
    path.write_text(json.dumps(mapping), encoding="utf-8")
    return path


def test_static_fact_source_resolves_a_topic_exactly_as_it_lists_it(tmp_path):
    """
    Every topic topics() advertises has to be one get_facts() answers.

    Lookup normalises its argument with strip().lower(), loading used the
    file's key verbatim, so a file keyed "Senna" listed "Senna" and then
    refused get_facts("Senna") with a KeyError that named "Senna" among the
    available topics. The CLI's --list-topics prints exactly these strings,
    so the advertised spelling has to be a working one.
    """
    path = _write_facts_file(
        tmp_path,
        {
            "Senna": [{"text": "A fact.", "year": 1991, "category": "legacy"}],
            "monaco-gp ": [{"text": "Another fact.", "category": "track"}],
        },
    )
    source = StaticF1FactSource(data_path=path)

    assert source.topics() == ["monaco-gp", "senna"]
    for topic in source.topics():
        assert source.get_facts(topic), f"topics() listed {topic!r} but get_facts refused it"


def test_static_fact_source_still_tolerates_a_messy_lookup_argument(tmp_path):
    """
    Normalising the file's keys must not cost the lookup leniency that was
    there first: "  SENNA  " resolved before and has to keep resolving.
    """
    path = _write_facts_file(
        tmp_path, {"senna": [{"text": "A fact.", "year": 1991, "category": "legacy"}]}
    )
    source = StaticF1FactSource(data_path=path)
    assert source.get_facts("  SENNA  ")[0].text == "A fact."


def test_static_fact_source_rejects_two_keys_that_name_one_topic(tmp_path):
    """
    Normalising on load makes "Senna" and "senna" the same key, and dict
    building would resolve that by keeping whichever came last, discarding
    a set of facts the file plainly contains. Say so rather than drop it.
    """
    path = _write_facts_file(
        tmp_path,
        {
            "Senna": [{"text": "Upper key fact."}],
            "senna": [{"text": "Lower key fact."}],
        },
    )
    with pytest.raises(ValueError) as excinfo:
        StaticF1FactSource(data_path=path)
    assert "senna" in str(excinfo.value)


def test_shipped_facts_file_needs_no_normalising(tmp_path):
    """
    The shipped data file is already lowercase and untrimmed, so this fix
    is a guard on custom data_path files rather than a change to the
    default source. Pin that, so a later edit to f1_facts.json that
    introduces a key needing normalisation shows up here.
    """
    source = StaticF1FactSource()
    assert source.topics() == [t.strip().lower() for t in source.topics()]
    assert "senna" in source.topics()


def test_static_fact_source_names_the_file_when_it_is_not_an_object(tmp_path):
    """
    data_path is a supported argument, so the file is an external boundary
    like the live source's API response. A top level array used to surface
    as "AttributeError: 'list' object has no attribute 'items'", naming
    neither the file nor what it should have held.
    """
    path = tmp_path / "facts.json"
    path.write_text(json.dumps([{"senna": []}]), encoding="utf-8")

    with pytest.raises(ValueError) as excinfo:
        StaticF1FactSource(data_path=path)
    assert str(path) in str(excinfo.value)


def test_static_fact_source_rejects_a_topic_with_no_facts(tmp_path):
    """
    An empty array loaded fine, put the topic in topics(), returned nothing
    from get_facts(), and left script_gen to raise "No facts to build a
    script from for 'senna'" a stage later, blaming the topic for what is
    missing from the file. The source must not advertise a topic it cannot
    answer.
    """
    path = _write_facts_file(
        tmp_path, {"senna": [], "schumacher": [{"text": "A fact."}]}
    )

    with pytest.raises(ValueError) as excinfo:
        StaticF1FactSource(data_path=path)
    message = str(excinfo.value)
    assert str(path) in message
    assert "senna" in message


def test_static_fact_source_names_the_topic_and_entry_of_a_bad_fact(tmp_path):
    """
    A typo'd key surfaced as "Fact.__init__() got an unexpected keyword
    argument 'txt'", naming neither the file, the topic, nor which entry in
    the array to go and look at. All three are knowable at load.
    """
    path = _write_facts_file(
        tmp_path,
        {
            "senna": [
                {"text": "A good fact.", "year": 1991},
                {"txt": "A fact with the wrong key.", "year": 1994},
            ]
        },
    )

    with pytest.raises(ValueError) as excinfo:
        StaticF1FactSource(data_path=path)
    message = str(excinfo.value)
    assert str(path) in message
    assert "senna" in message
    assert "2" in message, "the message should say which entry is wrong"
    assert "txt" in message, "the message should show the key actually written"


@pytest.mark.parametrize("blank", ["", "   ", "\n", "\t "])
def test_static_fact_source_rejects_a_fact_whose_text_holds_no_words(tmp_path, blank):
    """
    The quiet one, because the entry looks complete: 'text' is present and
    is a string, so every check in front of this one passed. The fact then
    becomes a spoken line of the script, espeak is handed nothing to say,
    and _draw_caption draws a card with the topic label and the accent rule
    and no sentence under them. ffmpeg encodes that card and the concat
    step splices it in, so the finished clip carries a blank flash between
    two real lines with nothing anywhere reporting it.

    Both spellings a hand edited file produces are refused: a key left
    empty, and one holding only whitespace.
    """
    path = _write_facts_file(
        tmp_path,
        {
            "senna": [
                {"text": "A good fact."},
                {"text": blank, "year": 1994},
            ]
        },
    )

    with pytest.raises(ValueError) as excinfo:
        StaticF1FactSource(data_path=path)
    message = str(excinfo.value)
    assert str(path) in message
    assert "senna" in message
    assert "2" in message, "the message should say which entry is wrong"


def test_static_fact_source_keeps_a_text_that_has_content_and_loose_spacing(tmp_path):
    """
    A guard against the check above reaching further than emptiness. The
    file's own spelling of a fact with content is kept verbatim, spacing
    included, because this loader checks the data rather than editing it.
    Stripping here would quietly disagree with what the file says.
    """
    path = _write_facts_file(tmp_path, {"senna": [{"text": "  A fact.  "}]})

    fact = StaticF1FactSource(data_path=path).get_facts("senna")[0]
    assert fact.text == "  A fact.  "


def test_static_fact_source_rejects_a_misspelled_optional_field(tmp_path):
    """
    'catagory' is the sneaky one: the entry has its required text, so it
    looks complete, and the misspelled field would otherwise raise a
    TypeError naming only the dataclass. The message quotes Fact's own
    field list, so adding a field to the dataclass needs no edit here.
    """
    path = _write_facts_file(
        tmp_path, {"senna": [{"text": "A fact.", "catagory": "record"}]}
    )

    with pytest.raises(ValueError) as excinfo:
        StaticF1FactSource(data_path=path)
    message = str(excinfo.value)
    assert "catagory" in message
    assert "category" in message, "the message should list the real fields"


def test_static_fact_source_still_accepts_a_fact_that_is_only_text(tmp_path):
    """
    Validating the file must not make the optional fields mandatory. The
    dataclass stays the one definition of what they default to.
    """
    path = _write_facts_file(tmp_path, {"senna": [{"text": "A fact."}]})

    fact = StaticF1FactSource(data_path=path).get_facts("senna")[0]
    assert fact == Fact(text="A fact.")
    assert fact.year is None
    assert fact.category == "general"


def test_shipped_facts_file_passes_its_own_shape_checks():
    """
    The shipped file is the shape the checks describe, so this guards
    custom data_path files rather than changing the default source. An edit
    to f1_facts.json that breaks the shape fails here rather than midway
    through a clip.
    """
    source = StaticF1FactSource()
    for topic in source.topics():
        facts = source.get_facts(topic, limit=99)
        assert facts, f"{topic} is advertised with no facts"
        assert all(isinstance(f.text, str) and f.text.strip() for f in facts)


def test_template_script_generator_builds_full_script():
    source = StaticF1FactSource()
    facts = source.get_facts("schumacher")
    script = TemplateScriptGenerator().generate("schumacher", facts)

    assert isinstance(script, Script)
    assert script.hook
    assert len(script.lines) == len(facts)
    assert script.cta
    assert len(script.all_lines()) == len(facts) + 2  # hook + facts + cta


def test_template_script_generator_raises_on_empty_facts():
    with pytest.raises(ValueError):
        TemplateScriptGenerator().generate("empty-topic", [])


def test_template_hook_comes_from_the_lead_fact_when_it_has_one():
    """
    The lead fact still chooses the hook whenever the table covers its
    category, which is the four shipped topics that were already right.
    The fall through added for the fifth must not reorder the other four.
    """
    facts = [Fact(text="a", category="rivalry"), Fact(text="b", category="record")]
    script = TemplateScriptGenerator().generate("t", facts)

    assert script.hook == TemplateScriptGenerator._HOOKS["rivalry"]


def test_template_hook_falls_through_to_a_later_covered_category():
    """
    A topic leading with a category the table does not cover is not a
    topic the table has nothing to say about, so the first fact that does
    name a covered category supplies the hook rather than the generic one.
    Reading only facts[0] sent this straight to _DEFAULT_HOOK.
    """
    facts = [
        Fact(text="a", category="regulation"),
        Fact(text="b", category="engineering"),
        Fact(text="c", category="history"),
    ]
    script = TemplateScriptGenerator().generate("t", facts)

    assert script.hook == TemplateScriptGenerator._HOOKS["engineering"]
    assert script.hook != TemplateScriptGenerator._DEFAULT_HOOK


def test_template_hook_stays_generic_when_no_fact_has_a_covered_category():
    """
    The default still answers the case it was written for. This is what
    keeps the README's "add a topic, no code changes needed" promise
    true, so a topic built entirely from categories the table has never
    heard of has to keep running rather than fail to find a hook.
    """
    facts = [Fact(text="a", category="track"), Fact(text="b", category="atmosphere")]
    script = TemplateScriptGenerator().generate("t", facts)

    assert script.hook == TemplateScriptGenerator._DEFAULT_HOOK


def test_no_shipped_topic_gets_the_generic_hook():
    """
    Every topic shipped in the data file names a covered category
    somewhere in its facts, so none of them should be narrated and titled
    with the catch all sentence. "ground-effect-2022" was: it leads with
    'regulation' and carries 'engineering' and 'history' further down, and
    only the lead was read, so its clip went out titled "Here's something
    worth knowing about Formula 1" while the other four got a hook about
    their own subject. The hook is the title and the caption too, by way
    of metadata.py, so this was visible on the finished clip and not only
    in the spoken line.
    """
    source = StaticF1FactSource()
    generator = TemplateScriptGenerator()
    for topic in source.topics():
        script = generator.generate(topic, source.get_facts(topic))
        assert script.hook != TemplateScriptGenerator._DEFAULT_HOOK, (
            f"{topic} is narrated and titled with the generic hook even "
            f"though its facts name a category the hook table covers"
        )


def test_metadata_title_is_never_longer_than_60_chars():
    source = StaticF1FactSource()
    for topic in source.topics():
        facts = source.get_facts(topic)
        script = TemplateScriptGenerator().generate(topic, facts)
        meta = generate_metadata(topic, script)
        assert len(meta.title) <= 60
        assert meta.hashtags[0] == "#F1"


def test_metadata_includes_topic_specific_hashtag():
    source = StaticF1FactSource()
    facts = source.get_facts("hamilton-verstappen-2021")
    script = TemplateScriptGenerator().generate("hamilton-verstappen-2021", facts)
    meta = generate_metadata("hamilton-verstappen-2021", script)
    assert "#HamiltonVerstappen2021" in meta.hashtags


def test_metadata_topic_hashtag_survives_whitespace_in_the_topic():
    """
    A topic with a space in it used to produce "#Max verstappen", which is
    the tag "#Max" followed by a loose word once a platform parses it, so
    the topic specific tag was lost and the remainder leaked into the
    caption as plain text. Whitespace is a word boundary, same as a hyphen.
    """
    script = Script(hook="A hook.", lines=["one"], cta="Follow for more.")
    meta = generate_metadata("max verstappen", script)
    assert meta.hashtags[-1] == "#MaxVerstappen"


def test_metadata_strips_topic_whitespace_the_fact_source_tolerates():
    """
    StaticF1FactSource looks its topics up through topic.strip().lower(),
    so "  senna  " is a topic that resolves facts and runs end to end. The
    tag built from it has to be clean too, not "#  senna  ".
    """
    source = StaticF1FactSource()
    facts = source.get_facts("  senna  ")
    script = TemplateScriptGenerator().generate("  senna  ", facts)
    meta = generate_metadata("  senna  ", script)
    assert meta.hashtags[-1] == "#Senna"


def test_metadata_hashtags_are_always_single_whitespace_free_tags():
    """
    The caption joins hashtags with a space, so a tag containing
    whitespace is indistinguishable from two tags. Every token in the
    rendered caption's tag line must be one tag.
    """
    script = Script(hook="A hook.", lines=["one"], cta="Follow for more.")
    for topic in ["senna", "max verstappen", "monaco gp 1996", "  senna  "]:
        meta = generate_metadata(topic, script)
        tag_line = meta.caption_with_hashtags().rsplit("\n\n", 1)[1]
        assert tag_line.split(" ") == meta.hashtags
        assert all(tag.startswith("#") and len(tag) > 1 for tag in meta.hashtags)


def test_metadata_keeps_the_documented_live_topic_tag_unchanged():
    """
    The README documents live topics as "<driverId>-<season>" with ids
    like max_verstappen. Underscore is legal inside a hashtag, so it is
    not a boundary, and this pins the existing output shape against a
    future broadening of what counts as a separator.
    """
    script = Script(hook="A hook.", lines=["one"], cta="Follow for more.")
    meta = generate_metadata("max_verstappen-2024", script)
    assert meta.hashtags[-1] == "#Max_verstappen2024"


def test_metadata_omits_the_topic_tag_when_the_topic_has_no_tag_characters():
    """
    Defensive rather than demonstrated: both fact sources reject a topic
    like "-" before metadata ever sees it. It is here so the function
    never emits a bare "#" into a caption if a later caller skips them.
    """
    script = Script(hook="A hook.", lines=["one"], cta="Follow for more.")
    meta = generate_metadata("-", script)
    assert meta.hashtags == ["#F1", "#Formula1", "#F1Facts", "#Motorsport"]
    assert all(len(tag) > 1 for tag in meta.hashtags)


def test_metadata_title_is_a_single_line_when_the_hook_spans_lines():
    """
    The hook really can arrive with a newline in it, so this goes
    through the parser rather than hand building the Script: the labeled
    text parser captures a HOOK section across newlines deliberately, to
    tolerate a model that answers with the hook under the label or
    wrapped over two lines. The title built from it is a single line
    field wherever the clip is uploaded.
    """
    script = _split_script_response(
        "HOOK:\n"
        "Senna's 1988 Monaco lap\n"
        "was 1.427s faster than Prost.\n\n"
        "BODY:\n- He led by 50 seconds before retiring.\n\n"
        "CTA:\nFollow for more F1 history.\n"
    )
    assert "\n" in script.hook
    meta = generate_metadata("senna", script)
    assert meta.title == "Senna's 1988 Monaco lap was 1.427s faster than Prost"


def test_metadata_title_holds_no_whitespace_a_single_line_field_cannot_show():
    hook = "Monaco 1988\twas\nSenna's" + " best lap ever recorded in qualifying"
    meta = generate_metadata("senna", Script(hook=hook, lines=["one"], cta="Go."))
    assert not any(ch in meta.title for ch in "\n\r\t")
    assert "  " not in meta.title


def test_metadata_title_cut_keeps_the_cap_whatever_the_hook_looks_like():
    """
    Exercises the cut itself. The 60 char assertion already existed but
    every static topic produces a hook shorter than that, so no test
    reached the branch that does the cutting.
    """
    hooks = [
        "x" * 70,
        "Supercalifragilisticexpialidociousandthensomemoreletters plus words here",
        "A verylongsinglewordthatgoesonandonandonandonandonandonandon tail",
        "Why Senna is still the benchmark for raw qualifying pace in F1!!!",
        "y" * 55 + "   " + "zzzz more words to push this one over the cap",
        "word " * 40,
    ]
    for hook in hooks:
        title = generate_metadata("senna", Script(hook=hook, lines=["one"], cta="Go.")).title
        assert len(title) <= 60, (hook, title)
        assert title.endswith("...")
        assert not title[:-3].endswith(" "), f"gap left before the ellipsis: {title!r}"


def test_metadata_title_cut_does_not_throw_the_title_away_for_a_long_first_word():
    """
    The boundary cut used to run unconditionally, so a hook opening with
    one long token backed all the way up to the word in front of it and
    the whole title became "A...".
    """
    hook = "A verylongsinglewordthatgoesonandonandonandonandonandonandon tail"
    title = generate_metadata("senna", Script(hook=hook, lines=["one"], cta="Go.")).title
    assert title.startswith("A verylongsingleword")
    assert len(title) > 40


def test_metadata_title_cut_still_prefers_a_word_boundary():
    hook = "Why Senna is still the benchmark for raw qualifying pace in F1 today"
    title = generate_metadata("senna", Script(hook=hook, lines=["one"], cta="Go.")).title
    assert title == "Why Senna is still the benchmark for raw qualifying pace..."
