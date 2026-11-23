"""
Tests for the CLI's topic listing.

cli.py had no tests at all, and the thing worth pinning is not the
formatting of the list, it's which code owns the PIPELINE_FACTS
decision. The CLI used to make that decision a second time, with
`os.environ.get("PIPELINE_FACTS", "static") == "live"`, so any value
fact_source_from_env refuses was read here as the static default:
`PIPELINE_FACTS=api --list-topics` printed the curated static list and
exited 0, telling the operator about topics the configured pipeline
would refuse to run. These tests pin that a misconfigured run now
fails the way config.py says it should, and that the "no fixed list"
explanation comes from the source rather than from a copy kept here.

The listing path is run as a subprocess, because the exit status is
half of what was wrong and only a real run has one. It is cheap: the
CLI returns from --list-topics before any pipeline stage is built.
"""

import os
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

import pytest

from cli import print_topics
from pipeline.research import FactSource


def run_cli(*args, facts=None):
    """Run cli.py with PIPELINE_FACTS set to `facts`, or unset if None."""
    env = dict(os.environ)
    env.pop("PIPELINE_FACTS", None)
    if facts is not None:
        env["PIPELINE_FACTS"] = facts
    return subprocess.run(
        [sys.executable, "cli.py", *args],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
    )


class FixedListSource(FactSource):
    """A source with topics of its own, nothing to do with PIPELINE_FACTS."""

    def topics(self):
        return ["alpha", "beta"]

    def get_facts(self, topic, limit=5):
        return []


class OpenEndedSource(FactSource):
    """A source that declines to enumerate, and says why."""

    def topics(self):
        raise NotImplementedError("Topics here are open ended, nothing to list.")

    def get_facts(self, topic, limit=5):
        return []


class SilentlyOpenEndedSource(FactSource):
    """Declines to enumerate without giving a reason."""

    def topics(self):
        raise NotImplementedError

    def get_facts(self, topic, limit=5):
        return []


def test_list_topics_refuses_an_unknown_facts_choice():
    # The bug: this printed the static list and exited 0.
    result = run_cli("--list-topics", facts="api")
    assert result.returncode != 0
    assert "Unknown PIPELINE_FACTS='api'" in result.stderr
    assert "senna" not in result.stdout


def test_list_topics_refuses_an_exported_blank_facts_choice():
    # An exported but empty value is not an unset one, same as the
    # selectors in config.py treat it.
    result = run_cli("--list-topics", facts="")
    assert result.returncode != 0
    assert "Unknown PIPELINE_FACTS=''" in result.stderr
    assert "senna" not in result.stdout


def test_list_topics_refuses_a_miscased_facts_choice():
    result = run_cli("--list-topics", facts="Live")
    assert result.returncode != 0
    assert "Unknown PIPELINE_FACTS='Live'" in result.stderr
    assert "senna" not in result.stdout


def test_bare_invocation_refuses_an_unknown_facts_choice():
    # Running with no arguments lists topics too, so it had the same hole.
    result = run_cli(facts="api")
    assert result.returncode != 0
    assert "Unknown PIPELINE_FACTS='api'" in result.stderr


def test_list_topics_prints_the_static_list_by_default():
    result = run_cli("--list-topics")
    assert result.returncode == 0, result.stderr
    assert "Available topics:" in result.stdout
    assert "senna" in result.stdout


def test_list_topics_explains_an_open_ended_source():
    result = run_cli("--list-topics", facts="live")
    assert result.returncode == 0, result.stderr
    # The live source's own explanation, not a copy kept in the CLI.
    assert "open ended" in result.stdout
    assert "--topic" in result.stdout
    # Nothing from the static curated list leaks into a live listing.
    assert "senna" not in result.stdout


def test_print_topics_asks_the_source_not_the_environment(monkeypatch, capsys):
    monkeypatch.setenv("PIPELINE_FACTS", "live")
    print_topics(FixedListSource())
    out = capsys.readouterr().out
    assert "alpha" in out and "beta" in out
    assert "open ended" not in out


def test_print_topics_passes_on_a_sources_own_reason(capsys):
    print_topics(OpenEndedSource())
    out = capsys.readouterr().out
    assert "Topics here are open ended, nothing to list." in out
    assert "--topic" in out
    assert "Available topics:" not in out


def test_print_topics_falls_back_when_a_source_gives_no_reason(capsys):
    print_topics(SilentlyOpenEndedSource())
    out = capsys.readouterr().out
    assert "no fixed list of topics" in out
    assert "--topic" in out
    assert "Available topics:" not in out
