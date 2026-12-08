"""
cli.py

Usage:
    python3 cli.py --topic senna
    python3 cli.py --list-topics
"""

import argparse
from pathlib import Path

from pipeline.config import fact_source_from_env
from pipeline.pipeline import Pipeline
from pipeline.research import FactSource


def print_topics(source: FactSource):
    """
    Print whatever the configured fact source can enumerate.

    This asks the source rather than re-reading PIPELINE_FACTS, which
    matters for two reasons. The decision about which source is
    configured belongs to fact_source_from_env, and spelling it a second
    time here meant a value that selector refuses was read as the
    static default: `PIPELINE_FACTS=api --list-topics` printed the
    curated static list and exited 0, so a typo in the variable produced
    a list of topics the configured pipeline could not run. Asking the
    source also means the "no fixed list" explanation comes from the
    source that has it, instead of being restated here where it can
    drift away from the real one.

    FactSource.topics is declared raising NotImplementedError, so a
    source with nothing to enumerate says so through the contract it
    already has. LiveF1ApiFactSource raises it with its own explanation
    of why driverId-season pairs are open ended.
    """
    try:
        topics = source.topics()
    except NotImplementedError as exc:
        reason = str(exc).strip()
        print(reason or "The configured fact source has no fixed list of topics.")
        print("Pass one with --topic.")
        return

    print("Available topics:")
    for t in topics:
        print(f"  - {t}")


def main():
    parser = argparse.ArgumentParser(description="Generate a short form F1 facts clip.")
    parser.add_argument("--topic", help="Topic to generate a clip for, e.g. senna")
    parser.add_argument("--list-topics", action="store_true", help="List available topics and exit")
    parser.add_argument("--output-dir", default="outputs", help="Where to write the finished clip")
    args = parser.parse_args()

    if args.list_topics or not args.topic:
        print_topics(fact_source_from_env())
        if not args.topic:
            return

    pipeline = Pipeline.from_env(output_dir=Path(args.output_dir))
    result = pipeline.run(args.topic)

    print(f"\nTitle:    {result.metadata.title}")
    print(f"Caption:  {result.metadata.caption_with_hashtags()}")
    print(f"Video:    {result.video_path}")


if __name__ == "__main__":
    main()
