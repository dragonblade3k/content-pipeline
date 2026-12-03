"""
Stage 1: research.py

Turns a topic into a small set of facts a script can be built from.

Design note, worth remembering for an interview: this sits behind a
FactSource interface on purpose. The sandbox this was first built in
has network access locked to package registries only, so the live F1
API (Jolpica-F1, a free keyless REST API that is endpoint compatible
with the old Ergast API) is not reachable from here. Rather than fake
a network call and pretend, stage 1 ships with a curated static
dataset and a documented, unimplemented extension point for the live
source. Swapping StaticF1FactSource for LiveF1ApiFactSource later is a
one line change in pipeline.py, nothing downstream has to know the
difference. That is the point of coding to an interface instead of a
concrete class.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, fields
from pathlib import Path
from typing import List, Optional
import json


@dataclass(frozen=True)
class Fact:
    text: str
    year: Optional[int] = None
    category: str = "general"


class FactSource(ABC):
    @abstractmethod
    def get_facts(self, topic: str, limit: int = 5) -> List[Fact]:
        """Return up to `limit` facts about `topic`."""
        raise NotImplementedError

    @abstractmethod
    def topics(self) -> List[str]:
        """Return the topics this source currently knows about."""
        raise NotImplementedError


class StaticF1FactSource(FactSource):
    """Curated facts shipped in pipeline/data/f1_facts.json. No network required."""

    _DATA_PATH = Path(__file__).parent / "data" / "f1_facts.json"

    @staticmethod
    def _topic_key(topic: str) -> str:
        """
        The one spelling of what makes two topics the same topic.

        Lookup has always been case and whitespace insensitive, so that a
        topic typed at the CLI resolves without the caller matching the
        data file character for character. Loading used the key verbatim,
        which is the same rule written twice and only one of them applied.
        A file keyed "Senna" therefore listed "Senna" out of topics(), and
        get_facts("Senna") normalised the argument to "senna", missed, and
        raised a KeyError naming "Senna" among the available topics: the
        source refusing a topic in the same breath as advertising it. Both
        sides go through here now so the two cannot drift again.
        """
        return topic.strip().lower()

    _FACT_FIELDS = frozenset(f.name for f in fields(Fact))

    _FILE_SHAPE_HINT = (
        "The file maps each topic name to a non empty array of fact objects, "
        "each with a required non empty 'text' and an optional 'year' and "
        "'category'. pipeline/data/f1_facts.json is the shape."
    )

    @classmethod
    def _fact(cls, entry, where: str) -> Fact:
        """
        Build one Fact out of one entry in the data file, or say which entry
        is wrong and how.

        data_path is a supported constructor argument, so the mapping handed
        to Fact(**) is as external as any API body, and the live source
        already refuses to read one of those blind. This one was still read
        blind: a typo'd key surfaced as "Fact.__init__() got an unexpected
        keyword argument 'txt'" and a fact with no text as a TypeError about
        a missing positional argument, each naming the dataclass rather than
        the file, the topic, or which entry in the array to go and fix.

        A 'text' that is present but holds no words is the third case and
        the quiet one, since the entry looks complete. It is refused for the
        same reason a missing one is: there is nothing for the fact to say.
        Blank text is not a shorter fact, it is a fact that reaches the
        voice stage as a line with nothing to narrate and the video stage as
        a caption card with nothing drawn on it, and both of those encode
        without complaint.

        Only emptiness is judged, not spacing: a text with content keeps
        whatever surrounding whitespace the file gave it, because trimming
        it here would make this function an editor of the data rather than a
        check on it.

        Fact's own field list is the authority on what an entry may hold, so
        adding a field to the dataclass needs no second edit here.
        """
        if not isinstance(entry, dict):
            raise ValueError(
                f"{where} is a {type(entry).__name__} where a fact object is "
                f"expected. {cls._FILE_SHAPE_HINT}"
            )
        if "text" not in entry:
            present = ", ".join(sorted(entry)) or "no fields at all"
            raise ValueError(
                f"{where} has no 'text' field, it has {present}. 'text' is "
                f"the sentence the clip narrates, so there is nothing for "
                f"this fact to say without it."
            )
        unknown = sorted(set(entry) - cls._FACT_FIELDS)
        if unknown:
            raise ValueError(
                f"{where} has {', '.join(repr(u) for u in unknown)}, which a "
                f"fact has no place for. A fact's fields are "
                f"{', '.join(sorted(cls._FACT_FIELDS))}."
            )
        if not isinstance(entry["text"], str):
            raise ValueError(
                f"{where} has a 'text' of type {type(entry['text']).__name__} "
                f"where a string is expected. That sentence is handed to the "
                f"narrator and drawn on the caption card, which both read it "
                f"as text."
            )
        if not entry["text"].strip():
            raise ValueError(
                f"{where} has a 'text' of {entry['text']!r}, which holds no "
                f"words. The narrator would be handed a line with nothing to "
                f"say and the caption card would be drawn with nothing on it, "
                f"so the clip gets a segment that is blank and silent rather "
                f"than one fact shorter. Write the sentence, or take the "
                f"entry out."
            )
        # Built by keyword so the dataclass stays the one definition of which
        # fields are optional and what they default to.
        return Fact(**entry)

    @classmethod
    def _topic_facts(cls, path, topic: str, value) -> List[Fact]:
        """
        Validate and build one topic's facts.

        An empty array is refused rather than loaded. Loading it put the
        topic in topics() and returned nothing for it from get_facts(), and
        the complaint surfaced a stage later in script_gen as "No facts to
        build a script from for '<topic>'", blaming the topic for what is
        missing from this file. A source advertising a topic it cannot
        answer is the contradiction _topic_key was written to close.
        """
        where = f"{path}: topic '{topic}'"
        if not isinstance(value, list):
            raise ValueError(
                f"{where} has a {type(value).__name__} where an array of "
                f"facts is expected. {cls._FILE_SHAPE_HINT}"
            )
        if not value:
            raise ValueError(
                f"{where} has an empty array of facts, so the source would "
                f"list the topic and then have nothing to say about it. Give "
                f"it at least one fact, or take the key out."
            )
        return [
            cls._fact(entry, f"{where}, fact {i + 1}")
            for i, entry in enumerate(value)
        ]

    def __init__(self, data_path: Optional[Path] = None):
        path = data_path or self._DATA_PATH
        with open(path, "r", encoding="utf-8") as f:
            raw = json.load(f)

        if not isinstance(raw, dict):
            raise ValueError(
                f"{path} holds a {type(raw).__name__} at the top level where "
                f"an object keyed by topic name is expected. Read blind this "
                f"was an AttributeError about .items() naming neither the "
                f"file nor what it should have held. {self._FILE_SHAPE_HINT}"
            )

        self._facts_by_topic = {}
        for topic, facts in raw.items():
            key = self._topic_key(topic)
            # Normalising on the way in makes distinct spellings of one
            # topic collide, and dict building resolves a collision by
            # keeping whichever came last in the file. That silently drops
            # a set of facts the file plainly contains, which is worse than
            # the mismatch being fixed here, so it is named instead.
            if key in self._facts_by_topic:
                raise ValueError(
                    f"{path} keys the same topic twice: '{topic}' and an "
                    f"earlier key both name '{key}' once case and surrounding "
                    f"whitespace stop counting, so one set of facts would be "
                    f"discarded. Merge them under a single key."
                )
            self._facts_by_topic[key] = self._topic_facts(path, topic, facts)

    def topics(self) -> List[str]:
        return sorted(self._facts_by_topic.keys())

    def get_facts(self, topic: str, limit: int = 5) -> List[Fact]:
        key = self._topic_key(topic)
        if key not in self._facts_by_topic:
            raise KeyError(
                f"No facts for '{topic}'. Available topics: {', '.join(self.topics())}"
            )
        return self._facts_by_topic[key][:limit]


class LiveF1ApiFactSource(FactSource):
    """
    Pulls real driver standings from the Jolpica F1 API, a free, keyless
    REST API that is endpoint compatible with the old Ergast API, and
    turns them into Fact objects.

    Topic format is different from the static source on purpose, since
    this isn't a fixed curated list: pass "<driverId>-<season>", for
    example "norris-2024" or "hamilton-2020". driverId is usually the
    driver's lowercase surname, but not always, verified live: it's
    "max_verstappen", not "verstappen", because Ergast disambiguates
    against his father Jos Verstappen who also raced in F1. If you're
    not sure of one, look it up first with:

        curl https://api.jolpi.ca/ergast/f1/2024/drivers.json

    This was actually run and verified against the live endpoint
    (see the README's "connecting the free upgrades" section for the
    exact commands and what broke on the first try). If the schema
    drifts in the future, _parse_standings below is the only place to
    fix it, nothing else in the pipeline needs to change.

    Scoped to one endpoint (season standings) on purpose, that's enough
    for two solid facts, position and wins, reliably. Pulling in race
    by race results or qualifying data for a richer fact set is the
    natural next step once this is confirmed working.
    """

    _BASE_URL = "https://api.jolpi.ca/ergast/f1"

    def topics(self) -> List[str]:
        raise NotImplementedError(
            "Live topics are open ended driverId-season pairs, not a fixed "
            "list, there's nothing meaningful to enumerate here. Pass a "
            "topic like 'verstappen-2024' straight to get_facts."
        )

    _DRIVER_ID_HINT = (
        "Look the driverId up with "
        "`curl https://api.jolpi.ca/ergast/f1/<season>/drivers.json`: it is "
        "usually the lowercase surname, but not always, Verstappen's is "
        "'max_verstappen'."
    )

    _NO_DATA_MESSAGE = (
        "No standings data in the API response, double check the driverId "
        "and season are correct and that driver actually raced that "
        "season. " + _DRIVER_ID_HINT
    )

    def get_facts(self, topic: str, limit: int = 5) -> List[Fact]:
        import json
        import urllib.request
        import urllib.error

        driver_id, sep, season = topic.rpartition("-")
        if not sep or not season.isdigit():
            raise ValueError(
                f"Expected topic as '<driverId>-<season>', e.g. 'verstappen-2024', got '{topic}'"
            )
        # A separator and a numeric season were the whole check, so a topic
        # that is only a season, "-2024", satisfied both with nothing in
        # front of the dash and went on to build
        # ".../2024/drivers//driverStandings.json". An empty path segment is
        # not a request for any driver: whether the server answers it with a
        # 404 or collapses the double slash onto the season wide standings
        # endpoint is its choice, not something this code gets to assume.
        # The second case is the dangerous one, since that response parses
        # cleanly and _parse_standings reads entry zero, so the clip would
        # narrate whoever led the championship as though that driver had
        # been asked for. Both cases are the same caller mistake and it is
        # knowable here, before any request goes out.
        if not driver_id.strip():
            raise ValueError(
                f"The topic '{topic}' names season {season} but no driverId in "
                f"front of it, so there is no driver to ask the API about. "
                f"Expected '<driverId>-<season>', e.g. 'verstappen-2024'. "
                + self._DRIVER_ID_HINT
            )

        url = f"{self._BASE_URL}/{season}/drivers/{driver_id}/driverStandings.json"
        try:
            with urllib.request.urlopen(url, timeout=10) as resp:
                body = resp.read()
        except urllib.error.HTTPError as e:
            # Must come first: HTTPError subclasses URLError, so the clause
            # below would otherwise swallow every status the API returns and
            # report it as an unreachable network.
            raise self._http_failure(url, driver_id, season, e) from e
        except (urllib.error.URLError, TimeoutError) as e:
            raise RuntimeError(
                f"Could not reach the F1 API at {url}: {e}. If this is running "
                "in a sandboxed or restricted network environment, that's the "
                "known limitation, see the class docstring."
            ) from e

        try:
            data = json.loads(body)
        except json.JSONDecodeError as e:
            raise RuntimeError(
                f"The F1 API at {url} answered with something that is not JSON: "
                f"{e}. A proxy or captive portal serving an HTML error page in "
                "place of the response looks exactly like this."
            ) from e

        return self._parse_standings(data, limit)

    @classmethod
    def _http_failure(cls, url: str, driver_id: str, season: str, error) -> Exception:
        """
        Turn an HTTP status into the error that describes what actually went
        wrong. A status means the API answered, so none of these are network
        problems and none of them should send the caller looking at their
        network. 404 is a ValueError because it reports the same mistake as a
        malformed topic or an empty standings list: the driverId or the season
        is wrong.
        """
        if error.code == 404:
            return ValueError(
                f"The F1 API has no standings for driverId '{driver_id}' in "
                f"season {season} (404 from {url}). Check both, then check the "
                f"driverId spelling. {cls._DRIVER_ID_HINT}"
            )
        if error.code == 429:
            return RuntimeError(
                f"The F1 API is rate limiting this client (429 from {url}). "
                "The request was fine, there were too many of them. Wait and "
                "retry."
            )
        return RuntimeError(
            f"The F1 API returned HTTP {error.code} ({error.reason}) for {url}. "
            "The API is reachable, so this is its answer, not a network fault."
        )

    _SCHEMA_DRIFT_HINT = (
        "The API answered, so this is its shape changing rather than a bad "
        "topic: _parse_standings in pipeline/research.py is the only code "
        "that reads this response, see the README's 'Connecting the free "
        "upgrades' section."
    )

    @classmethod
    def _field(cls, entry, key: str, where: str):
        """
        Read one required field out of the standings response, or say which
        field was missing and from where.

        Every other external boundary here reports what actually went
        wrong: a status is named rather than guessed at, a non JSON body is
        called one, Ollama's decoded script has its shape checked instead
        of trusted. This response was the last one still indexed blind, so
        a renamed or dropped key surfaced as a bare `KeyError:
        'Constructors'` naming neither the API, the topic, nor this parser,
        and saying nothing about the one thing it means: the shape assumed
        here is gone. That is the diagnosis the class docstring and the
        README both promise by sending the reader to this function.

        A present field stays untouched even when its value is empty, since
        an empty points string is the API reporting something and a missing
        one is the API having changed. Only the latter is a drift.
        """
        if not isinstance(entry, dict):
            raise RuntimeError(
                f"The F1 API's {where} is a {type(entry).__name__} where this "
                f"code expects an object with a '{key}' field. "
                f"{cls._SCHEMA_DRIFT_HINT}"
            )
        if key not in entry:
            present = ", ".join(sorted(entry)) or "no fields at all"
            raise RuntimeError(
                f"The F1 API's {where} has no '{key}' field, it has "
                f"{present}. {cls._SCHEMA_DRIFT_HINT}"
            )
        return entry[key]

    @classmethod
    def _list_field(cls, entry, key: str, where: str) -> list:
        """
        Read one required field that has to be a JSON array.

        _field rejects a container that is not an object, but a field
        whose value arrives as the wrong kind of container is the same
        drift and reads just as badly when it is indexed blind: a
        'StandingsLists' that came back as a string makes lists[0] a
        single character and the next read an AttributeError naming
        neither the API nor this parser.

        An empty array is not a drift. The API reporting no standings is
        a real answer about a real season, so emptiness is left for the
        caller to interpret and only the type is enforced here.
        """
        value = cls._field(entry, key, where)
        if not isinstance(value, list):
            raise RuntimeError(
                f"The F1 API's {where} has a '{key}' of type "
                f"{type(value).__name__} where this code expects an array. "
                f"{cls._SCHEMA_DRIFT_HINT}"
            )
        return value

    @classmethod
    def _parse_standings(cls, data: dict, limit: int) -> List[Fact]:
        mrdata = cls._field(data, "MRData", "response body")
        table = cls._field(mrdata, "StandingsTable", "MRData object")
        lists = cls._list_field(table, "StandingsLists", "StandingsTable object")
        if not lists:
            raise ValueError(cls._NO_DATA_MESSAGE)

        standings_list = lists[0]
        standings = cls._list_field(
            standings_list, "DriverStandings", "standings list"
        )
        if not standings:
            raise ValueError(cls._NO_DATA_MESSAGE)

        standing = standings[0]
        season = cls._field(standings_list, "season", "standings list")
        driver = cls._field(standing, "Driver", "driver standings entry")
        given = cls._field(driver, "givenName", "Driver object")
        family = cls._field(driver, "familyName", "Driver object")
        name = f"{given} {family}"

        constructors = cls._list_field(
            standing, "Constructors", "driver standings entry"
        )
        if not constructors:
            raise RuntimeError(
                f"The F1 API's driver standings entry has a 'Constructors' of "
                f"{constructors!r}, so there is no team name to put in the "
                f"fact. {cls._SCHEMA_DRIFT_HINT}"
            )
        constructor = cls._field(constructors[0], "name", "first Constructors entry")

        position = cls._field(standing, "position", "driver standings entry")
        points = cls._field(standing, "points", "driver standings entry")
        wins = cls._field(standing, "wins", "driver standings entry")

        try:
            year = int(season)
        except (TypeError, ValueError) as e:
            raise RuntimeError(
                f"The F1 API's standings list has a season of {season!r}, which "
                f"is not a year, so there is nothing to put in Fact.year. "
                f"{cls._SCHEMA_DRIFT_HINT}"
            ) from e

        # str() before comparing: the API sends these counts as strings, and a
        # drift to real JSON numbers would otherwise make 1 != "1" true and
        # narrate "won 1 races". Worth one call to keep the sentence correct
        # on a shape this code no longer has to guess about.
        plural = "" if str(wins) == "1" else "s"

        facts = [
            Fact(
                text=f"{name} finished the {season} season in P{position} "
                     f"with {points} points.",
                year=year, category="record",
            ),
            Fact(
                text=f"{name} won {wins} race{plural} in {season}, "
                     f"driving for {constructor}.",
                year=year, category="history",
            ),
        ]
        return facts[:limit]
