"""Tag vocabularies — what a tag-trained image model actually knows.

Moved here from the easel plugin, which now leaves everything Danbooru to this server.
A vocabulary is data in `data/vocabulary/<name>/`:

  tags.json      {"tags": [[tag, category, post_count], ...], "aliases": {alias: tag}}
  taxonomy.json  {tag: {"kind", "slot", "group", "explicit"}}         (optional)
  characters.json {tag: {"series", "count", "appearance", "outfit", "sample"}}  (optional)
  info.json      {"description", "search_kinds", "outside", "outside_reason"}  (optional)

Everything here is offline and in memory: about
32k entries, so a lookup costs milliseconds.

An index is never the whole truth: it holds the tags popular enough to have been
learned. "Not found" therefore means "do not rely on this as a tag", not "this word
is forbidden" — the caller can still say the same thing in plain language.
"""
from __future__ import annotations

import difflib
import json
import math
import re
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

# Danbooru category ids, as stored in tags.json.
_CATEGORIES = {0: "general", 1: "artist", 3: "series", 4: "character", 5: "meta"}
_WEIGHTED = re.compile(r"^\((.+):\s*-?\d+(?:\.\d+)?\)$")


class VocabularyError(ValueError):
    """A vocabulary that is missing or unreadable."""


def normalize(tag: str) -> str:
    """The canonical spelling of a tag: lowercase, spaces for underscores, and without
    prompt-weight syntax, so `(Princess_Carry:2)` and `princess carry` are one tag."""
    text = (tag or "").strip()
    weighted = _WEIGHTED.match(text)
    if weighted:
        text = weighted.group(1)
    return " ".join(text.lower().replace("_", " ").split())


@dataclass
class Vocabulary:
    name: str
    description: str = ""
    #: tag -> (category name, post count)
    tags: dict[str, tuple[str, int]] = field(default_factory=dict)
    #: alias -> canonical tag
    aliases: dict[str, str] = field(default_factory=dict)
    #: tag -> kind (appearance, garment, pose, framing, lighting, background, ...)
    kinds: dict[str, str] = field(default_factory=dict)
    #: The kinds a caller may filter a search by. Kinds left out still classify tags
    #: but are not offered as filters.
    search_kinds: list[str] = field(default_factory=list)
    #: character tag -> what the character looks like, precomputed (see scripts/).
    characters: dict[str, dict] = field(default_factory=dict)
    outside: list[re.Pattern[str]] = field(default_factory=list)
    outside_reason: str = ""

    def filters(self) -> list[str]:
        """Every value `search(kind=...)` accepts: the tag categories that occur, plus
        the vocabulary's public kinds."""
        kinds = self.search_kinds or sorted(set(self.kinds.values()))
        return sorted({cat for cat, _ in self.tags.values()} | set(kinds))

    def _entry(self, tag: str) -> dict:
        category, count = self.tags[tag]
        entry = {"tag": tag, "category": category, "posts": count}
        if tag in self.kinds:
            entry["kind"] = self.kinds[tag]
        return entry

    def check(self, raw: str) -> dict:
        """Look one tag up. `status` is one of:

        ok           a tag in the index (with category and post count)
        alias        a known alias; `use` is the tag to write instead
        not_checked  a kind of tag this index does not cover (quality, rating, artist)
        not_found    not in the index; `suggestions` are the nearest real tags
        """
        tag = normalize(raw)
        if not tag:
            return {"input": raw, "status": "not_found", "suggestions": []}
        if tag in self.tags:
            result = {"input": raw, "status": "ok", **self._entry(tag)}
            if tag in self.characters:
                result["character"] = self.characters[tag]
            # `fern` is a plant; the character is `fern (sousou no frieren)`. Point at
            # qualified names so a bare word is not mistaken for the character.
            qualified = sorted((t for t in self.tags if t.startswith(tag + " (")),
                               key=lambda t: self.tags[t][1], reverse=True)[:4]
            if qualified and result["category"] not in ("character", "series"):
                result["see_also"] = qualified
            return result
        if tag in self.aliases:
            return {"input": raw, "status": "alias", "use": self.aliases[tag]}
        if any(pattern.match(tag) for pattern in self.outside):
            return {"input": raw, "status": "not_checked", "reason": self.outside_reason}
        suggestions = [hit["tag"] for hit in self.search(tag, limit=5)]
        for near in difflib.get_close_matches(tag, self.tags, n=3, cutoff=0.82):
            if near not in suggestions:
                suggestions.append(near)
        return {"input": raw, "status": "not_found", "suggestions": suggestions[:6]}

    def search(self, query: str, kind: str | None = None, limit: int = 10) -> list[dict]:
        """Tags matching the words of `query`, most useful first.

        A tag matches when every query word starts one of its words ("hug behind" finds
        `hug from behind`); failing that, when most of them do. Popular tags rank higher,
        because a tag the model saw often is a tag it draws reliably. `kind` narrows the
        results to a category (character, series, general) or a taxonomy kind (pose,
        garment, framing, lighting, background). When no tag holds every word, the most
        common tags holding any one of them are returned instead."""
        words = normalize(query).split()
        if not words or max(len(w) for w in words) < 2:
            return []
        phrase = " ".join(words)
        wanted = (kind or "").strip().lower() or None
        scored: dict[str, float] = {}
        partial: dict[str, float] = {}

        def offer(tag: str, base: float) -> None:
            score = base + math.log10(self.tags[tag][1] + 1)
            if score > scored.get(tag, -1.0):
                scored[tag] = score

        def allowed(tag: str) -> bool:
            return wanted is None or wanted in (self.tags[tag][0], self.kinds.get(tag))

        for tag in self.tags:
            if not allowed(tag):
                continue
            if tag == phrase:
                offer(tag, 12.0)
                continue
            tag_words = tag.replace("(", " ").replace(")", " ").split()
            hits = sum(1 for w in words if any(t.startswith(w) for t in tag_words))
            if hits == len(words):
                # Prefer tags that are little more than the query itself.
                offer(tag, 6.0 if tag.startswith(phrase) else 5.0 - 0.3 * (len(tag_words) - len(words)))
            elif len(words) > 2 and hits >= len(words) - 1:
                offer(tag, 2.0)
            elif hits and any(len(w) >= 4 and any(t.startswith(w) for t in tag_words)
                              for w in words):
                partial[tag] = math.log10(self.tags[tag][1] + 1) - 0.5 * len(tag_words)
        for alias, tag in self.aliases.items():
            if tag in self.tags and allowed(tag):
                if alias == phrase:
                    offer(tag, 8.0)
                elif len(words) == 1 and alias.startswith(phrase):
                    offer(tag, 3.0)

        if not scored:
            # Nothing holds every word ("reading book"): fall back to the most common
            # short tags that hold any one of them, so the caller still gets real tags.
            scored = partial
        ranked = sorted(scored, key=lambda t: scored[t], reverse=True)[:max(1, min(limit, 30))]
        return [self._entry(tag) for tag in ranked]


def _read(path: Path, required: bool):
    if not path.is_file():
        if required:
            raise VocabularyError(f"vocabulary file not found: {path}")
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise VocabularyError(f"{path} is not valid JSON: {exc}") from None


@lru_cache(maxsize=4)
def load(vocab_dir: Path, name: str) -> Vocabulary:
    """Load `vocabularies/<name>/` once and keep it in memory."""
    if not name or any(c in name for c in "/\\.:"):
        raise VocabularyError(f"'{name}' is not a vocabulary name")
    root = vocab_dir / name
    data = _read(root / "tags.json", required=True)
    try:
        tags = {normalize(tag): (_CATEGORIES.get(category, "general"), int(count))
                for tag, category, count in data["tags"]}
        aliases = {normalize(alias): normalize(tag)
                   for alias, tag in (data.get("aliases") or {}).items()}
    except (KeyError, TypeError, ValueError) as exc:
        raise VocabularyError(f"{root / 'tags.json'} has an unexpected shape: {exc!r}") from None
    taxonomy = _read(root / "taxonomy.json", required=False) or {}
    info = _read(root / "info.json", required=False) or {}
    characters = _read(root / "characters.json", required=False) or {}
    return Vocabulary(
        name=name, description=info.get("description", ""), tags=tags,
        # An alias that is also a real tag must not shadow it.
        aliases={a: t for a, t in aliases.items() if a not in tags},
        kinds={normalize(tag): meta["kind"] for tag, meta in taxonomy.items()
               if isinstance(meta, dict) and meta.get("kind") and normalize(tag) in tags},
        search_kinds=list(info.get("search_kinds", [])),
        characters={normalize(tag): data for tag, data in characters.items()
                    if isinstance(data, dict) and normalize(tag) in tags},
        outside=[re.compile(p) for p in info.get("outside", [])],
        outside_reason=info.get("outside_reason", ""))


#: Where the bundled vocabularies live.
# Inside the package when installed from a wheel; the repository's data/ otherwise.
VOCAB_DIR = (Path(__file__).resolve().parent / "data" if (Path(__file__).resolve().parent / "data").is_dir() else Path(__file__).resolve().parents[2] / "data") / "vocabulary"
DEFAULT = "danbooru"


def default() -> Vocabulary:
    """The bundled Danbooru vocabulary."""
    return load(VOCAB_DIR, DEFAULT)
