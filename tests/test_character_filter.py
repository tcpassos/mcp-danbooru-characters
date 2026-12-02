"""Character descriptions hold appearance and ordinary clothing only, in every tool."""
from __future__ import annotations

import json

import pytest

from mcp_danbooru import character_filter as cf
from mcp_danbooru import server

BLOCKED_WORDS = ("breast", "panties", "nude", "naked", "lingerie", "cleavage", "navel",
                 "see-through", "underwear", "bikini", "swimsuit", "leotard", "garter",
                 "fishnet", "thighhighs", "playboy", "microskirt", "bodysuit", "bra")


def _blocked(tag: str) -> bool:
    """A blocked word as a whole word, or as the start of one (`breasts`, `swimsuits`)."""
    words = tag.replace("_", " ").replace(":", " ").lower().split()
    return any(w.startswith(b) for w in words for b in BLOCKED_WORDS if b != "bra") or "bra" in words


@pytest.mark.parametrize("tag", [
    "long hair", "blue_eyes", "ponytail", "twin braids", "cat tail", "hair ornament",
    "glasses", "white dress", "black gloves", "long sleeves", "sailor collar", "red ribbon",
])
def test_ordinary_appearance_and_clothing_pass(tag):
    assert cf.allowed_appearance(tag) or cf.allowed_clothing(tag)


@pytest.mark.parametrize("tag", [
    "large_breasts", "flat chest", "panties", "see-through clothes", "bikini",
    "school swimsuit", "string bikini", "thighhighs", "lace-trimmed thighhighs",
    "garter straps", "open clothes", "bare shoulders", "navel", "playboy bunny",
    "microskirt", "leotard", "bodysuit", "fishnets", "torn clothes",
])
def test_body_exposure_and_intimate_tags_never_pass(tag):
    assert not cf.allowed_appearance(tag) and not cf.allowed_clothing(tag)


def test_an_unknown_tag_is_dropped():
    assert not cf.allowed_clothing("some invented garment")


def test_filter_record_keeps_only_allowed_tags():
    record = {"id": 1, "name": "x", "gender": "1girl",
              "characteristics": ["long_hair", "blue_eyes", "large_breasts"],
              "clothing": ["white_dress", "panties", "black_gloves", "see-through_clothes"]}
    clean = cf.filter_record(record)
    assert clean["characteristics"] == ["long_hair", "blue_eyes"]
    assert clean["clothing"] == ["white_dress", "black_gloves"]
    assert record["clothing"][1] == "panties"          # the original is not changed


def test_the_filter_can_be_turned_off(monkeypatch):
    monkeypatch.setenv(cf.ENV, "off")
    record = {"characteristics": ["large_breasts"], "clothing": ["panties"]}
    assert cf.filter_record(record) is record


def test_no_loaded_character_carries_a_blocked_tag():
    """Every tool reads the loaded records, so checking them covers every tool."""
    for record in server._BY_ID.values():
        for tag in (record.get("characteristics") or []) + (record.get("clothing") or []):
            assert not _blocked(tag), (record["name"], tag)


def test_the_character_tools_return_filtered_lists():
    record = next(r for r in server._BY_ID.values()
                  if r.get("characteristics") and r.get("clothing"))
    name = record["name"]
    for text in (server.get_character_tags(name), server.get_character_appearance(name),
                 server.get_character_outfit(name)):
        assert not any(_blocked(t) for t in text.replace(chr(10), ",").split(","))
