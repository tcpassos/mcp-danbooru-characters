"""Tag vocabulary: lookups, search, and the check_tags / search_tags tools.

Moved from the easel plugin together with the vocabulary data.
"""
from __future__ import annotations

import json

import pytest

from mcp_danbooru import server, vocab


@pytest.fixture(scope="module")
def danbooru():
    return vocab.default()


@pytest.mark.parametrize("raw, expected", [
    ("Ikari_Shinji", "ikari shinji"),
    ("  hug  from_behind ", "hug from behind"),
    ("(princess carry:2)", "princess carry"),
    ("(chibi:1.5)", "chibi"),
    ("fern (sousou no frieren)", "fern (sousou no frieren)"),   # brackets in a name stay
])
def test_normalize(raw, expected):
    assert vocab.normalize(raw) == expected


def test_known_tags_report_category_and_popularity(danbooru):
    shinji = danbooru.check("Ikari_Shinji")
    assert shinji["status"] == "ok" and shinji["category"] == "character" and shinji["posts"] > 0
    carry = danbooru.check("(princess carry:2)")
    assert carry["status"] == "ok" and carry["kind"] == "pose"
    assert danbooru.check("neon genesis evangelion")["category"] == "series"


def test_alias_points_at_the_canonical_tag(danbooru):
    alias, target = next(iter(danbooru.aliases.items()))
    assert danbooru.check(alias) == {"input": alias, "status": "alias", "use": target}
    assert target in danbooru.tags


def test_misspelled_tag_gets_the_right_suggestion(danbooru):
    result = danbooru.check("shared umbrela")
    assert result["status"] == "not_found" and "shared umbrella" in result["suggestions"]


@pytest.mark.parametrize("tag", ["masterpiece", "best quality", "score_7", "safe", "@wlop",
                                 "year 2025", "absurdres"])
def test_quality_rating_and_artist_tags_are_not_judged(danbooru, tag):
    result = danbooru.check(tag)
    assert result["status"] == "not_checked" and "not in this index" in result["reason"]


def test_bare_word_that_is_also_a_character_points_at_the_qualified_name(danbooru):
    result = danbooru.check("fern")
    assert result["status"] == "ok" and result["category"] == "general"
    assert "fern (sousou no frieren)" in result["see_also"]


def test_search_matches_every_word_by_prefix(danbooru):
    assert danbooru.search("hug behind")[0]["tag"] == "hug from behind"
    assert danbooru.search("umbrella")[0]["tag"] == "umbrella"


@pytest.mark.parametrize("query, kind, expected", [
    ("sitting", "pose", "sitting"),
    ("from", "framing", "from behind"),
    ("fern", "character", "fern (sousou no frieren)"),
    ("frieren", "series", "sousou no frieren"),
])
def test_search_can_be_narrowed_by_kind(danbooru, query, kind, expected):
    hits = danbooru.search(query, kind=kind)
    assert hits[0]["tag"] == expected
    assert all(kind in (h["category"], h.get("kind")) for h in hits)


def test_search_falls_back_to_single_words(danbooru):
    tags = [h["tag"] for h in danbooru.search("reading book")]
    assert "book" in tags and "reading" in tags


def test_search_ignores_empty_and_one_letter_queries(danbooru):
    assert danbooru.search("") == [] and danbooru.search("a") == []


def test_missing_or_unsafe_vocabulary_name(tmp_path):
    with pytest.raises(vocab.VocabularyError, match="not found"):
        vocab.load(tmp_path, "nope")
    with pytest.raises(vocab.VocabularyError, match="not a vocabulary name"):
        vocab.load(tmp_path, "../danbooru")


def test_check_tags_tool_summarizes():
    report = json.loads(server.check_tags(["ikari shinji", "eva_01", "shared umbrela",
                                           "masterpiece"]))
    assert report["vocabulary"] == "danbooru"
    assert report["summary"] == {"ok": 2, "not_found": 1, "not_checked": 1}


def test_search_tags_tool_rejects_an_unknown_kind():
    report = json.loads(server.search_tags("hat", kind="weather"))
    assert report["status"] == "error" and "garment" in report["error"]
    assert json.loads(server.search_tags("hat", kind="garment"))["results"]
