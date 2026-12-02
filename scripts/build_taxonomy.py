"""Build `vocabularies/danbooru/taxonomy.json` from Danbooru's tag-group wiki pages.

The taxonomy says what KIND of thing a tag is (appearance, garment, pose, framing,
lighting, background), which lets `search_tags` filter by kind and lets the character
builder keep only appearance and clothing.

Two rules shape it, both learned from getting them wrong:

1. A wiki page is not a kind. Pages mix things: the eyes page holds iris colours,
   gazes, expressions and accessories. So the mapping is by (page, subsection), and a
   subsection that is not listed is left out rather than guessed.
2. "Explicit" is a flag, not a kind. A tag that appears on a sexual page is flagged
   `explicit` whatever its kind, so a consumer can drop it without losing, say, every
   garment. Pages are also read in a fixed order and the first accepted listing sets
   the kind, with the sexual pages last, so a plain tag they happen to mention keeps
   its plain kind.

Usage (network: a couple of dozen read-only requests to danbooru.donmai.us):
    uv run python scripts/build_taxonomy.py --discover   # print pages and subsections
    uv run python scripts/build_taxonomy.py              # write taxonomy.json
"""
from __future__ import annotations

import json
import re
import sys
import time
import urllib.request
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VOCAB = ROOT / "data" / "vocabulary" / "danbooru"
API = "https://danbooru.donmai.us/wiki_pages/tag_group:{}.json"
USER_AGENT = "tag-taxonomy-builder/1.0"

#: Accept every subsection of a page.
ALL = "*"
#: Accept the tags listed before the first subsection header.
TOP = "<top>"

# Pages in priority order: the first accepted listing of a tag sets its kind.
# Each entry: (page, kind, explicit, accepted subsections). A subsection is accepted
# when one of the given lowercase needles occurs in its header; ALL accepts the page.
PAGES: list[tuple[str, str, bool, list[str] | str]] = [
    ("lighting", "lighting", False, ALL),
    ("backgrounds", "background", False, ALL),
    ("posture", "pose", False, ALL),
    ("gestures", "pose", False, ALL),
    ("hair_color", "appearance", False, ["specific colors", "multiple colors"]),
    # Not "head hair over the body" (hair used as cover) nor "misc" (alternate styles).
    ("hair_styles", "appearance", False, [
        "front of the head", "ponytails", "braids", "elaborately", "hair buns", "hair texture",
        "top of the head", "length and volume", "big hair", "traditional chinese",
        "short hair", "long hair", "medium hair", "back of the head"]),
    # Iris, pupil and sclera only. Gazes, expressions and eye accessories are actions
    # or objects, not what a character looks like.
    ("eyes_tags", "appearance", False, ["colors", "form of the pupils", "sclera"]),
    ("ears_tags", "appearance", False, ["animal ears", "other ears"]),
    ("skin_color", "appearance", False, ["natural colors", "unnatural colors", "quantity"]),
    ("wings", "appearance", False, [TOP, "types", "colors (solid)", "insect wings",
                                    "elemental wings", "location (body)", "color variations"]),
    ("attire", "garment", False, ALL),
    ("headwear", "garment", False, ALL),
    ("legwear", "garment", False, ALL),
    ("eyewear", "garment", False, ALL),
    ("image_composition", "framing", False, ALL),
    # Sexual pages last: they only set the kind of tags no other page claimed, and
    # they flag every tag they list.
    ("sexual_attire", "garment", True, ALL),
    ("nudity", "exposure", True, ALL),
    ("sexual_positions", "act", True, ALL),
    ("sex_acts", "act", True, ALL),
]

# Plain tags that a sexual page mentions in passing; they are not explicit themselves.
NOT_EXPLICIT: set[str] = {"tail", "tan"}

# (page, needle in subsection) -> body region a garment covers. Longest needle wins.
REGION_RULES: list[tuple[str, str, str]] = [
    ("attire", "topwear", "top"), ("attire", "shirt", "top"), ("attire", "outerwear", "top"),
    ("attire", "bottomwear", "bottom"), ("attire", "pants", "bottom"),
    ("attire", "legs and feet", "other"), ("attire", "legwear", "other"),
    ("attire", "shoes", "other"), ("attire", "footwear", "other"),
    ("attire", "dress", "full"), ("attire", "swimsuit", "full"), ("attire", "bodysuit", "full"),
    ("attire", "uniform", "full"), ("attire", "costume", "full"), ("attire", "traditional", "full"),
    ("headwear", "", "other"), ("legwear", "", "other"), ("eyewear", "", "other"),
]

# Tags no page lists as a bare tag: parent garments the wiki gives only through their
# variants, and a few common traits that have no tag-group page. These override the pages.
CURATED: dict[str, dict] = {
    "dress": {"kind": "garment", "region": "full"},
    "gown": {"kind": "garment", "region": "full"},
    "robe": {"kind": "garment", "region": "full"},
    "turtleneck": {"kind": "garment", "region": "top"},
    "hakama": {"kind": "garment", "region": "bottom"},
    "one-piece swimsuit": {"kind": "garment", "region": "full"},
    "china dress": {"kind": "garment", "region": "full"},
    "tail": {"kind": "appearance", "slot": "tail"},
    "horns": {"kind": "appearance", "slot": "horns"},
    "single horn": {"kind": "appearance", "slot": "horns"},
    "fang": {"kind": "appearance", "slot": "face"},
    "freckles": {"kind": "appearance", "slot": "face"},
    "mole under eye": {"kind": "appearance", "slot": "face"},
    "facial mark": {"kind": "appearance", "slot": "face"},
    "scar on face": {"kind": "appearance", "slot": "face"},
}

_HEADER = re.compile(r"\s*h[1-6](?:#[\w-]+)?\.\s*(.+)")
_LINK = re.compile(r"\[\[([^\]|]+)(?:\|[^\]]+)?\]\]")
_SKIP_SECTIONS = ("see also", "related")
_NOT_TAGS = ("tag group:", "list of ", "howto:", "help:", "about:")


def fetch_body(page: str) -> str:
    request = urllib.request.Request(API.format(page), headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=30) as response:
        return json.loads(response.read())["body"]


def clean_header(text: str) -> str:
    """`[[Smile]]` and `[[helmet]]s` become `smile` and `helmets`."""
    return _LINK.sub(lambda m: m.group(1), text).strip().lower()


def parse(body: str) -> list[tuple[str, str]]:
    """(tag, subsection) for every tag bullet on a page, in page order.

    The table of contents (inside [expand]) and the "see also" / "related" sections are
    skipped. Every link on a bullet counts, not only the first."""
    found: list[tuple[str, str]] = []
    section, in_toc = "", False
    for line in body.splitlines():
        low = line.strip().lower()
        if low.startswith("[expand"):
            in_toc = True
            continue
        if in_toc:
            in_toc = not low.startswith("[/expand]")
            continue
        header = _HEADER.match(line)
        if header:
            section = clean_header(header.group(1))
            if section.startswith(_SKIP_SECTIONS):
                section = "__skip__"
            continue
        if section == "__skip__" or not line.lstrip().startswith("*"):
            continue
        for link in _LINK.findall(line):
            tag = " ".join(link.strip().lower().replace("_", " ").split())
            if tag and not tag.startswith(_NOT_TAGS):
                found.append((tag, section))
    return found


def accepted(section: str, rule: list[str] | str) -> bool:
    if rule == ALL:
        return True
    if not section:
        return TOP in rule
    return any(needle != TOP and needle in section for needle in rule)


def region_for(page: str, section: str) -> str | None:
    best: tuple[int, str] | None = None
    for rule_page, needle, region in REGION_RULES:
        if rule_page == page and needle in section and (best is None or len(needle) > best[0]):
            best = (len(needle), region)
    return best[1] if best else None


def build(bodies: dict[str, str]) -> dict[str, dict]:
    taxonomy: dict[str, dict] = {}
    explicit: set[str] = set()
    for page, kind, is_explicit, rule in PAGES:
        for tag, section in parse(bodies.get(page, "")):
            if is_explicit:
                explicit.add(tag)
            if tag in taxonomy or not accepted(section, rule):
                continue
            entry: dict = {"kind": kind, "group": page}
            if section:
                entry["slot"] = section
            if kind == "garment":
                region = region_for(page, section)
                if region:
                    entry["region"] = region
            taxonomy[tag] = entry
    for tag, entry in CURATED.items():
        taxonomy[tag] = {"group": "curated", **entry}
    for tag in explicit - NOT_EXPLICIT:
        if tag in taxonomy:
            taxonomy[tag]["explicit"] = True
    return taxonomy


def discover(bodies: dict[str, str]) -> None:
    for page, kind, is_explicit, rule in PAGES:
        sections: dict[str, list[str]] = defaultdict(list)
        for tag, section in parse(bodies.get(page, "")):
            sections[section].append(tag)
        total = sum(len(tags) for tags in sections.values())
        print(f"\n=== {page} -> {kind}{' (explicit)' if is_explicit else ''}: {total} tags")
        for section, tags in sorted(sections.items(), key=lambda kv: -len(kv[1])):
            mark = "  " if accepted(section, rule) else "x "
            print(f"  {mark}[{section}] {len(tags)}: {', '.join(tags[:6])}")


def main() -> None:
    extra = [a for a in sys.argv[1:] if not a.startswith("--")]
    pages = [p for p, *_ in PAGES] + extra
    bodies: dict[str, str] = {}
    for page in pages:
        try:
            bodies[page] = fetch_body(page)
        except Exception as exc:  # noqa: BLE001 - report and continue with the other pages
            print(f"[{page}] fetch failed: {exc}", file=sys.stderr)
        time.sleep(1.0)  # one request per second: polite to a public API
    if "--discover" in sys.argv:
        for page in extra:  # pages named on the command line are shown unfiltered
            PAGES.append((page, "?", False, ALL))
        discover(bodies)
        return
    taxonomy = build(bodies)
    out = VOCAB / "taxonomy.json"
    out.write_text(json.dumps(taxonomy, ensure_ascii=False, indent=0, sort_keys=True) + "\n",
                   encoding="utf-8")
    kinds: dict[str, int] = defaultdict(int)
    for entry in taxonomy.values():
        kinds[entry["kind"]] += 1
    print(f"{len(taxonomy)} tags -> {out}")
    print("by kind:", dict(sorted(kinds.items(), key=lambda kv: -kv[1])))
    print("explicit:", sum(1 for e in taxonomy.values() if e.get("explicit")))


if __name__ == "__main__":
    main()
