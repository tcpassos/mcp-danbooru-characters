"""What may describe a character: appearance and ordinary clothing, nothing else.

Every character record passes through `filter_record` when the data loads, so no tool
can return anything else. A tag stays only when the bundled taxonomy
(`data/vocabulary/danbooru/taxonomy.json`) files it as:

  - `appearance` (hair, eyes, ears, skin, wings, tail, horns) for `characteristics`;
  - `garment` in an ordinary clothing group for `clothing`;

and never when the taxonomy flags it explicit. Body shape, age and anything from the
sexual pages of the Danbooru wiki cannot come out: many characters in the dataset are
minors or look like children, and their description must never sexualize them. A tag
the taxonomy does not know is dropped, so the rule is an allowlist, not a blocklist.

These are the same rules the easel plugin applied to its own character sheets.
"""
from __future__ import annotations

import os
from functools import lru_cache

#: Clothing groups that hold ordinary garments.
GARMENT_GROUPS = frozenset({"attire", "headwear", "legwear", "eyewear", "curated"})

#: Common, harmless tags the taxonomy does not list (it comes from the Danbooru wiki's
#: tag-group pages, which leave out many everyday hairstyles and garments).
EXTRA_APPEARANCE = frozenset({
    "ponytail", "side ponytail", "high ponytail", "low ponytail", "braid", "single braid",
    "twin braids", "french braid", "crown braid", "side braid", "hair bun", "double bun",
    "single hair bun", "twintails", "low twintails", "short twintails", "drill hair",
    "twin drills", "sidelocks", "ahoge", "bangs", "blunt bangs", "swept bangs",
    "parted bangs", "hair between eyes", "hair over one eye", "hair intakes", "wavy hair",
    "messy hair", "straight hair", "hime cut", "bob cut", "short hair", "medium hair",
    "long hair", "very long hair", "absurdly long hair", "facial hair", "beard",
    "mustache", "freckles", "mole under eye", "heterochromia", "halo",
})
EXTRA_CLOTHING = frozenset({
    "long sleeves", "short sleeves", "sleeveless", "wide sleeves", "detached sleeves",
    "puffy sleeves", "sleeves past wrists", "ribbon", "hair ribbon", "neck ribbon", "bow",
    "hair bow", "bowtie", "jewelry", "necklace", "bracelet", "gloves", "fingerless gloves",
    "elbow gloves", "sailor collar", "necktie", "scarf", "cape", "cloak", "capelet",
    "apron", "hairband", "hairclip", "hair flower", "headband", "belt", "boots", "shoes",
    "sandals", "socks", "pantyhose", "kneehighs", "jacket", "coat", "hoodie", "vest",
    "shirt", "skirt", "dress", "pants", "shorts", "uniform", "school uniform", "armor",
    "hat", "beret", "crown", "tiara", "hood", "kimono", "japanese clothes", "sweater",
})
#: Words that may precede an allowed garment or hairstyle without changing what it is:
#: colours and plain shape words. `white dress` is allowed because `dress` is.
SAFE_MODIFIERS = frozenset({
    "black", "white", "red", "blue", "green", "yellow", "pink", "purple", "brown", "grey",
    "gray", "orange", "aqua", "silver", "gold", "beige", "light", "dark", "multicolored",
    "two-tone", "striped", "plaid", "checkered", "frilled", "pleated", "puffy", "long",
    "short", "wide", "detached", "hooded", "high", "low", "single", "double", "twin",
    "side", "front", "back", "large", "small", "round", "lace-trimmed", "fur-trimmed",
    "sailor", "school", "open-toe", "knee", "ankle",
    # animal parts: `cat tail` is allowed because `tail` is
    "cat", "fox", "dog", "wolf", "horse", "rabbit", "mouse", "bear", "tiger", "lion",
    "cow", "sheep", "goat", "deer", "bird", "dragon", "demon", "fake", "animal",
})
#: A word anywhere in a tag that makes it revealing, intimate or body-focused. Such a
#: tag is refused whatever the taxonomy says: the taxonomy files several of these as
#: ordinary attire, and no description of a character should carry them.
REVEALING = frozenset({
    "swimsuit", "bikini", "leotard", "see-through", "lingerie", "underwear", "bra",
    "panties", "garter", "garters", "fishnet", "fishnets", "torn", "slingshot", "string",
    "side-tie", "micro", "revealing", "underboob", "sideboob", "backless", "highleg",
    "cutout", "clothing cutout", "thighlet", "thigh", "strap", "bandeau", "naked", "nude",
    "breasts", "breast", "cleavage", "navel", "midriff", "stomach", "abs", "ass", "hips",
    "thighs", "skindentation", "latex", "bondage", "harness", "o-ring", "bunnysuit",
    "maebari", "pasties", "chest", "pubic", "crotch", "groin", "lipstick", "eyeshadow",
    "microskirt", "playboy", "bunny", "swim", "lowleg", "thighhighs", "straps",
    "back-straps", "criss-cross",
})
#: Set to "off" to serve the dataset's lists unfiltered.
ENV = "DANBOORU_CHARACTER_FILTER"


def enabled() -> bool:
    return os.environ.get(ENV, "on").strip().lower() not in ("off", "0", "false", "no")


def _spaced(tag: str) -> str:
    return " ".join(tag.lower().replace("_", " ").split())


@lru_cache(maxsize=1)
def _allowed() -> tuple[frozenset[str], frozenset[str]]:
    try:
        from mcp_danbooru import vocab
    except ImportError:
        import vocab  # type: ignore[no-redef]  # run as a script
    import json

    taxonomy = json.loads((vocab.VOCAB_DIR / vocab.DEFAULT / "taxonomy.json")
                          .read_text(encoding="utf-8"))
    appearance, clothing, blocked = set(EXTRA_APPEARANCE), set(EXTRA_CLOTHING), set()
    for tag, meta in taxonomy.items():
        if not isinstance(meta, dict):
            continue
        if meta.get("explicit") or meta.get("kind") in ("exposure", "act"):
            blocked.add(_spaced(tag))
        elif meta.get("kind") == "appearance":
            appearance.add(_spaced(tag))
        elif meta.get("kind") == "garment" and meta.get("group") in GARMENT_GROUPS:
            clothing.add(_spaced(tag))
    return frozenset(appearance - blocked), frozenset(clothing - blocked), frozenset(blocked)


def _revealing(tag: str) -> bool:
    words = set(tag.replace("_", " ").split())
    return bool(words & REVEALING) or any(w in tag for w in REVEALING if " " in w)


def _allowed_in(tag: str, allowed: frozenset[str]) -> bool:
    """`tag` is allowed, or is safe modifiers in front of an allowed tag."""
    tag = _spaced(tag)
    if tag in _allowed()[2] or _revealing(tag):
        return False
    if tag in allowed:
        return True
    words = tag.split()
    for cut in range(1, len(words)):
        head = " ".join(words[cut:])
        if head in allowed and all(w in SAFE_MODIFIERS for w in words[:cut]):
            return True
    return False


def _either() -> frozenset[str]:
    appearance, clothing, _ = _allowed()
    return appearance | clothing


# The dataset files accessories such as `hair ornament` or `glasses` under
# characteristics, and hairstyles under clothing now and then, so either list accepts
# both kinds; what never passes is decided by the blocks above, not by the list.
def allowed_appearance(tag: str) -> bool:
    return _allowed_in(tag, _either())


def allowed_clothing(tag: str) -> bool:
    return _allowed_in(tag, _either())


def filter_record(record: dict) -> dict:
    """A copy of `record` whose characteristics and clothing hold only allowed tags."""
    if not enabled():
        return record
    clean = dict(record)
    clean["characteristics"] = [t for t in record.get("characteristics") or []
                                if allowed_appearance(t)]
    clean["clothing"] = [t for t in record.get("clothing") or [] if allowed_clothing(t)]
    return clean
