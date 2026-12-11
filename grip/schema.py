"""Thinker JSON schemas, parsing (no regexes) and non-destructive normalization before Rex / SAM 3. No torch."""
import json

THINK_SCHEMA = {
    "type": "object",
    "properties": {
        "object_name": {"type": "string", "minLength": 1},
        "scope": {"type": "string", "enum": ["part", "whole_object"]},
        "rex_phrase": {"type": "string", "minLength": 1},
        "sam_phrase": {"type": "string", "minLength": 1},
    },
    "required": ["object_name", "scope", "rex_phrase", "sam_phrase"],
    "additionalProperties": False,
}

CC_SCHEMA = {
    "type": "object",
    "properties": {
        "has_distinct_contact_part": {"type": "boolean"},
        "rex_phrase": {"type": "string", "minLength": 1},
        "sam_phrase": {"type": "string", "minLength": 1},
    },
    "required": ["has_distinct_contact_part", "rex_phrase", "sam_phrase"],
    "additionalProperties": False,
}

CC_PROMPT = """Look at the image.
Instruction: "{q}"
Target object: "{obj}"

Imagine a person physically interacting with this {obj} to carry out the instruction (if the instruction asks to find, locate, fetch, or bring the {obj}, imagine the person picking it up or operating it; if the instruction excludes a part such as "without using the handle", respect that exclusion).
Does this {obj} have a distinct part where the person's hand or body directly touches/grips/operates it (such as a handle, grip, knob, button, lever, or seat), OR is it a uniform object held as a whole (such as a cucumber, ball, book, or plain box)?

Reply with JSON only matching this schema:
- "has_distinct_contact_part": true if a distinct contact part exists, false if the whole object is touched/held.
- "rex_phrase": e.g. "the handle of the {obj}" (if true) or "the {obj}" (if false).
- "sam_phrase": concise 1-3 word noun phrase, e.g. "{obj} handle" (if true) or "{obj}" (if false)."""

_BAD_TOKENS = {"none", "null", "n/a", "unknown"}
_ARTICLES = {"the", "a", "an"}
_NOISE = {"whole", "entire"}


def last_json(text):
    """Return the last JSON object in a model reply (code fences, prose, nested braces allowed), or None."""
    dec = json.JSONDecoder()
    t = text or ""
    i = t.rfind("{")
    while i >= 0:
        try:
            v, _ = dec.raw_decode(t[i:])
            if isinstance(v, dict):
                return v
        except ValueError:
            pass
        i = t.rfind("{", 0, i)
    return None


def parse_think(text):
    """Validate and return the last Thinker JSON dict, or None if missing/invalid/contains bad tokens."""
    d = last_json(text)
    if not isinstance(d, dict):
        return None
    if d.get("scope") not in ("part", "whole_object"):
        return None
    out = {}
    for k in ("object_name", "scope", "rex_phrase", "sam_phrase"):
        v = d.get(k)
        if not isinstance(v, str) or not v.strip():
            return None
        if v.strip().lower() in _BAD_TOKENS:
            return None
        out[k] = v.strip()
    return out


def _ws(s):
    return " ".join((s or "").strip().split())


def _drop_words(s, drop, leading_only=False):
    words = _ws(s).split()
    if leading_only:
        i = 0
        while i < len(words) and words[i].lower() in drop:
            i += 1
        return " ".join(words[i:])
    return " ".join(w for w in words if w.lower() not in drop)


def _core_words(s):
    return [w.lower() for w in _ws(s).split() if w.lower() not in (_ARTICLES | _NOISE)]


def sanitize(d):
    """Non-destructive token normalization for Thinker outputs before Rex and SAM 3 (no regexes)."""
    obj_c = _drop_words(_drop_words(d.get("object_name", ""), _ARTICLES, leading_only=True), _NOISE).lower() or "object"

    scope = d.get("scope", "part")
    if scope not in ("part", "whole_object"):
        scope = "part"

    rex_p = _drop_words(d.get("rex_phrase", ""), _NOISE) or f"the {obj_c}"
    sam_p = _drop_words(_drop_words(d.get("sam_phrase", ""), _NOISE), _ARTICLES, leading_only=True).lower() or obj_c

    # sam_p decides what SAM 3 segments; rex_p may carry location adjectives ("the silver drawer handle on ...")
    if scope == "part" and _core_words(sam_p) == _core_words(obj_c):
        scope = "whole_object"

    return {
        "object_name": obj_c,
        "scope": scope,
        "rex_phrase": rex_p,
        "sam_phrase": sam_p,
    }


assert sanitize({
    "object_name": "cucumber",
    "scope": "whole_object",
    "rex_phrase": "the whole cucumber",
    "sam_phrase": "the whole cucumber",
}) == {
    "object_name": "cucumber",
    "scope": "whole_object",
    "rex_phrase": "the cucumber",
    "sam_phrase": "cucumber",
}
assert sanitize({
    "object_name": "towel",
    "scope": "whole_object",
    "rex_phrase": "the orange towel hanging at the upper right",
    "sam_phrase": "towel",
}) == {
    "object_name": "towel",
    "scope": "whole_object",
    "rex_phrase": "the orange towel hanging at the upper right",
    "sam_phrase": "towel",
}
assert sanitize({
    "object_name": "suitcase",
    "scope": "part",
    "rex_phrase": "the top carrying handle of the suitcase",
    "sam_phrase": "suitcase top handle",
})["sam_phrase"] == "suitcase top handle"
assert sanitize({
    "object_name": "scissors",
    "scope": "part",
    "rex_phrase": "the handles of the scissors",
    "sam_phrase": "scissors handles",
})["sam_phrase"] == "scissors handles"
assert sanitize({
    "object_name": "doorknob",
    "scope": "part",
    "rex_phrase": "the doorknob",
    "sam_phrase": "doorknob",
})["scope"] == "whole_object"
assert parse_think('{"object_name": "pancake", "scope": "whole_object", "rex_phrase": "none", "sam_phrase": "pancake none"}') is None
assert parse_think('{"object_name": "none", "scope": "whole_object", "rex_phrase": "none", "sam_phrase": "none"}') is None
