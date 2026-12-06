"""Company name normalization, so 'TD Bank', 'TD' and 'td' share one key.

The key is used for the company-grouped split and later for tracker matching.
"""

from __future__ import annotations

import re
import unicodedata

# Trailing words that do not change which company it is.
_SUFFIXES = {
    "bank",
    "inc",
    "incorporated",
    "ltd",
    "limited",
    "corp",
    "corporation",
    "co",
    "company",
    "group",
    "llc",
    "plc",
    "lp",
    "financial",
    "canada",
    "technologies",
    "technology",
}


def company_key(name: str) -> str:
    """Return a lowercase alphanumeric key for a company name.

    - drops anything in parentheses: 'Alexion (AstraZeneca)' -> 'alexion'
    - drops a 'via ...' tail: 'SOTI via recruiting partner' -> 'soti'
    - keeps the part before '|': 'Intelcom | Dragonfly' -> 'intelcom'
    - drops trailing suffix words: 'TD Bank' -> 'td', 'Sun Life Financial' -> 'sunlife'
    - ignores spaces and punctuation: 'Sun Life' and 'Sunlife' match
    """
    text = unicodedata.normalize("NFKD", name)
    text = "".join(c for c in text if not unicodedata.combining(c)).lower()
    text = re.sub(r"\([^)]*\)", " ", text)
    text = re.split(r"\s\|\s|\|", text)[0]
    text = re.split(r"\bvia\b", text)[0]
    text = text.replace("&", " and ")
    words = re.findall(r"[a-z0-9]+", text)
    if words and words[0] == "the" and len(words) > 1:
        words = words[1:]
    while len(words) > 1 and words[-1] in _SUFFIXES:
        words.pop()
    return "".join(words)


def company_keys(name: str) -> set[str]:
    """The main key plus a key for each name in parentheses.

    'Alexion (AstraZeneca)' -> {'alexion', 'astrazeneca'}, so it groups with
    'AstraZeneca (Alexion)'. 'SOTI (via recruiting partner)' -> {'soti'}.
    """
    keys = {company_key(name)}
    for inner in re.findall(r"\(([^)]*)\)", name):
        if inner.strip().lower().startswith("via "):
            continue
        key = company_key(inner)
        if key:
            keys.add(key)
    keys.discard("")
    return keys


def company_groups(names: list[str]) -> dict[str, str]:
    """Map each name to a group id. Names that share any key share a group."""
    parent: dict[str, str] = {}

    def find(k: str) -> str:
        while parent.setdefault(k, k) != k:
            parent[k] = parent[parent[k]]
            k = parent[k]
        return k

    for name in names:
        keys = sorted(company_keys(name))
        for other in keys[1:]:
            a, b = find(keys[0]), find(other)
            if a != b:
                parent[max(a, b)] = min(a, b)
    return {name: find(min(company_keys(name))) for name in names}
