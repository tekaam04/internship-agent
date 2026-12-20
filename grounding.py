"""
grounding.py - keep only the requirements the posting text supports.

    check_requirements(requirements, text) -> (kept, removed)

The model is told to copy requirements from the posting, but it sometimes
lists plausible ones for a role it never opened. This check is plain Python:
a requirement is kept only if most of its content words appear in the text
the model was shown (the fetched posting and any search_documents passages
for that listing). With no text at all, every requirement is removed.

The match is loose on purpose, because requirements are paraphrased:
"Experience with Python" is supported by "experienced in Python and SQL".
Numbers are strict: a GPA, year, or count in a requirement must appear in
the text exactly, since an invented "3.5 GPA" is the costliest kind of error.
"""
from __future__ import annotations
import re

# Share of a requirement's content words that must appear in the text.
MIN_SUPPORT = 0.6

_WORD = re.compile(r"[a-z0-9][a-z0-9+#.]*")
_NUMBER = re.compile(r"\d")
_STOPWORDS = set("""
a an and are as at be by can for from has have in into is it its of on or
our that the their this to with within you your we will must should able
ability strong good solid excellent working knowledge understanding
experience experienced familiarity familiar proficiency proficient skills
skill plus preferred required requirement requirements least one more
etc using use e.g i.e degree related field fields similar candidates
candidate demonstrated
""".split())


def _words(text: str) -> list[str]:
    """_words - lowercase word tokens, with trailing sentence dots removed."""
    return [w.rstrip(".") for w in _WORD.findall(text.lower()) if w.rstrip(".")]


def _content_words(requirement: str) -> list[str]:
    """_content_words - the words of a requirement that carry its meaning."""
    return [w for w in _words(requirement) if w not in _STOPWORDS and (len(w) > 1 or w in "cr")]


def _found(word: str, vocabulary: set[str], prefixes: set[str]) -> bool:
    """_found - whether one requirement word appears in the text.

    Numbers and short words (C++, SQL, ML) must match exactly. Longer words
    match on their first five letters, so "programming" finds "program".
    """
    if _NUMBER.search(word) or len(word) < 5:
        return word in vocabulary
    return word[:5] in prefixes


def is_supported(requirement: str, text: str) -> bool:
    """is_supported - whether the text backs one requirement.

    Parameters:
        requirement (str): One requirement as the model wrote it.
        text (str): The posting text the model was shown.

    Returns:
        bool: True when every number in the requirement appears in the text
        and at least ``MIN_SUPPORT`` of its content words do.
    """
    words = _content_words(requirement)
    if not words or not text:
        return False
    vocabulary = set(_words(text))
    prefixes = {w[:5] for w in vocabulary if len(w) >= 5}
    if any(_NUMBER.search(w) and w not in vocabulary for w in words):
        return False
    found = sum(_found(w, vocabulary, prefixes) for w in words)
    return found / len(words) >= MIN_SUPPORT


def check_requirements(requirements: list[str], text: str | None) -> tuple[list[str], list[str]]:
    """check_requirements - split requirements into supported and unsupported.

    Parameters:
        requirements (list[str]): The model's key_requirements for one role.
        text (str | None): The posting text and passages the model saw for
            that role, or None if it saw none.

    Returns:
        tuple[list[str], list[str]]: (kept, removed), each in the model's order.
    """
    kept, removed = [], []
    for requirement in requirements:
        (kept if text and is_supported(requirement, text) else removed).append(requirement)
    return kept, removed
