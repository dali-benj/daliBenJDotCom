"""Term lookup and deterministic comparison of definitions across documents (REQ-FN-303).

No language model is involved. Definitions with the same verbatim text form one variant. Every other
variant is compared, word by word, with the reference variant (the text most documents use):

* "identical"   the verbatim text is the same;
* "editorial"   word similarity of at least `EDITORIAL_MIN_SIMILARITY`: punctuation, an article,
                word order, a plural or one changed word in a long sentence;
* "substantive" anything less similar: different wording, added sentences, another source.

Similarity is `difflib.SequenceMatcher.ratio()` over the words of both texts, lower-cased, without
surrounding punctuation and without a plural "s". It measures wording, not meaning: one changed
word can change the scope of a definition and still score as editorial, which is why the verbatim
word-level diff is returned with every variant.
"""

from __future__ import annotations

import difflib
import re
import sqlite3
import unicodedata
from dataclasses import dataclass
from typing import Literal

from ..runtime import Runtime

Divergence = Literal["identical", "editorial", "substantive"]
MatchKind = Literal["exact", "partial", "none"]

EDITORIAL_MIN_SIMILARITY = 0.9
SIMILARITY_METHOD = (
    "difflib.SequenceMatcher ratio over the words of both texts (lower-cased, punctuation and plural 's' ignored); "
    f"a variant at or above {EDITORIAL_MIN_SIMILARITY} is editorial, below it substantive. "
    "The measure compares wording, not meaning."
)

_CACHE_KEY = "conflict_mapper.term_index"
_MIN_SUBSTRING_CHARS = 3
_CLOSEST_TERMS = 5
_CLOSE_SPELLING_CUTOFF = 0.75

_TRAILING_ABBREVIATION = re.compile(r"\s*\(([^)]*)\)\s*$")
_SEPARATORS = re.compile(r"[\s\-\u2010-\u2015_/]+")
_EDGE_PUNCTUATION = re.compile(r"^\W+|\W+$")


@dataclass(frozen=True, slots=True)
class Definition:
    """One row of `term_definitions`."""

    term_normalized: str
    term_display: str
    doc_id: str
    clause_ref: str | None
    text: str
    defined_in: str | None
    source_page: str | None

    @property
    def anchor(self) -> str:
        """Citable form: "ITU-T Y.3100 §3.2.6"."""
        return f"{self.doc_id} §{self.clause_ref}" if self.clause_ref else self.doc_id


@dataclass(frozen=True, slots=True)
class DiffOp:
    """One word-level difference: `reference` words were replaced by `variant` words (either may be empty)."""

    op: Literal["replace", "insert", "delete"]
    reference: str
    variant: str


@dataclass(frozen=True, slots=True)
class Variant:
    """Definitions that share one verbatim text, compared with the reference variant."""

    number: int
    text: str
    definitions: tuple[Definition, ...]
    is_reference: bool
    similarity: float
    divergence: Divergence
    diff: tuple[DiffOp, ...]


@dataclass(frozen=True, slots=True)
class TermMatch:
    """Outcome of a term lookup: `term` is set for one match, `candidates` for several, neither for none."""

    kind: MatchKind
    term: str | None = None
    candidates: tuple[str, ...] = ()
    closest: tuple[str, ...] = ()


def loose_key(term: str) -> str:
    """Comparison key that ignores case, hyphens, spacing, a trailing "(abbreviation)" and simple plurals."""
    text = unicodedata.normalize("NFKC", term).casefold().strip()
    text = _TRAILING_ABBREVIATION.sub("", text)
    words = (_EDGE_PUNCTUATION.sub("", word) for word in _SEPARATORS.split(text))
    return " ".join(_singular(word) for word in words if word)


def _singular(word: str) -> str:
    if len(word) > 4 and word.endswith("ies"):
        return word[:-3] + "y"
    if len(word) > 3 and word.endswith("s") and not word.endswith("ss"):
        return word[:-1]
    return word


class TermIndex:
    """All definitions of the corpus in memory, keyed by the normalized term.

    A term is also found by the abbreviation a document prints after it: "quality of experience (QoE)".
    """

    def __init__(self, definitions: list[Definition]) -> None:
        self._by_term: dict[str, list[Definition]] = {}
        for definition in definitions:
            self._by_term.setdefault(definition.term_normalized, []).append(definition)
        self._by_key: dict[str, list[str]] = {}
        for term in sorted(self._by_term):
            self._add_key(loose_key(term), term)
            for definition in self._by_term[term]:
                abbreviation = _TRAILING_ABBREVIATION.search(definition.term_display)
                if abbreviation:
                    self._add_key(loose_key(abbreviation.group(1)), term)

    def _add_key(self, key: str, term: str) -> None:
        terms = self._by_key.setdefault(key, [])
        if key and term not in terms:
            terms.append(term)

    @classmethod
    def load(cls, conn: sqlite3.Connection) -> TermIndex:
        rows = conn.execute(
            "SELECT term_normalized, term_display, doc_id, clause_ref, definition_text, defined_in, source_page"
            " FROM term_definitions ORDER BY doc_id, id"
        )
        return cls(
            [
                Definition(
                    term_normalized=row["term_normalized"],
                    term_display=row["term_display"],
                    doc_id=row["doc_id"],
                    clause_ref=row["clause_ref"],
                    text=row["definition_text"],
                    defined_in=row["defined_in"],
                    source_page=row["source_page"],
                )
                for row in rows
            ]
        )

    def terms(self) -> list[str]:
        return sorted(self._by_term)

    def definitions(self, term: str) -> list[Definition]:
        return self._by_term.get(term, [])

    def lookup(self, query: str) -> TermMatch:
        """Exact term, then the loose key, then substring matches; close spellings are only suggested."""
        stored = " ".join(query.lower().split())
        if stored in self._by_term:
            return TermMatch("exact", term=stored)
        key = loose_key(query)
        same_key = self._by_key.get(key, [])
        if len(same_key) == 1:
            return TermMatch("exact", term=same_key[0])
        candidates = tuple(same_key) or self._substring_matches(key)
        if len(candidates) == 1:
            return TermMatch("partial", term=candidates[0], candidates=candidates)
        if candidates:
            return TermMatch("partial", candidates=candidates)
        close = difflib.get_close_matches(key, list(self._by_key), n=_CLOSEST_TERMS, cutoff=_CLOSE_SPELLING_CUTOFF)
        return TermMatch("none", closest=tuple(term for k in close for term in self._by_key[k]))

    def _substring_matches(self, key: str) -> tuple[str, ...]:
        if len(key) < _MIN_SUBSTRING_CHARS:
            return ()
        padded = f" {key} "
        return tuple(
            term
            for stored_key, terms in self._by_key.items()
            if key in stored_key or f" {stored_key} " in padded
            for term in terms
        )


def term_index(runtime: Runtime) -> TermIndex:
    """The term index of this process, loaded on first use and kept in `runtime.cache`."""
    index = runtime.cache.get(_CACHE_KEY)
    if index is None:
        index = TermIndex.load(runtime.corpus)
        runtime.cache[_CACHE_KEY] = index
    return index


# ---- comparison --------------------------------------------------------------------------


def compare(definitions: list[Definition]) -> list[Variant]:
    """Group definitions by verbatim text and compare each group with the reference group.

    The reference is the text used by the most documents; a tie goes to the group that holds the
    lowest document id. It comes first, the other variants follow from least to most similar.
    """
    groups: dict[str, list[Definition]] = {}
    for definition in sorted(definitions, key=lambda d: (d.doc_id, d.clause_ref or "")):
        groups.setdefault(definition.text, []).append(definition)
    ranked = sorted(groups.items(), key=lambda item: (-len(item[1]), item[1][0].doc_id))
    reference_text = ranked[0][0]
    compared = [(text, members, *_compare_texts(reference_text, text)) for text, members in ranked[1:]]
    compared.sort(key=lambda item: (item[2], item[1][0].doc_id))

    variants = [Variant(1, reference_text, tuple(ranked[0][1]), True, 1.0, "identical", ())]
    for number, (text, members, similarity, diff) in enumerate(compared, start=2):
        divergence: Divergence = "editorial" if similarity >= EDITORIAL_MIN_SIMILARITY else "substantive"
        variants.append(Variant(number, text, tuple(members), False, similarity, divergence, diff))
    return variants


def overall_divergence(variants: list[Variant]) -> Divergence:
    """The strongest divergence found among the variants."""
    found = {variant.divergence for variant in variants}
    if "substantive" in found:
        return "substantive"
    return "editorial" if "editorial" in found else "identical"


def _compare_texts(reference: str, variant: str) -> tuple[float, tuple[DiffOp, ...]]:
    """Word similarity (0..1, 3 decimals) and the verbatim word edits that turn `reference` into `variant`."""
    reference_words, variant_words = reference.split(), variant.split()
    similarity = difflib.SequenceMatcher(
        None, [_word_key(w) for w in reference_words], [_word_key(w) for w in variant_words], autojunk=False
    ).ratio()
    verbatim = difflib.SequenceMatcher(None, reference_words, variant_words, autojunk=False)
    diff = tuple(
        DiffOp(op, " ".join(reference_words[i1:i2]), " ".join(variant_words[j1:j2]))
        for op, i1, i2, j1, j2 in verbatim.get_opcodes()
        if op != "equal"
    )
    return round(similarity, 3), diff


def _word_key(word: str) -> str:
    """Lower-cased singular word without surrounding punctuation; a punctuation-only token is kept as is."""
    return _singular(_EDGE_PUNCTUATION.sub("", word).lower()) or word
