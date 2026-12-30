"""Country resolver: name, alpha-2 or alpha-3 in, ISO 3166-1 alpha-3 out (REQ-SC-002).

`resolve_country("South Korea")`, `resolve_country("kr")` and `resolve_country("Korea (Rep. of)")`
all return `Country(iso3="KOR", iso2="KR", name="Korea, Republic of")`.

Matching ignores case, accents and punctuation. It is exact after normalization: a misspelt or
ambiguous name is never guessed. It raises `CountryLookupError`, which carries the close matches
so that the caller can tell the user what to send instead.
"""

from __future__ import annotations

import difflib
import re
import unicodedata
from dataclasses import dataclass
from functools import lru_cache

from .iso3166_data import ISO_3166_1


@dataclass(frozen=True)
class Country:
    iso3: str
    iso2: str
    name: str  # ISO 3166-1 English short name


class CountryLookupError(ValueError):
    """The text names no country, or more than one. `suggestions` holds "Name (ISO3)" strings."""

    def __init__(self, query: str, suggestions: list[str], *, ambiguous: bool) -> None:
        self.query = query
        self.suggestions = suggestions
        self.ambiguous = ambiguous
        problem = "matches more than one country" if ambiguous else "is not a known country name or ISO 3166-1 code"
        super().__init__(f"{query!r} {problem}")


# Spellings that ISO 3166-1 does not list: ITU and UN styles, former names, everyday names.
# Forms such as "Iran (Islamic Republic of)" or "Republic of Korea" need no entry here: they are
# derived from the ISO names (see `_name_keys`).
_ALIASES: dict[str, str] = {
    "Bahamas (Commonwealth of the)": "BHS",
    "Bolivia": "BOL",
    "Britain": "GBR",
    "Brunei": "BRN",
    "Burma": "MMR",
    "Cape Verde": "CPV",
    "Central African Rep.": "CAF",
    "Congo (Dem. Rep.)": "COD",
    "Congo (Rep. of the)": "COG",
    "Congo (Rep.)": "COG",
    "Congo-Brazzaville": "COG",
    "Congo-Kinshasa": "COD",
    "Czech Rep.": "CZE",
    "D.P.R. Korea": "PRK",
    "DPRK": "PRK",
    "DR Congo": "COD",
    "DRC": "COD",
    "Dem. People's Rep. of Korea": "PRK",
    "Dem. Rep. of the Congo": "COD",
    "Democratic Republic of Congo": "COD",
    "Dominican Rep.": "DOM",
    "East Timor": "TLS",
    "Gambia (Republic of The)": "GMB",
    "Great Britain": "GBR",
    "Holy See": "VAT",
    "Hong Kong, China": "HKG",
    "Iran": "IRN",
    "Ivory Coast": "CIV",
    "Korea (Dem. People's Rep. of)": "PRK",
    "Korea (Rep. of)": "KOR",
    "Korea, North": "PRK",
    "Korea, Rep.": "KOR",
    "Korea, South": "KOR",
    "Kyrgyz Republic": "KGZ",
    "Lao P.D.R.": "LAO",
    "Lao PDR": "LAO",
    "Laos": "LAO",
    "Macao, China": "MAC",
    "Macau": "MAC",
    "Macedonia": "MKD",
    "Micronesia": "FSM",
    "Moldova": "MDA",
    "Netherlands (Kingdom of the)": "NLD",
    "North Korea": "PRK",
    "Palestine": "PSE",
    "Rep. of Korea": "KOR",
    "Russia": "RUS",
    "Slovak Republic": "SVK",
    "South Korea": "KOR",
    "Swaziland": "SWZ",
    "Syria": "SYR",
    "Taiwan": "TWN",
    "Tanzania": "TZA",
    "The former Yugoslav Republic of Macedonia": "MKD",
    "Turkey": "TUR",
    "U.A.E.": "ARE",
    "U.K.": "GBR",
    "U.S.": "USA",
    "U.S.A.": "USA",
    "UAE": "ARE",
    "UK": "GBR",
    "United States of America": "USA",
    "Vatican": "VAT",
    "Vatican City": "VAT",
    "Venezuela": "VEN",
    "Vietnam": "VNM",
}

# Names that people use for two different countries. They are refused, with both listed.
_AMBIGUOUS: dict[str, tuple[str, ...]] = {
    "Korea": ("KOR", "PRK"),
    "Virgin Islands": ("VGB", "VIR"),
}

_PUNCTUATION = re.compile(r"[^a-z0-9]+")
_APOSTROPHES = str.maketrans("", "", "'’`")


def normalize_name(text: str, *, drop_apostrophes: bool = True) -> str:
    """Comparison key: no accents, no case, no punctuation, "St" read as "Saint", "&" as "and"."""
    decomposed = unicodedata.normalize("NFKD", text)
    ascii_text = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    lowered = ascii_text.casefold().replace("&", " and ")
    if drop_apostrophes:
        lowered = lowered.translate(_APOSTROPHES)
    words = ["saint" if word == "st" else word for word in _PUNCTUATION.sub(" ", lowered).split()]
    if words[:1] == ["the"]:
        words = words[1:]
    return " ".join(words)


def _name_keys(name: str) -> set[str]:
    """Keys for one spelling: "Cote dIvoire" and "Cote d Ivoire", "Korea, Republic of" and "Republic of Korea"."""
    spellings = [name]
    head, comma, tail = name.partition(", ")
    if comma:
        spellings.append(f"{tail} {head}")
    return {normalize_name(s, drop_apostrophes=drop) for s in spellings for drop in (True, False)}


class _Index:
    def __init__(self) -> None:
        self.by_iso3: dict[str, Country] = {}
        self.by_iso2: dict[str, Country] = {}
        self.by_name: dict[str, set[str]] = {}
        for iso3, iso2, name, common, official in ISO_3166_1:
            country = Country(iso3=iso3, iso2=iso2, name=name)
            self.by_iso3[iso3] = country
            self.by_iso2[iso2] = country
            for spelling in (name, common, official):
                if spelling:
                    for key in _name_keys(spelling):
                        self.by_name.setdefault(key, set()).add(iso3)
        for alias, iso3 in _ALIASES.items():
            for key in _name_keys(alias):
                self.by_name.setdefault(key, set()).add(iso3)
        for alias, codes in _AMBIGUOUS.items():
            self.by_name.setdefault(normalize_name(alias), set()).update(codes)

    def label(self, iso3: str) -> str:
        return f"{self.by_iso3[iso3].name} ({iso3})"


@lru_cache(maxsize=1)
def _index() -> _Index:
    return _Index()


def all_countries() -> tuple[Country, ...]:
    """The 249 ISO 3166-1 entries, ordered by alpha-3 code."""
    return tuple(_index().by_iso3.values())


def country_by_iso3(code: str) -> Country | None:
    return _index().by_iso3.get(code.strip().upper())


def resolve_country(text: str) -> Country:
    """Resolve a country name, alpha-2 code or alpha-3 code. Raises `CountryLookupError` otherwise."""
    index = _index()
    query = text.strip()
    code = query.upper()
    if len(code) == 3 and code in index.by_iso3:
        return index.by_iso3[code]
    if len(code) == 2 and code in index.by_iso2:
        return index.by_iso2[code]

    key = normalize_name(query)
    matches = sorted(index.by_name.get(key, ()))
    if len(matches) == 1:
        return index.by_iso3[matches[0]]
    if len(matches) > 1:
        raise CountryLookupError(query, [index.label(iso3) for iso3 in matches], ambiguous=True)

    close = difflib.get_close_matches(key, list(index.by_name), n=8, cutoff=0.72) if key else []
    suggested: list[str] = []
    for name_key in close:
        for iso3 in sorted(index.by_name[name_key]):
            label = index.label(iso3)
            if label not in suggested:
                suggested.append(label)
    raise CountryLookupError(query, suggested[:5], ambiguous=False)
