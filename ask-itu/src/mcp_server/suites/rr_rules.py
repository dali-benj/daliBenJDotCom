"""Rule book for reading Article 5 footnotes: one regular expression per phrasing (REQ-FN-204).

Each rule recognises one way the Radio Regulations word an allocation, an identification, a
condition or a restriction. A match becomes a `Fact`:

* `fields`: the named groups of the expression, which are verbatim pieces of the footnote, plus
  values converted from them (numbers, lists, the band);
* `plain`: one sentence filled from a fixed template with those pieces;
* `roles`: which stretch of the match names radio services, and in what capacity.

Adding a phrasing means adding one rule here. Wording that no rule matches is reported by
`rr_explain` as unparsed. It is never interpreted.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

from .rr_corpus import PROVISION_NUMBER

# Clause types a footnote can have besides its printed lead-in, in order of precedence.
IMT_IDENTIFICATION = "IMT identification"
ALLOCATION_STATEMENT = "Allocation statement"
TECHNICAL_CONDITION = "Technical condition / coordination"
USE_RESTRICTION = "Use restriction"
CLAUSE_TYPES = (IMT_IDENTIFICATION, ALLOCATION_STATEMENT, TECHNICAL_CONDITION, USE_RESTRICTION)

CLAUSE_TYPE_BY_KIND = {
    "imt_identification": IMT_IDENTIFICATION,
    "allocation": ALLOCATION_STATEMENT,
    "agreement": TECHNICAL_CONDITION,
    "coordination_provisions": TECHNICAL_CONDITION,
    "pfd_limit": TECHNICAL_CONDITION,
    "limit_exception": TECHNICAL_CONDITION,
    "verification_procedure": TECHNICAL_CONDITION,
    "verification_on_disagreement": TECHNICAL_CONDITION,
    "conditions_by_reference": TECHNICAL_CONDITION,
    "non_interference": USE_RESTRICTION,
    "no_protection_claim": USE_RESTRICTION,
    "protection_ceiling": USE_RESTRICTION,
    "service_exclusion": USE_RESTRICTION,
    "protection_duty": USE_RESTRICTION,
    "deadline": USE_RESTRICTION,
    "coordination_exemption": USE_RESTRICTION,
    "conditional_operation": USE_RESTRICTION,
    "interference_elimination": USE_RESTRICTION,
    "direction_limit": USE_RESTRICTION,
}

# Fact kinds that say what the clause does (reported under binding_scope). The others are conditions.
SCOPE_KINDS = frozenset(
    {
        "allocation",
        "allocation_reference",
        "imt_identification",
        "identification_effect",
        "assignment_context",
    }
)

# Radio services defined in Article 1 of the Radio Regulations, as the footnotes spell them.
_SERVICE_NAMES = (
    "aeronautical mobile", "aeronautical mobile-satellite", "aeronautical radionavigation",
    "aeronautical radionavigation-satellite", "amateur", "amateur-satellite", "broadcasting",
    "broadcasting-satellite", "Earth exploration-satellite", "fixed", "fixed-satellite", "inter-satellite",
    "land mobile", "land mobile-satellite", "maritime mobile", "maritime mobile-satellite",
    "maritime radionavigation", "maritime radionavigation-satellite", "meteorological aids",
    "meteorological-satellite", "mobile", "mobile-satellite", "radio astronomy", "radiodetermination",
    "radiodetermination-satellite", "radiolocation", "radiolocation-satellite", "radionavigation",
    "radionavigation-satellite", "space operation", "space research", "standard frequency and time signal",
)  # fmt: skip

_NUMBER = r"\d{1,3}(?: \d{3})*(?:\.\d+)?"
_RANGE = rf"{_NUMBER}-{_NUMBER} [kMG]Hz"
_BAND = rf"(?:frequency )?band {_RANGE}"
_PROV = PROVISION_NUMBER
_PROV_LIST = rf"{_PROV}(?:(?:, | and ){_PROV})*"
_NAMES = "|".join(re.escape(name) for name in sorted(_SERVICE_NAMES, key=len, reverse=True))
_ITEM = rf"(?:mobile, except aeronautical mobile,|{_NAMES})"
_ITEMS = rf"{_ITEM}(?:(?:, | and ){_ITEM})*"
_DIRECTION = r"space-to-Earth|Earth-to-space"
_SVC = rf"{_ITEMS} services?(?: \((?:{_DIRECTION})\))?"
_CATEGORY = r"primary|secondary"

REGIONS = r"Regions? [123](?: and [123])?"
SERVICE_MENTION = re.compile(rf"\b(?P<names>{_ITEMS}) services?\b(?: \((?P<direction>{_DIRECTION})\))?")
RANGE_MENTION = re.compile(
    rf"(?<![\d.])(?P<low>{_NUMBER})-(?P<high>{_NUMBER}) (?P<unit>[kMG]Hz)(?: \(?in (?P<regions>{REGIONS})(?: only)?\)?)?"
)
CITATIONS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("provision", re.compile(rf"Nos?\. (?P<ids>{_PROV_LIST})")),
    ("article", re.compile(r"Articles? (?P<ids>\d+[A-Z]?)\b")),
    ("table", re.compile(r"Table (?P<ids>\d+-\d+)(?: of the Radio Regulations(?: \(Edition of (?P<edition>\d{4})\))?)?")),
    ("resolution", re.compile(r"Resolution (?P<ids>\d+ \([^)]+\))")),
)  # fmt: skip


def service_names(names: str) -> list[str]:
    """ "fixed and mobile" -> ["fixed", "mobile"]. The qualified mobile service keeps its qualifier."""
    return [item.rstrip(",") for item in re.findall(_ITEM, names)]


def provision_numbers(text: str) -> list[str]:
    return re.findall(_PROV, text)


@dataclass(frozen=True)
class Role:
    """A stretch of text whose service mentions play one role in a fact."""

    start: int
    end: int
    role: str
    category: str | None = None


@dataclass(frozen=True)
class Fact:
    kind: str
    start: int
    end: int
    fields: dict[str, Any]
    plain: str
    roles: tuple[Role, ...] = ()


Builder = Callable[[re.Match[str]], Fact]
RULES: list[tuple[re.Pattern[str], Builder]] = []


def _rule(*patterns: str) -> Callable[[Builder], Builder]:
    def register(builder: Builder) -> Builder:
        RULES.extend((re.compile(pattern), builder) for pattern in patterns)
        return builder

    return register


def _fact(m: re.Match[str], kind: str, plain: str, roles: Sequence[Role] = (), **derived: Any) -> Fact:
    """Fields are the named groups that took part in the match, then the derived values."""
    fields = {name: value for name, value in {**m.groupdict(), **derived}.items() if value is not None}
    return Fact(kind, m.start(), m.end(), fields, plain, tuple(roles))


def _role(m: re.Match[str], group: str | int, role: str, category: str | None = None) -> tuple[Role, ...]:
    """Role of the services named inside one group of the match (group 0 is the whole match)."""
    return (Role(m.start(group), m.end(group), role, category),) if m.group(group) is not None else ()


def _band(m: re.Match[str]) -> str | None:
    found = RANGE_MENTION.search(m.group())
    return f"{found['low']}-{found['high']} {found['unit']}" if found else None


def _number(text: str) -> int | float:
    value = float(text.replace("−", "-"))
    return int(value) if value.is_integer() else value


def _optional(prefix: str, value: str | None, suffix: str = "") -> str:
    return f"{prefix}{value}{suffix}" if value else ""


def _sentence_case(text: str) -> str:
    return text[:1].upper() + text[1:]


# --------------------------------------------------------------------------------------
# Allocations and identifications
# --------------------------------------------------------------------------------------


@_rule(
    rf"the {_BAND} is (?P<also>also )?allocated to the (?P<services>{_SVC}) on a (?P<category>{_CATEGORY}) basis",
    rf"in the {_BAND},? the (?P<services>{_SVC}) is allocated on a (?P<category>{_CATEGORY}) basis",
)
def _allocation(m: re.Match[str]) -> Fact:
    band, also = _band(m), m.groupdict().get("also") is not None
    plain = f"The band {band} is {'also ' if also else ''}allocated to the {m['services']} on a {m['category']} basis."
    return _fact(m, "allocation", plain, _role(m, 0, "allocated", m["category"]), band=band, also=also)


@_rule(
    rf"[Tt]he (?P<refers_to>allocation|use) of the {_BAND} (?:to|by) the (?P<services>{_SVC})"
    rf"(?: on a (?P<category>{_CATEGORY}) basis)?(?: is on a (?P<stated_category>{_CATEGORY}) basis)?"
)
def _allocation_reference(m: re.Match[str]) -> Fact:
    band = _band(m)
    if m["stated_category"]:
        plain = (
            f"The allocation of the band {band} to the {m['services']} is on a {m['stated_category']} basis."
        )
        return _fact(
            m, "allocation_reference", plain, _role(m, 0, "allocated", m["stated_category"]), band=band
        )
    link = "to" if m["refers_to"] == "allocation" else "by"
    subject = f"the {m['refers_to']} of the band {band} {link} the {m['services']}"
    plain = f"Concerns {subject}{_optional(' on a ', m['category'], ' basis')}."
    return _fact(
        m, "allocation_reference", plain, _role(m, 0, "allocation_referenced", m["category"]), band=band
    )


@_rule(
    rf"(?:(?:[Tt]his frequency band|the {_BAND}|the use of the {_BAND}|the use of the (?P<services>{_SVC}) in the {_BAND}) |and )"
    r"is identified for (?:(?P<qualifier>[a-z ]+?) )?(?P<identified_for>International Mobile Telecommunications \(IMT\))"
)
def _imt_identification(m: re.Match[str]) -> Fact:
    band = _band(m)
    subject = f"The use of the {m['services']} in the band" if m["services"] else "The band"
    target = f"{_optional('', m['qualifier'], ' ')}{m['identified_for']}"
    plain = f"{subject}{_optional(' ', band)} is identified for {target}."
    return _fact(m, "imt_identification", plain, _role(m, "services", "identified_for_imt"), band=band)


@_rule(
    r"This identification does not preclude the use of (?:this|the) frequency band by any application of the"
    r" services to which it is allocated and does not establish priority in the Radio Regulations"
)
def _identification_effect(m: re.Match[str]) -> Fact:
    plain = (
        "The identification does not preclude use of the band by any application of the services to which it is"
        " allocated, and it does not establish priority in the Radio Regulations."
    )
    return _fact(m, "identification_effect", plain, precludes_other_use=False, establishes_priority=False)


@_rule(
    rf"In making assignments to stations of other services to which the bands?:? ({_RANGE}.*?) (?:is|are) allocated"
)
def _assignment_context(m: re.Match[str]) -> Fact:
    count = len(RANGE_MENTION.findall(m[1]))
    plain = f"Applies when assignments are made to stations of other services to which the {count} listed bands are allocated."
    return _fact(
        m,
        "assignment_context",
        plain,
        applies_to="assignments to stations of other services",
        bands_listed=count,
    )


# --------------------------------------------------------------------------------------
# Agreement, coordination and the power flux-density limit
# --------------------------------------------------------------------------------------


@_rule(
    rf"(?:is |, )subject to agreement obtained under No\. (?P<provision>{_PROV})"
    r"(?: with (?P<with_whom>other administrations))?(?: (?P<condition>if [^.]+))?"
)
def _agreement_condition(m: re.Match[str]) -> Fact:
    whom, condition = _optional(" with ", m["with_whom"]), _optional(" ", m["condition"])
    return _fact(
        m, "agreement", f"Agreement obtained under No. {m['provision']}{whom} is required{condition}."
    )


@_rule(
    r"Before (?P<applies_before>an administration brings into use an? [^,.]*?),? it shall seek agreement under"
    rf" No\. (?P<provision>{_PROV}) with (?P<with_whom>neighbouring countries|other administrations)"
    rf"(?: to (?P<purpose>protect the (?P<protected>{_SVC})))?"
)
def _agreement_before_use(m: re.Match[str]) -> Fact:
    plain = (
        f"Before {m['applies_before']}, it must seek agreement under No. {m['provision']} with {m['with_whom']}"
        f"{_optional(' to ', m['purpose'])}."
    )
    return _fact(m, "agreement", plain, _role(m, "protected", "protected"))


@_rule(
    r"(?:and )?(?P<applies_to>[Aa]dministrations wishing to implement IMT) shall obtain the agreement of"
    r" (?P<with_whom>neighbouring countries) to"
    rf" (?P<purpose>(?:protect operations within|ensure the protection of) the (?P<protected>{_SVC}))"
)
def _agreement_of_neighbours(m: re.Match[str]) -> Fact:
    plain = (
        f"{_sentence_case(m['applies_to'])} must obtain the agreement of {m['with_whom']} to {m['purpose']}."
    )
    return _fact(m, "agreement", plain, _role(m, "protected", "protected"))


@_rule(
    rf"(?:At the stage of coordination t|T)he provisions of Nos\. (?P<provisions>{_PROV_LIST})"
    r" (?:shall )?also apply(?: in the coordination phase)?"
)
def _coordination_provisions(m: re.Match[str]) -> Fact:
    plain = f"Nos. {m['provisions']} also apply at the coordination stage."
    return _fact(m, "coordination_provisions", plain, provisions=provision_numbers(m["provisions"]))


@_rule(
    r"Before (?P<applies_before>an administration(?: in Region [123])? brings into use an? [^,.]*?)"
    rf"(?:, for the protection of (?P<protects>stations in the {_SVC}))?,? it shall"
    rf" (?:seek agreement under No\. {_PROV} with other administrations and )?ensure that the"
    r" (?:power flux-density \(pfd\)|pfd) produced at (?P<height_above_ground_m>\d+(?:\.\d+)?) m above ground"
    r" does not exceed (?P<limit_value>[−-]\d+(?:\.\d+)?) (?P<limit_unit>dB\(W/\(m² · (?P<reference_bandwidth>\d+ [kM]Hz)\)\))"
    r" for more than (?P<max_percent_of_time>\d+(?:\.\d+)?)% of (?:the )?time"
    r" (?P<location>at the border of the territory of any other administration)"
)
def _pfd_limit(m: re.Match[str]) -> Fact:
    plain = (
        f"Before {m['applies_before']}, it must ensure that the power flux-density produced at"
        f" {m['height_above_ground_m']} m above ground does not exceed {m['limit_value']} {m['limit_unit']} for more"
        f" than {m['max_percent_of_time']}% of the time {m['location']}"
        f"{_optional(', for the protection of ', m['protects'])}."
    )
    roles = (*_role(m, "applies_before", "constrained"), *_role(m, "protects", "protected"))
    numbers = {
        name: _number(m[name]) for name in ("height_above_ground_m", "limit_value", "max_percent_of_time")
    }
    return _fact(m, "pfd_limit", plain, roles, **numbers)


@_rule(
    r"This limit may be exceeded (?P<where>on the territory of any country whose administration has so agreed)"
)
def _limit_exception(m: re.Match[str]) -> Fact:
    return _fact(m, "limit_exception", f"The limit may be exceeded {m['where']}.")


@_rule(
    r"In order to ensure that the pfd limit at the border of the territory of any other administration is met, the"
    r" calculations and verification shall be made, taking into account all relevant information, with the"
    r" (?P<by>mutual agreement of both administrations) \((?P<parties>[^)]+)\),?(?: and)? with the assistance of"
    r" the Bureau (?P<bureau_assistance>if so requested)"
)
def _verification_procedure(m: re.Match[str]) -> Fact:
    plain = (
        f"The calculations and verification of the pfd limit are made with the {m['by']} ({m['parties']}), with the"
        f" assistance of the Bureau {m['bureau_assistance']}."
    )
    return _fact(m, "verification_procedure", plain)


@_rule(
    r"In case of disagreement, (?:the )?calculation and verification of the pfd shall be made by (?P<by>the Bureau),"
    r" taking into account the information referred to above"
)
def _verification_on_disagreement(m: re.Match[str]) -> Fact:
    plain = f"In case of disagreement, the calculation and verification of the pfd are made by {m['by']}."
    return _fact(m, "verification_on_disagreement", plain)


@_rule(rf"The conditions of No\. (?P<provision>{_PROV}) shall apply")
def _conditions_by_reference(m: re.Match[str]) -> Fact:
    return _fact(m, "conditions_by_reference", f"The conditions of No. {m['provision']} apply.")


@_rule(
    r"(?:The use of this frequency band|Such use) shall be in accordance with Resolution (?P<resolution>\d+ \([^)]+\))"
)
def _resolution_compliance(m: re.Match[str]) -> Fact:
    plain = f"Use of the band must be in accordance with Resolution {m['resolution']}."
    return _fact(m, "resolution_compliance", plain)


# --------------------------------------------------------------------------------------
# Protection and use restrictions
# --------------------------------------------------------------------------------------


@_rule(
    rf"(?P<subject>(?:Stations in|The use of the {_BAND} by IMT stations in) the {_SVC}"
    rf"(?: operating in the {_BAND}(?: in Region [123])?)?) shall not cause harmful interference to, or claim"
    rf" protection from, (?P<protected>(?:stations|systems) (?:operating )?in the {_SVC})"
)
def _non_interference(m: re.Match[str]) -> Fact:
    plain = f"{m['subject']} must not cause harmful interference to, and cannot claim protection from, {m['protected']}."
    roles = (*_role(m, "subject", "constrained"), *_role(m, "protected", "protected"))
    return _fact(
        m, "non_interference", plain, roles, must_not=["cause harmful interference", "claim protection"]
    )


@_rule(
    rf"(?P<subject>[A-Z][^.]*?) shall not claim protection for (?P<for_services>their {_SVC}) from the (?P<protected>{_SVC})"
)
def _no_protection_claim(m: re.Match[str]) -> Fact:
    plain = f"{m['subject']} cannot claim protection for {m['for_services']} from the {m['protected']}."
    roles = (*_role(m, "for_services", "constrained"), *_role(m, "protected", "protected"))
    return _fact(m, "no_protection_claim", plain, roles)


@_rule(
    rf"(?P<subject>Stations (?:of|in) the {_SVC}(?:, including IMT systems,)?(?: operating)? in the {_BAND}) shall not"
    r" claim more protection from (?P<protection_from>space stations) than that provided in"
    r" (?P<reference>Table (?P<table>\d+-\d+) of the Radio Regulations(?: \(Edition of (?P<table_edition>\d{4})\))?)"
)
def _protection_ceiling(m: re.Match[str]) -> Fact:
    plain = f"{m['subject']} cannot claim more protection from {m['protection_from']} than {m['reference']} provides."
    return _fact(m, "protection_ceiling", plain, _role(m, "subject", "constrained"))


@_rule(rf"in the {_BAND},? the (?P<services>{_SVC}) is excluded")
def _service_exclusion(m: re.Match[str]) -> Fact:
    band = _band(m)
    plain = f"In the band {band}, the {m['services']} is excluded."
    return _fact(m, "service_exclusion", plain, _role(m, "services", "excluded"), band=band)


@_rule(
    r"(?P<addressee>administrations) (?P<modality>are urged to|shall) (?P<action>take all practicable steps to protect"
    rf" the (?P<protected>{_SVC})(?: from harmful interference)?)"
)
def _protection_duty(m: re.Match[str]) -> Fact:
    verb = "must" if m["modality"] == "shall" else m["modality"]
    plain = f"{_sentence_case(m['addressee'])} {verb} {m['action']}."
    return _fact(m, "protection_duty", plain, _role(m, "protected", "protected"))


@_rule(
    r"(?P<addressee>all administrations operating [a-z]+ systems in this band) (?P<modality>are urged to)"
    r" (?P<action>cease operations) by (?P<by_year>\d{4})"
)
def _deadline(m: re.Match[str]) -> Fact:
    plain = f"{_sentence_case(m['addressee'])} {m['modality']} {m['action']} by {m['by_year']}."
    return _fact(m, "deadline", plain, by_year=int(m["by_year"]))


@_rule(rf"coordination requirements shall not be imposed on the (?P<protected>{_SVC})")
def _coordination_exemption(m: re.Match[str]) -> Fact:
    plain = f"Coordination requirements must not be imposed on the {m['protected']}."
    return _fact(m, "coordination_exemption", plain, _role(m, "protected", "protected"))


@_rule(
    rf"In the bands ({_RANGE}.*?), the (?P<services>{_SVC}) (?P<modality>may) operate subject to"
    r" (?P<condition>not causing harmful interference to other services operating in accordance with the Table)"
)
def _conditional_operation(m: re.Match[str]) -> Fact:
    count = len(RANGE_MENTION.findall(m[1]))
    plain = f"In the {count} listed bands, the {m['services']} may operate subject to {m['condition']}."
    return _fact(m, "conditional_operation", plain, _role(m, "services", "permitted"), bands_listed=count)


@_rule(
    r"(?P<addressee>Administrations authorizing such use) shall ensure that any harmful interference caused by"
    rf" emissions from (?P<source>a station in the {_SVC}) is immediately eliminated in accordance with the"
    rf" provisions of No\. (?P<provision>{_PROV})"
)
def _interference_elimination(m: re.Match[str]) -> Fact:
    plain = (
        f"{m['addressee']} must ensure that any harmful interference caused by emissions from {m['source']} is"
        f" immediately eliminated, in accordance with No. {m['provision']}."
    )
    return _fact(m, "interference_elimination", plain, _role(m, "source", "constrained"))


@_rule(
    rf"The use of the bands (?P<bands>{_RANGE}(?:(?:, | and ){_RANGE})*) by the (?P<services>{_SVC}) is limited to the"
    rf" (?P<direction>{_DIRECTION}) direction"
)
def _direction_limit(m: re.Match[str]) -> Fact:
    plain = (
        f"Use of the bands {m['bands']} by the {m['services']} is limited to the {m['direction']} direction."
    )
    return _fact(m, "direction_limit", plain, _role(m, "services", "constrained"))
