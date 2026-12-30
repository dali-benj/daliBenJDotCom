"""The preloaded prompts of the playground and their scripted tool plans (REQ-UI-004, REQ-FN-404).

Each prompt has a fixed plan: rounds of MCP tool calls that answer it without a language model.
The replay capture tool runs the plan against the live MCP server; the transcripts it writes are
what a visitor sees when no LLM is configured (SAD ADR-007). With an LLM, the model chooses its
own calls and the plan is not used.

The first prompt is the cross-sector hero: one turn that uses all three suites (SAD VC-04.1).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .tool_catalog import Suite

# IMT Recommendations audited by the hero prompt; also the default seed set of GET api/graph.
HERO_DOC_IDS: tuple[str, ...] = ("ITU-R M.2012", "ITU-R M.2150", "ITU-T Y.3102", "ITU-T Y.3112", "ITU-T Y.3151")


@dataclass(frozen=True)
class ScriptStep:
    tool: str
    arguments: dict[str, Any]
    heading: str  # section of the scripted answer this call's result goes under


@dataclass(frozen=True)
class HeroPrompt:
    id: str
    title: str
    subtitle: str
    prompt: str
    suites: tuple[Suite, ...]
    is_hero: bool
    plan: tuple[tuple[ScriptStep, ...], ...] = field(repr=False)  # rounds; calls in one round run concurrently

    def public(self, replay_available: bool) -> dict[str, Any]:
        return {
            "id": self.id,
            "title": self.title,
            "subtitle": self.subtitle,
            "prompt": self.prompt,
            "suites": list(self.suites),
            "is_hero": self.is_hero,
            "replay_available": replay_available,
        }


_CROSS_SECTOR = HeroPrompt(
    id="hero-5g-midband",
    title="Where do Kenya and Morocco stand on 5G?",
    subtitle="Their connectivity statistics, the rules for the 3.5 GHz band and the standards behind it",
    prompt=(
        "Compare Kenya and Morocco on internet use, 5G population coverage and active mobile-broadband "
        "subscriptions. Then read the Radio Regulations Article 5 allocation for 3 400-3 600 MHz in Region 1 "
        "with its footnotes, and audit the IMT Recommendations ITU-R M.2012, ITU-R M.2150, ITU-T Y.3102, "
        "ITU-T Y.3112 and ITU-T Y.3151 for superseded references."
    ),
    suites=("A", "B", "C"),
    is_hero=True,
    plan=(
        (
            ScriptStep(
                "compare_countries_connectivity",
                {"countries": ["Kenya", "Morocco"], "indicator_codes": ["IT_NET_USER", "MOB_COV_5G", "ACT_MOB_SB"]},
                "Connectivity: Kenya and Morocco",
            ),
            ScriptStep(
                "lookup_rr_article_allocation",
                {"freq_start_mhz": 3400, "freq_end_mhz": 3600, "region": "1"},
                "Radio Regulations: 3 400-3 600 MHz in Region 1",
            ),
            ScriptStep(
                "detect_standard_conflicts",
                {"doc_ids": list(HERO_DOC_IDS)},
                "Standards audit: superseded references",
            ),
        ),
        (
            ScriptStep(
                "resolve_rr_footnote",
                {"footnote_ids": ["5.430A", "5.431"]},
                "Radio Regulations: 3 400-3 600 MHz in Region 1",
            ),
            ScriptStep(
                "get_conflict_subgraph",
                {"doc_ids": list(HERO_DOC_IDS), "depth": 1},
                "Standards audit: superseded references",
            ),
        ),
    ),
)

_FOOTNOTE = HeroPrompt(
    id="rr-footnote-5430a",
    title="What does footnote 5.430A of the Radio Regulations require?",
    subtitle="The conditions it sets for mobile networks in 3 400 to 3 600 MHz, and how the band differs by world region",
    prompt=(
        "Explain Radio Regulations footnote 5.430A: what it applies to, the conditions it sets, and how the "
        "3 400-3 600 MHz allocation differs between Regions 1, 2 and 3."
    ),
    suites=("B",),
    is_hero=False,
    plan=(
        (
            ScriptStep("explain_clause_with_anchors", {"footnote_id": "5.430A"}, "Footnote 5.430A"),
            ScriptStep(
                "lookup_rr_article_allocation",
                {"freq_start_mhz": 3400, "freq_end_mhz": 3600, "region": "All"},
                "The 3 400-3 600 MHz allocation in the three Regions",
            ),
        ),
    ),
)

_LIAISONS = HeroPrompt(
    id="itu-ietf-liaisons",
    title="What has ITU asked the IETF to act on since 2024?",
    subtitle="Formal messages between ITU-T Study Group 13 and the IETF, and recent ones about 5G",
    prompt=(
        "Which liaison statements between ITU-T Study Group 13 and the IETF since 2024 are marked for action, "
        "and which recent statements concern IMT-2020?"
    ),
    suites=("A",),
    is_hero=False,
    plan=(
        (
            ScriptStep(
                "search_itu_liaison_statements",
                {"study_group": "SG13", "action_required": True, "since_date": "2024-01-01", "limit": 10},
                "ITU-T SG13 statements marked for action since 2024",
            ),
            ScriptStep(
                "search_itu_liaison_statements",
                {"query": "IMT-2020", "since_date": "2024-01-01", "limit": 6},
                "Recent statements on IMT-2020",
            ),
        ),
    ),
)

HERO_PROMPTS: tuple[HeroPrompt, ...] = (_CROSS_SECTOR, _FOOTNOTE, _LIAISONS)


def _normalized(text: str) -> str:
    return " ".join(text.split()).casefold()


def find_hero_prompt(prompt_id: str | None, prompt: str) -> HeroPrompt | None:
    """The preloaded prompt a request refers to, or None for a custom prompt.

    The text must match: a visitor who edits a preloaded prompt asks a new question, and a stored
    answer to the original one would mislead.
    """
    wanted = _normalized(prompt)
    for hero in HERO_PROMPTS:
        if _normalized(hero.prompt) == wanted and prompt_id in (None, hero.id):
            return hero
    return None


def hero_prompt_by_id(prompt_id: str) -> HeroPrompt | None:
    return next((hero for hero in HERO_PROMPTS if hero.id == prompt_id), None)
