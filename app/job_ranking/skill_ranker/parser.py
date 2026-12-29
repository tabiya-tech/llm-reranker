"""Skill-ranking answers mapped back onto the candidate menu. No IO."""

from __future__ import annotations

import json

from app.decisions.types import ChoiceAnswer
from app.job_ranking.skill_ranker.prompt import DISCARD, ESSENTIAL, OPTIONAL
from app.job_ranking.skill_ranker.types import SkillRankerResult
from utils.classifier_linked_entities import (
    EscoSkillCandidate,
    MappedEscoSkills,
    map_skill_labels_to_esco_uris,
    parse_skill_ranker_json,
)


class SkillRankerResponseParser:
    """LLM call 1: essential / optional label lists, mapped back onto the candidate menu."""

    def parse(self, raw: str, candidates: list[EscoSkillCandidate]) -> SkillRankerResult:
        parsed = parse_skill_ranker_json(raw)
        essential, optional = parsed.essential_skills, parsed.optional_skills
        mapped = map_skill_labels_to_esco_uris(essential, optional, candidates)
        return SkillRankerResult(
            essential=essential, optional=optional, mapped=mapped, raw_response=raw
        )


class DecisionAnswerParser:
    """Decision answers, parallel to the candidates, turned into the two ranked lists.

    Each answer belongs to a known candidate, so no label matching is needed. The LLM is asked
    for optional skills most important first; here both lists are ordered by probability:
    essential by P(essential), optional by P(not discard).
    """

    def parse(
        self, answers: list[ChoiceAnswer], candidates: list[EscoSkillCandidate]
    ) -> SkillRankerResult:
        by_uri: dict[str, tuple[EscoSkillCandidate, ChoiceAnswer]] = {}
        for candidate, answer in zip(candidates, answers, strict=True):
            by_uri.setdefault(candidate.uri, (candidate, answer))
        pairs = list(by_uri.values())
        essential = [
            c
            for c, a in sorted(pairs, key=lambda p: -p[1].probabilities[ESSENTIAL])
            if a.choice == ESSENTIAL
        ]
        optional = [
            c
            for c, a in sorted(pairs, key=lambda p: p[1].probabilities[DISCARD])
            if a.choice == OPTIONAL
        ]
        return SkillRankerResult(
            essential=[c.label for c in essential],
            optional=[c.label for c in optional],
            mapped=MappedEscoSkills(
                essential_uris=[c.uri for c in essential],
                optional_uris=[c.uri for c in optional],
                essential_skills_uuids=[c.esco_uuid or "" for c in essential],
                optional_skills_uuids=[c.esco_uuid or "" for c in optional],
            ),
            raw_response=json.dumps(
                [{"label": c.label, **a.model_dump()} for c, a in pairs], ensure_ascii=False
            ),
        )
