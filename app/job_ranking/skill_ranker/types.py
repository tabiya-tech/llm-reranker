"""The skill-ranking step's input and result."""

from __future__ import annotations

from pydantic import Field

from app.domain_base import DomainModel
from utils.classifier_linked_entities import (
    EscoSkillCandidate,
    MappedEscoSkills,
    SkillPromptEntry,
)


class SkillRankingInput(DomainModel):
    """What every reranker is given for one job."""

    full_details: str = Field(description="The job ad as one text block.")
    candidates: list[EscoSkillCandidate] = Field(description="Candidate skills, with ESCO ids.")
    skills: list[SkillPromptEntry] = Field(
        description="Parallel to `candidates`: the label and description shown to the model."
    )


class SkillRankerResult(DomainModel):
    """Essential / optional labels and their mapping back to the candidates."""

    essential: list[str] = Field(description="Skill labels ranked essential.")
    optional: list[str] = Field(description="Skill labels ranked optional.")
    mapped: MappedEscoSkills = Field(description="Essential/optional labels mapped to ESCO URIs.")
    raw_response: str = Field(
        description="The model's raw answer: LLM text, or the decision answers as JSON."
    )
