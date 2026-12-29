"""The skill-ranking step: sort a job's candidate skills into essential, optional or discarded.

:class:`AbstractReranker` prepares the same input whatever does the ranking, so runs that differ
only in ``RERANKER_SKILL_RANKER`` compare like with like. Implementations: ``LLMReranker``
(``llm_step.py``) and ``DecisionReranker`` (``decision_step.py``).
"""

from __future__ import annotations

from abc import ABC, abstractmethod

from app.job_context import JobDescriptionContext
from app.job_ranking.skill_ranker.types import SkillRankerResult, SkillRankingInput
from app.job_ranking.types import NO_PROMPT_LOGGING, PromptLogging
from app.taxonomy.types import TaxonomyContext
from utils.classifier_linked_entities import (
    EscoSkillCandidate,
    full_details_from_context,
    skills_to_prompt_dicts,
)

# Identifies the pass in provider logs, error messages and Langfuse generations.
PURPOSE_SKILL_RANKER = "skill_ranker"


class AbstractReranker(ABC):
    """Ranks one job's candidate skills. Subclasses implement :meth:`_rank`."""

    def __init__(self, taxonomy: TaxonomyContext):
        self._description_by_esco = taxonomy.skill_desc_by_esco or None

    def run(
        self,
        ctx: JobDescriptionContext,
        candidates: list[EscoSkillCandidate],
        *,
        prompt_logging: PromptLogging = NO_PROMPT_LOGGING,
    ) -> SkillRankerResult:
        return self._rank(
            SkillRankingInput(
                full_details=full_details_from_context(ctx),
                candidates=candidates,
                skills=skills_to_prompt_dicts(
                    candidates, description_by_esco=self._description_by_esco
                ),
            ),
            prompt_logging,
        )

    @abstractmethod
    def _rank(self, job: SkillRankingInput, prompt_logging: PromptLogging) -> SkillRankerResult:
        """Label every candidate; those in neither list are discarded."""
