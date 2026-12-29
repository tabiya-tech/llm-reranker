"""Skill ranking by an LLM (LLM call 1): one prompt with the whole menu, one JSON reply."""

from __future__ import annotations

import json
import logging

from app.job_ranking.response_schemas import skill_ranker_response_schema
from app.job_ranking.skill_ranker.parser import SkillRankerResponseParser
from app.job_ranking.skill_ranker.prompt import (
    SkillRankerPromptBuilder,
    format_skill_ranker_skills_text,
)
from app.job_ranking.skill_ranker.step import PURPOSE_SKILL_RANKER, AbstractReranker
from app.job_ranking.skill_ranker.types import SkillRankerResult, SkillRankingInput
from app.job_ranking.types import PROMPT_LOG_SEPARATOR, PromptLogging
from app.llm import TracedLlmClient
from app.taxonomy.types import TaxonomyContext
from utils.classifier_linked_entities import SkillPromptEntry

logger = logging.getLogger(__name__)


class LLMReranker(AbstractReranker):
    """Asks the configured LLM for the essential and optional labels."""

    def __init__(
        self,
        llm: TracedLlmClient,
        prompts: SkillRankerPromptBuilder,
        parser: SkillRankerResponseParser,
        taxonomy: TaxonomyContext,
    ):
        super().__init__(taxonomy)
        self._llm = llm
        self._prompts = prompts
        self._parser = parser

    def _rank(self, job: SkillRankingInput, prompt_logging: PromptLogging) -> SkillRankerResult:
        prompt = self._prompts.build(job.full_details, job.skills)
        if prompt_logging.llm1:
            self._log_prompt(prompt_logging.label, job.full_details, job.skills, prompt)
        raw = self._llm.generate_json(
            prompt,
            purpose=PURPOSE_SKILL_RANKER,
            response_schema=skill_ranker_response_schema(s.label for s in job.skills),
        )
        return self._parser.parse(raw, job.candidates)

    @staticmethod
    def _log_prompt(
        label: str, full_details: str, skill_dicts: list[SkillPromptEntry], prompt: str
    ) -> None:
        skills_text = format_skill_ranker_skills_text(skill_dicts)
        logger.info("%s", PROMPT_LOG_SEPARATOR)
        logger.info(
            "LLM1 skill ranker | job=%s | template=resources/prompts/skill_ranker.md | candidates=%s",
            label,
            len(skill_dicts),
        )
        logger.info(
            "LLM1 parameter `full_details` (%s chars):\n%s", len(full_details), full_details
        )
        logger.info(
            "LLM1 parameter `potential_skills` (JSON, %s rows):\n%s",
            len(skill_dicts),
            json.dumps([d.model_dump() for d in skill_dicts], ensure_ascii=False, indent=2),
        )
        logger.info("LLM1 derived `skills_text` (%s chars):\n%s", len(skills_text), skills_text)
        logger.info("LLM1 assembled user prompt (%s chars):\n%s", len(prompt), prompt)
        logger.info("%s", PROMPT_LOG_SEPARATOR)
