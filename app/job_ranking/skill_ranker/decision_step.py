"""Skill ranking by a decision model: one multiple-choice question per candidate skill."""

from __future__ import annotations

import json
import logging

from app.decisions import DecisionClient
from app.job_ranking.skill_ranker.parser import DecisionAnswerParser
from app.job_ranking.skill_ranker.prompt import DecisionPromptBuilder
from app.job_ranking.skill_ranker.step import PURPOSE_SKILL_RANKER, AbstractReranker
from app.job_ranking.skill_ranker.types import SkillRankerResult, SkillRankingInput
from app.job_ranking.types import PROMPT_LOG_SEPARATOR, PromptLogging
from app.taxonomy.types import TaxonomyContext

logger = logging.getLogger(__name__)


class DecisionReranker(AbstractReranker):
    """Asks a decision model whether each skill is essential, optional or irrelevant."""

    def __init__(
        self,
        client: DecisionClient,
        prompts: DecisionPromptBuilder,
        parser: DecisionAnswerParser,
        taxonomy: TaxonomyContext,
    ):
        super().__init__(taxonomy)
        self._client = client
        self._prompts = prompts
        self._parser = parser

    def _rank(self, job: SkillRankingInput, prompt_logging: PromptLogging) -> SkillRankerResult:
        context = self._prompts.context(job.full_details)
        questions = self._prompts.questions(job.skills)
        if prompt_logging.llm1:
            logger.info("%s", PROMPT_LOG_SEPARATOR)
            logger.info(
                "Decision skill ranker | job=%s | template=resources/prompts/skill_ranker_decision.md"
                " | questions=%s",
                prompt_logging.label,
                len(questions),
            )
            logger.info("Decision shared context (%s chars):\n%s", len(context), context)
            logger.info(
                "Decision questions (JSON):\n%s",
                json.dumps([q.model_dump() for q in questions], ensure_ascii=False, indent=2),
            )
            logger.info("%s", PROMPT_LOG_SEPARATOR)
        answers = self._client.decide(context, questions, purpose=PURPOSE_SKILL_RANKER)
        return self._parser.parse(answers, job.candidates)
