"""Skill-ranking prompts, for the LLM and for the decision model. No IO."""

from __future__ import annotations

from app.config import Settings
from app.decisions.types import ChoiceQuestion
from app.job_ranking.prompts.render import render_prompt
from app.job_ranking.prompts.templates import PromptTemplates
from utils.classifier_linked_entities import SkillPromptEntry

ESSENTIAL, OPTIONAL, DISCARD = "essential", "optional", "discard"

# Sent with every question, so kept short: ``skill_ranker_decision.md`` defines the three once.
DECISION_OPTIONS = {
    ESSENTIAL: "Must have at application.",
    OPTIONAL: "Valuable, not required.",
    DISCARD: "Not relevant to this job.",
}


def _format_labeled_list(potential_skills: list[SkillPromptEntry]) -> str:
    """Format skill menu for the ranker: label, optional description; model returns labels verbatim."""
    lines: list[str] = []
    for i, s in enumerate(potential_skills, 1):
        desc = (s.description or "").strip()
        lines.append(f"{i}. {s.label}")
        if desc:
            lines.append(f"   Description: {desc}")
    return "\n".join(lines)


def format_skill_ranker_skills_text(potential_skills: list[SkillPromptEntry]) -> str:
    """The ``{skills_text}`` slot of ``resources/prompts/skill_ranker.md``."""
    return _format_labeled_list(potential_skills)


def build_skill_ranker_prompt(
    templates: PromptTemplates,
    settings: Settings,
    full_details: str,
    potential_skills: list[SkillPromptEntry],
) -> str:
    """
    Skill ranker prompt from ``resources/prompts/skill_ranker.md``.

    ``potential_skills``: label and optional description (no URIs or scores).
    """
    return render_prompt(
        templates.skill_ranker,
        full_details=full_details,
        skills_text=_format_labeled_list(potential_skills),
        language=settings.language_name,
    )


class SkillRankerPromptBuilder:
    """LLM call 1: the job ad's full details plus the candidate skill menu."""

    def __init__(self, templates: PromptTemplates, settings: Settings):
        self._templates = templates
        self._settings = settings

    def build(self, full_details: str, potential_skills: list[SkillPromptEntry]) -> str:
        return build_skill_ranker_prompt(
            self._templates, self._settings, full_details, potential_skills
        )


class DecisionPromptBuilder:
    """The decision model's input: the job ad once, then one question per candidate skill."""

    def __init__(self, templates: PromptTemplates):
        self._templates = templates

    def context(self, full_details: str) -> str:
        return render_prompt(self._templates.skill_ranker_decision, full_details=full_details)

    def questions(self, skills: list[SkillPromptEntry]) -> list[ChoiceQuestion]:
        return [
            ChoiceQuestion(instructions=self._question(s), options=DECISION_OPTIONS) for s in skills
        ]

    @staticmethod
    def _question(skill: SkillPromptEntry) -> str:
        desc = (skill.description or "").strip()
        text = f'How does the skill "{skill.label}" relate to this job?'
        return f"{text}\nDescription: {desc}" if desc else text
