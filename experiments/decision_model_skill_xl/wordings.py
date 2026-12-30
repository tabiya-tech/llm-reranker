"""Decision 2 wordings tried on the 10 practice ads only."""

from app.decisions.types import ChoiceQuestion
from app.job_ranking.skill_ranker.prompt import DecisionPromptBuilder

HEAD = (
    "You are an expert technical recruiter. Below is a job opportunity. For each skill asked about, judge how the skill relates to this specific job. "
    "The skills were proposed by an automatic matcher, so many are wrong or only share a word with the ad.\n"
)
OPTS = {
    "essential": "The ad requires it.",
    "optional": "The ad mentions or clearly implies it, but does not require it.",
    "discard": "The ad does not ask for it.",
}
W = {
    # the llm-reranker branch as it is: skill_ranker_decision.md, with each skill's ESCO description
    "branch": None,
    # as the branch, without the descriptions
    "labels": "labels",
    # judged against what the ad says, with descriptions
    "evidence": HEAD
    + (
        "- essential: the ad states or clearly implies that the person must have or use this skill to do the job.\n"
        "- optional: the ad mentions it as an advantage, or it is a minor part of the work described.\n"
        "- discard: nothing in the ad points to this skill, or a different skill is meant.\n\nOpportunity details:\n"
    ),
    # evidence, with the branch's stricter meaning of essential
    "evidence_strict": HEAD
    + (
        "- essential: the ad says the person must already have this skill, or it is a main duty of the job.\n"
        "- optional: the ad mentions it as an advantage, or it is a smaller part of the work described.\n"
        "- discard: nothing in the ad points to this skill, a different skill is meant, or it is only loosely related.\n\nOpportunity details:\n"
    ),
    # asks for a specific sentence as evidence
    "sentence": HEAD
    + (
        "Keep a skill only if you could point to a sentence in the ad that describes it.\n"
        "- essential: a sentence in the ad requires this skill or makes it a main duty.\n"
        "- optional: a sentence in the ad describes this skill as preferred or as a side duty.\n"
        "- discard: no sentence in the ad describes this skill.\n\nOpportunity details:\n"
    ),
}


def builder(name, templates):
    if name == "branch":
        return DecisionPromptBuilder(templates)

    class B(DecisionPromptBuilder):
        def context(self, d):
            return super().context(d) if name == "labels" else W[name] + d

        def questions(self, skills):
            if name == "labels":
                return super().questions([s.model_copy(update={"description": ""}) for s in skills])
            return [ChoiceQuestion(instructions=self._question(s), options=OPTS) for s in skills]

    return B(templates)
