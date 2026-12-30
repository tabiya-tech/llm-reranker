"""Job attributes (LLM 2) as multiple-choice questions: one per attribute, one yes/no per ONET activity, one yes/no per
extra field a deployment sets (RERANKER_LLM2_EXTRA_FIELDS). No summary, reasoning or confidence: those stay empty.
Drop-in for the repo's JobAttributesStep; works with any DecisionClient. No API calls of its own."""

import json

from app.decisions.types import ChoiceQuestion
from app.job_ranking.job_attributes.prompt import (
    build_occupation_block,
    build_occupation_prompt_enrichment,
    llm2_opening_line_from_context,
    resolve_llm2_single_county_user_fields,
)
from app.job_ranking.job_attributes.types import AttributeEstimate, JobAttributesResult
from app.job_ranking.prompts.job_listing import (
    build_job_attributes_jd_text,
    build_job_attributes_metadata_block,
)
from app.job_ranking.types import NO_PROMPT_LOGGING

PURPOSE = "job_attributes"
MIN_WA, MAX_WA = 3, 10  # the prompt's "3 to 10"

# The rules of resources/prompts/job_attributes.md that bear on these questions; the same for every wording
HEAD = (
    "You are an expert labor market analyst specializing in the economy and job characteristics of {country}. Judge the job below "
    "from the occupation, the ad and what is typical for such jobs in {country}.\n"
    "- Earnings: base estimates on formal sector data when available; major urban centers typically pay more than rural areas.\n"
    "- Physical demand: assess physical requirements and occupational safety risks.\n"
    "- Social interaction: whether the work is primarily solitary, with coworkers, or with customers.\n"
    "- Career growth: assess learning opportunities and advancement potential.\n\n"
)
GUIDE = {  # used by the "guided" wording
    "earnings_per_month": "Roughly how much does this job pay per month? Pick the closest amount (Kenyan shillings).",
    "physical_demand": "How physically demanding or risky is the daily work?",
    "social_interaction": "Who does the person mainly deal with while doing the work?",
    "career_growth": "How much chance does this job give to learn skills and move ahead?",
}
SPELLED = {  # "spelled": says what the level labels leave open
    "earnings_per_month": "What would this job pay per month? The levels are amounts in Kenyan shillings: pick the closest one, and the highest one for any job that pays more than that.",
    "physical_demand": "How physically demanding or risky is the daily work, compared with all other jobs?",
    "social_interaction": "Who does the person deal with most while doing the work? Customers/clients includes patients, guests, students and the public.",
    "career_growth": "Compared with all other jobs, including low-skill ones, how much chance does this job give to learn skills and move on to something better?",
}
ATTR = {
    "spelled": lambda a: SPELLED.get(a.name, f"{a.label}: which level fits this job best?"),
    "plain": lambda a: f"{a.label}: which level fits this job best?",
    "guided": lambda a: GUIDE.get(a.name, f"{a.label}: which level fits this job best?"),
}
YN = {
    "top": (
        lambda w: (
            f"Is this one of the 3 to 10 work activities that best describe the day-to-day tasks of this role? {w.wa_element_name_simplified} ({w.wa_element_name})"
        ),
        {
            "yes": "Among the activities most central to the role.",
            "no": "Not among the most central activities.",
        },
    ),
    "main": (
        lambda w: (
            f"Is this a main part of the day-to-day work? {w.wa_element_name_simplified} ({w.wa_element_name})"
        ),
        {
            "yes": "The person does this regularly as a main part of the job.",
            "no": "Minor, occasional or not part of the job.",
        },
    ),
}


def pick_activities(p_yes, cut):
    """{activity id: P(yes)} -> ids at or above the cut-off, most likely first, never fewer than 3 or more than 10."""
    order = sorted(p_yes, key=lambda k: -p_yes[k])
    n = sum(p_yes[k] >= cut for k in order)
    return order[: min(MAX_WA, max(MIN_WA, n))]


class DecisionJobAttributes:
    def __init__(self, client, step, attr="plain", activity="top", cut=0.5):
        """``step``: the repo's own JobAttributesStep, for its schema, activity list, settings and taxonomy."""
        self.client, self.attr, self.activity, self.cut = client, attr, activity, cut
        self.schema, self.onet, self.extra = (
            step._prompts.schema,
            step._prompts.onet,
            step._prompts.extra_fields,
        )
        self.settings, self.tx = step._settings, step._taxonomy

    def context(self, ctx, doc):
        tx = self.tx
        occ = build_occupation_prompt_enrichment(
            doc,
            self.settings,
            fallback_listing_title=(ctx.title or "").strip() or "Unknown role",
            occupations_bridge=tx.occ_bridge,
            occupations_all_ids=tx.occ_all_ids,
            label_by_esco=tx.occ_label_by_esco,
            description_by_esco=tx.occ_desc_by_esco,
        )
        f = resolve_llm2_single_county_user_fields(occ, None)
        return (
            HEAD.format(country=self.settings.country_name)
            + llm2_opening_line_from_context(ctx, settings=self.settings).replace(
                "Estimate job attributes for the following", "The"
            )
            + "\n\n"
            + build_occupation_block(occ.occupation_label, **f)
            + "\n\n**Job listing:**\n"
            + build_job_attributes_jd_text(ctx)
            + "\n\n**Additional listing metadata (may be incomplete):**\n"
            + build_job_attributes_metadata_block(ctx)
        )

    def questions(self):
        ask, opts = YN[self.activity]
        return (
            [
                ChoiceQuestion(
                    instructions=ATTR[self.attr](a), options={x.id: x.label for x in a.levels}
                )
                for a in self.schema.attributes
            ]
            + [ChoiceQuestion(instructions=ask(w), options=opts) for w in self.onet]
            + [
                ChoiceQuestion(
                    instructions=f"Answer yes or no: {e.instructions}",
                    options={
                        "yes": "Yes, this is true of the job ad.",
                        "no": "No, or the ad does not say.",
                    },
                )
                for e in self.extra
            ]
        )

    def run(self, ctx, doc, *, prompt_logging=NO_PROMPT_LOGGING):
        a = self.client.decide(self.context(ctx, doc), self.questions(), purpose=PURPOSE)
        n, m = len(self.schema.attributes), len(self.onet)
        p_yes = {
            w.wa_element_id: x.probabilities["yes"]
            for w, x in zip(self.onet, a[n : n + m], strict=False)
        }
        lv = {s.name: x.choice for s, x in zip(self.schema.attributes, a, strict=False)}
        return JobAttributesResult(
            attribute_estimates=tuple(
                AttributeEstimate(
                    attribute_name=k, selected_level_id=v, confidence="", reasoning=""
                )
                for k, v in lv.items()
            ),
            summary="",
            attributes={
                **lv,
                **{e.name: x.choice == "yes" for e, x in zip(self.extra, a[n + m :], strict=False)},
            },
            work_activity_ids=tuple(pick_activities(p_yes, self.cut)),
            raw_response=json.dumps(
                {
                    "attributes": {
                        s.name: x.probabilities
                        for s, x in zip(self.schema.attributes, a, strict=False)
                    },
                    "p_yes": p_yes,
                }
            ),
        )
