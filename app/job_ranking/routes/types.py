from __future__ import annotations

from datetime import datetime
from typing import Any, Union

from pydantic import BaseModel, ConfigDict, Field, field_serializer, model_validator

from app.domain_base import DomainModel
from app.job_ranking.types import HealthStatus, JobResult, Llm3Outcome

JsonValue = Union[str, int, float, bool, None, dict[str, "JsonValue"], list["JsonValue"]]


def normalize_mongo_extended_json(obj: JsonValue) -> JsonValue:
    """Convert MongoDB Extended JSON (``$oid``, ``$date``) to plain Python types.

    Accepts documents copy-pasted from MongoDB Compass / Atlas / mongoexport.
    """
    if isinstance(obj, dict):
        if len(obj) == 1:
            if "$oid" in obj:
                return str(obj["$oid"])
            if "$date" in obj:
                return str(obj["$date"])
            if "$numberInt" in obj:
                return int(str(obj["$numberInt"]))
            if "$numberLong" in obj:
                return int(str(obj["$numberLong"]))
            if "$numberDouble" in obj:
                return float(str(obj["$numberDouble"]))
        return {k: normalize_mongo_extended_json(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [normalize_mongo_extended_json(item) for item in obj]
    return obj


class _PassThrough(BaseModel):
    """Typed where the pipeline depends on the shape; any other key is kept as sent."""

    model_config = ConfigDict(extra="allow", populate_by_name=True)


# ---------------------------------------------------------------------------
# Request
# ---------------------------------------------------------------------------


class LinkedEntity(_PassThrough):
    """One taxonomy concept the classifier linked an extracted entity to."""

    taxonomy: str | None = Field(
        None,
        description="Taxonomy of the linked concept. Only `esco` links are used.",
        examples=["esco"],
    )
    label: str | None = Field(
        None,
        description="Preferred label of the concept.",
        examples=["Python (computer programming)"],
    )
    uri: str | None = Field(
        None,
        description="Concept URI. The ESCO UUID is parsed from its last path segment.",
        examples=["http://data.europa.eu/esco/skill/5247a6ce-6ed0-4fb3-b121-758921dcc44e"],
    )
    similarity_score: float | None = Field(
        None,
        description="Classifier similarity. Filtered by `CLASSIFIED_LINKED_ENTITY_MIN_SIMILARITY` "
        "when set; the best-scoring link wins duplicates.",
        examples=[0.91],
    )


class ClassifiedEntity(_PassThrough):
    """One entity the classifier extracted from the job ad, with its taxonomy links."""

    entity_type: str | None = Field(
        None,
        description="Entity kind. `skill` links are ranked by LLM1; `occupation` links select "
        "the occupation-to-skill taxonomy menu. Other kinds are ignored unless listed in "
        "`CLASSIFIED_LINKED_ENTITY_TYPES`.",
        examples=["skill"],
    )
    linked_entities: list[LinkedEntity] = Field(
        default_factory=list, description="Taxonomy concepts linked to this entity."
    )


class Classification(_PassThrough):
    """Classifier output carried on the job document."""

    entities: list[ClassifiedEntity] = Field(
        default_factory=list, description="Extracted entities, each with its taxonomy links."
    )


_RANK_REQUEST_EXAMPLE: dict[str, Any] = {
    "_id": {"$oid": "6650c1f2a1b2c3d4e5f60718"},
    "job_id": "jid-1",
    "job_fingerprint": "fp-1",
    "title": "Software Engineer",
    "employer": "ACME",
    "description": "Build and maintain backend services in Python.",
    "requirements": "3 years of experience.",
    "city": "Nairobi",
    "classification": {
        "entities": [
            {
                "entity_type": "skill",
                "linked_entities": [
                    {
                        "taxonomy": "esco",
                        "label": "Python (computer programming)",
                        "uri": "http://data.europa.eu/esco/skill/5247a6ce-6ed0-4fb3-b121-758921dcc44e",
                        "similarity_score": 0.91,
                    }
                ],
            }
        ]
    },
}


class RankRequest(_PassThrough):
    """A classified job document, as stored in the classifier's `classified_jobs` collection.

    The fields below are the defaults the pipeline reads; deployments can point it at other
    field names (`CLASSIFIED_FIELD_*`, `CLASSIFIED_KEYS_*`), and it also falls back to
    `metadata.<field>`. Every other field (salary, location, dates, `translation`, scraper
    enrichment, …) is accepted and passed through unchanged.
    """

    model_config = ConfigDict(json_schema_extra={"examples": [_RANK_REQUEST_EXAMPLE]})

    id: str | int | None = Field(
        None,
        alias="_id",
        description="Source document id. Used as `source_classified_id`, and as the upsert key "
        "when the document has neither a job id nor a fingerprint. `{\"$oid\": …}` is accepted.",
    )
    job_id: str | int | None = Field(None, description="Job id (`CLASSIFIED_MONGO_FIELD_JOB_ID`).")
    job_fingerprint: str | None = Field(
        None, description="Listing fingerprint (`CLASSIFIED_KEYS_FINGERPRINT`)."
    )
    title: str | None = Field(None, description="Listing title.")
    employer: str | None = Field(None, description="Employer name.")
    description: str | None = Field(None, description="Full job description text.")
    requirements: str | None = Field(None, description="Requirements text.")
    language: str | None = Field(
        None,
        description="Language pack to rank against (`en`, `es`, or a locale such as `AR-es`). "
        "The `?language=` query parameter wins over this field.",
        examples=["en"],
    )
    classification: Classification | None = Field(
        None,
        description="Classifier output. Without it the job is still ranked, but LLM1 has no "
        "skills to rank and there is no occupation-skill menu.",
    )

    @model_validator(mode="before")
    @classmethod
    def _unwrap_extended_json(cls, data: JsonValue) -> JsonValue:
        return normalize_mongo_extended_json(data)

    def to_document(self) -> dict[str, Any]:
        """The document as the pipeline reads it: sent keys only, original names (``_id``)."""
        return self.model_dump(by_alias=True, exclude_unset=True)


# ---------------------------------------------------------------------------
# Response
# ---------------------------------------------------------------------------


class ClassifiedSkill(DomainModel):
    """One classifier ESCO skill link, deduplicated and resolved against ``skills.csv``."""

    label: str = Field(description="Classifier label.")
    uri: str = Field(description="ESCO skill URI.")
    esco_uuid: str | None = Field(default=None, description="ESCO skill UUID, lowercased.")
    similarity_score: float | None = Field(default=None, description="Classifier similarity score.")
    tabiya_skill_id: str | None = Field(
        default=None, description="Tabiya skill id, when `skills.csv` maps it."
    )


class ClassifiedOccupation(DomainModel):
    """One classifier ESCO occupation link, deduplicated and resolved against `occupations.csv`."""

    label: str = Field(description="Classifier label.")
    uri: str = Field(description="ESCO occupation URI.")
    esco_uuid: str | None = Field(default=None, description="ESCO occupation UUID, lowercased.")
    similarity_score: float | None = Field(default=None, description="Classifier similarity score.")
    tabiya_occupation_id: str | None = Field(
        default=None, description="Tabiya occupation id, when `occupations.csv` maps it."
    )


class SkillCounts(DomainModel):
    """Taxonomy skill counts for one occupation block, or summed across all blocks."""

    total: int = Field(description="Taxonomy skills listed.")
    essential: int = Field(description="Skills with relation type `essential`.")
    optional: int = Field(description="Skills with relation type `optional`.")
    unspecified: int = Field(description="Skills with no relation type.")
    relevant_total: int | None = Field(
        default=None,
        description="Skills the LLM3 relevance call kept. Present on an occupation block only in "
        "`RERANKER_LLM3_MODE=call`; in `occupation_to_skills.meta` always present, and 0 "
        "when no call ran.",
    )


class OccupationSkill(DomainModel):
    """One taxonomy skill row under an occupation block."""

    skill_id: str = Field(description="ESCO skill UUID.")
    tabiya_skill_id: str = Field(description="Tabiya skill id from the relations CSV.")
    label: str = Field(description="Skill label in the request's language pack.")
    uri: str = Field(description="ESCO skill URI.")
    relation_type: str = Field(
        description="`essential`, `optional`, or `unspecified` - the taxonomy relation."
    )
    signalling_value: str | None = Field(
        default=None, description="Relations-CSV signalling value, when the CSV has one."
    )
    signalling_label: str | None = Field(
        default=None,
        description="Relations-CSV signalling tier (`high`, `medium`, `low`), when present.",
    )
    llm_is_relevant: bool | None = Field(
        default=None,
        description="LLM3 relevance verdict. Present only in `RERANKER_LLM3_MODE=call`.",
    )


class OccupationSkillsBlock(DomainModel):
    """Taxonomy skills for one classified occupation."""

    occupation_label: str = Field(description="Classifier occupation label.")
    occupation_esco_uuid: str | None = Field(default=None, description="ESCO occupation UUID.")
    occupation_uri: str = Field(description="ESCO occupation URI.")
    tabiya_occupation_id: str | None = Field(
        default=None,
        description="Tabiya occupation id the skills come from. `None` when the classifier "
        "occupation did not resolve to an `occupations.csv` row (block has no skills).",
    )
    skill_counts: SkillCounts = Field(description="Counts over this block's `skills`.")
    skills: list[OccupationSkill] = Field(
        description="Taxonomy skills for the occupation, essential first, after "
        "`RERANKER_OCCUPATION_SKILLS_SIGNAL_INCLUDE`."
    )


class OccupationToSkillsMeta(DomainModel):
    """Totals across every occupation block."""

    occupation_count: int = Field(description="Number of occupation blocks.")
    skill_counts: SkillCounts = Field(description="Counts summed over every block.")


class OccupationToSkills(DomainModel):
    """Taxonomy skills of every classified occupation, with roll-up totals."""

    meta: OccupationToSkillsMeta = Field(description="Totals across all blocks.")
    items: list[OccupationSkillsBlock] = Field(
        description="One block per classifier occupation found in the taxonomy."
    )


class WorkActivity(DomainModel):
    """One ONET work activity LLM2 picked for the job."""

    id: str = Field(description="ONET work activity element id.", examples=["4.A.3.b.1"])
    name: str = Field(description="Work activity name (simplified label when available).")


class WorkActivities(DomainModel):
    """ONET work activities LLM2 picked for the job."""

    items: list[WorkActivity] = Field(description="Work activities LLM2 picked for the job.")


class RankedSkill(DomainModel):
    """One skill row under LLM1's essential/optional/discarded lists."""

    label: str = Field(description="Skill label as offered to LLM1.")
    uri: str | None = Field(default=None, description="ESCO skill URI.")
    esco_uuid: str | None = Field(default=None, description="ESCO skill UUID, lowercased.")
    tabiya_skill_id: str | None = Field(
        default=None, description="Tabiya skill id, when `skills.csv` maps it."
    )
    similarity_score: float | None = Field(
        default=None,
        description="Classifier similarity score. Only on `discarded` rows that have one.",
    )


class LlmClassifiedSkills(DomainModel):
    """LLM1's skill ranking: essential, optional, discarded, and unmatched labels."""

    essential: list[RankedSkill] = Field(description="Skills LLM1 ranked essential.")
    optional: list[RankedSkill] = Field(description="Skills LLM1 ranked optional.")
    discarded: list[RankedSkill] = Field(
        description="Classifier skills LLM1 ranked neither essential nor optional."
    )
    unmatched_essential: list[str] = Field(
        description="Essential labels LLM1 returned that match no candidate."
    )
    unmatched_optional: list[str] = Field(
        description="Optional labels LLM1 returned that match no candidate."
    )


class AttributeEstimateOut(DomainModel):
    """One persisted job-attribute estimate."""

    attribute_name: str = Field(
        description="Attribute from the job-attribute schema.", examples=["earnings_per_month"]
    )
    selected_level_id: str = Field(
        description="Level id LLM2 chose, from that attribute's levels.", examples=["earn_15k"]
    )
    confidence: str = Field(
        description="LLM2's confidence: `low`, `medium`, or `high`.", examples=["medium"]
    )
    reasoning: str = Field(description="LLM2's reasoning for the level.")


class LlmJobAttributes(DomainModel):
    """LLM2's job attributes: summary, per-attribute estimates, and a flat lookup map."""

    summary: str = Field(description="LLM2's one-paragraph summary of the job.")
    estimates: list[AttributeEstimateOut] = Field(
        description="One estimate per attribute in the language pack's job-attribute schema."
    )
    attributes: dict[str, str | bool] = Field(
        description="`attribute_name` -> selected level id (or flag), for direct lookup."
    )


class ClassifierMetadata(DomainModel):
    """Listing fields read from the source document (top level, then ``metadata``).

    Scraper enrichment fields (``province``, ``sector``, ``isco_major_group``, ``zqf_min``, …)
    are named fields below, populated only when the source document has them.
    """

    title: str | None = Field(
        default=None, description="Listing title (translated when preferred)."
    )
    employer: str | None = Field(default=None, description="Employer name.")
    category: str | None = Field(default=None, description="Listing category.")
    application_url: str | None = Field(default=None, description="Where to apply.")
    posted_date: str | None = Field(
        default=None, description="Posting date, as the source wrote it."
    )
    closing_date: str | None = Field(
        default=None,
        description="Closing date, as the source wrote it. Drives `is_active` in the batch.",
    )
    source_platform: str | None = Field(
        default=None, description="Job board the listing came from."
    )
    city: str | None = Field(
        default=None, description="City; a list in the source is joined with `, `."
    )
    salary: str | None = Field(default=None, description="Salary text.")
    employment_type: str | None = Field(default=None, description="Employment type text.")
    job_description: str | None = Field(
        default=None, description="Description text given to the LLMs."
    )
    requirements: str | None = Field(
        default=None, description="Requirements text given to the LLMs."
    )

    # Scraper/classifier enrichment fields (Kenya + Zambia post-processing). See
    # ``utils.scraper_enrichment_fields.SCRAPER_ENRICHMENT_FIELD_NAMES`` — this field list
    # must stay in sync with that tuple.
    province: str | None = Field(default=None, description="Province / admin region.")
    sector: str | None = Field(default=None, description="Sector, when the source classifies it.")
    domain: str | None = Field(default=None, description="Domain, when the source classifies it.")
    isco_major_group: str | None = Field(default=None, description="ISCO major group code.")
    isco_major_group_label: str | None = Field(default=None, description="ISCO major group label.")
    isco_sub_major_group: str | None = Field(default=None, description="ISCO sub-major group code.")
    isco_sub_major_group_label: str | None = Field(
        default=None, description="ISCO sub-major group label."
    )
    is_priority_sector: bool | None = Field(
        default=None, description="Whether the source flagged this as a priority sector."
    )
    zqf_min: int | None = Field(
        default=None, description="Minimum Zambia Qualifications Framework level."
    )
    zqf_max: int | None = Field(
        default=None, description="Maximum Zambia Qualifications Framework level."
    )
    zqf_min_label: str | None = Field(default=None, description="Label of `zqf_min`.")
    zqf_max_label: str | None = Field(default=None, description="Label of `zqf_max`.")


class LlmRerankerMeta(DomainModel):
    """Run metadata: which schema version and which models produced this ranked document."""

    schema_version: str = Field(description="Ranked-document schema version.", examples=["33"])
    llm_provider: str = Field(description="Provider alias that served the LLM calls.")
    skill_ranker_model: str = Field(
        description="Model that ranked the skills: the LLM, or the decision model."
    )
    occupation_skills_relevance_model: str = Field(
        description="Model configured for LLM3. Recorded whether or not the call ran - see "
        "`llm3_outcome` on the response."
    )
    job_attributes_model: str = Field(description="Model behind LLM2.")
    classified_linked_entity_types: list[str] = Field(
        description="Entity types read from `classification.entities`."
    )


class RankedJobDocument(DomainModel):
    """The ranked job - the document the batch upserts into the target collection,
    minus the job embedding, which only the batch computes."""

    job_id: str | int | None = Field(description="Job id from the source document.")
    job_fingerprint: str | None = Field(description="Listing fingerprint from the source document.")
    is_active: bool = Field(description="Always true on ranking; the batch later syncs it.")
    processed_at: datetime = Field(description="When the job was ranked (UTC).")
    source_classified_id: str | int | None = Field(description="`_id` of the source document.")
    classified_skills: list[ClassifiedSkill] = Field(
        description="Classifier ESCO skill links, deduplicated."
    )
    classified_occupations: list[ClassifiedOccupation] = Field(
        description="Classifier ESCO occupation links, deduplicated."
    )
    occupation_to_skills: OccupationToSkills = Field(
        description="Taxonomy skills of each classified occupation."
    )
    work_activity: WorkActivities = Field(description="ONET work activities from LLM2.")
    skill_groups_origin_uuids: list[str] = Field(
        description="Skill-group ids derived from the essential and optional skills."
    )
    llm_classified_skills: LlmClassifiedSkills = Field(description="LLM1's skill ranking.")
    llm_job_attributes: LlmJobAttributes = Field(description="LLM2's job attributes.")
    classifier_metadata: ClassifierMetadata = Field(
        description="Listing fields copied from the source document."
    )
    location_keys: list[str] = Field(
        description="Standardised location keys of the listing's city and province (the matching "
        "service's location filter).",
        examples=[["nairobi", "remote"]],
    )
    llm_reranker_meta: LlmRerankerMeta = Field(
        description="Schema version and the models that produced the document."
    )

    @field_serializer("processed_at", when_used="json")
    def _processed_at_iso(self, value: datetime) -> str:
        # ``+00:00`` as the dict response always wrote it, not pydantic's ``Z``.
        return value.isoformat()


class RankResponse(BaseModel):
    """The ``POST /rank`` response: the ranked job, step timings, and which LLM steps ran."""

    ranked_document: RankedJobDocument | None = Field(
        description="The ranked job, or null if LLM2 produced no job attributes (nothing to rank)."
    )
    timings: dict[str, float] = Field(
        description="Wall-clock seconds per step that ran: `taxonomy_s`, `llm1_s`, `llm2_s`, "
        "`llm3_s` (only when the LLM3 call ran), and `total_s`.",
        examples=[{"taxonomy_s": 0.004, "llm1_s": 2.1, "llm2_s": 3.4, "total_s": 5.6}],
    )
    ran_llm1: bool = Field(
        description="LLM1 (skill ranker) was called — false when the job has no ESCO skill links."
    )
    ran_llm2: bool = Field(description="LLM2 (job attributes) was called.")
    ran_llm3: bool = Field(
        description="The standalone LLM3 relevance call was made. Only possible with "
        "`RERANKER_LLM3_MODE=call`; in the default `fold` mode the menu goes to LLM1 instead."
    )
    llm3_outcome: Llm3Outcome = Field(
        description="What the LLM3 step did: `disabled` (`RERANKER_ENABLE_LLM3=0`), `no_menu` "
        "(no occupation skills), `menu_filtered_out` (`RERANKER_LLM3_*` filters emptied it), "
        "`folded` (menu added to LLM1's candidates), or `called` (LLM3 call ran)."
    )

    @classmethod
    def from_job_result(cls, result: JobResult) -> RankResponse:
        return cls(
            ranked_document=(
                RankedJobDocument.model_validate(result.ranked_document)
                if result.ranked_document is not None
                else None
            ),
            timings=result.timings,
            ran_llm1=result.ran_llm1,
            ran_llm2=result.ran_llm2,
            ran_llm3=result.ran_llm3,
            llm3_outcome=result.llm3_outcome,
        )


class ExperienceDetails(BaseModel):
    """The jobseeker's experience whose candidate skills are ranked."""

    title: str = Field(min_length=1, description="Experience title, as the jobseeker gave it.")
    company: str | None = Field(default=None, description="Company or organisation, if any.")
    work_type: str | None = Field(
        default=None,
        description="Kind of work, e.g. `Formal sector/Wage employment`, `Unpaid other`.",
    )
    responsibilities: list[str] = Field(
        default_factory=list, description="What the jobseeker did, in their own words."
    )


class SkillCandidate(BaseModel):
    """One candidate skill, e.g. a classifier match. The caller's taxonomy is used as-is."""

    id: str = Field(min_length=1, description="Caller's skill id, returned in `ranked_ids`.")
    label: str = Field(min_length=1, description="Skill preferred label.")
    description: str = Field(default="", description="Skill description, shown to the model.")
    score: float | None = Field(
        default=None, description="Caller's similarity score. Not shown to the model."
    )


class RankSkillsRequest(BaseModel):
    """The ``POST /rank/skills`` body: one experience and its candidate skills."""

    experience: ExperienceDetails = Field(description="The experience to rank skills for.")
    candidates: list[SkillCandidate] = Field(
        min_length=1, max_length=200, description="Candidate skills; ids must be unique."
    )
    max_skills: int = Field(
        default=5, ge=1, le=50, description="Most skills to return in `ranked_ids`."
    )
    language: str | None = Field(
        default=None,
        description="Language pack (`en`, `es`, ...); the `language` query parameter wins.",
    )

    @model_validator(mode="after")
    def _unique_candidate_ids(self) -> RankSkillsRequest:
        ids = [c.id for c in self.candidates]
        if len(set(ids)) != len(ids):
            raise ValueError("candidate ids must be unique")
        return self

    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                {
                    "experience": {
                        "title": "Baker",
                        "company": "Mama's Bakery",
                        "work_type": "SELF_EMPLOYMENT",
                        "responsibilities": ["I bake bread", "I sell bread at the market"],
                    },
                    "candidates": [
                        {"id": "a1", "label": "bake goods", "description": "...", "score": 0.82},
                        {"id": "b2", "label": "sell products", "description": "...", "score": 0.77},
                    ],
                    "max_skills": 5,
                }
            ]
        }
    )


class RankSkillsResponse(BaseModel):
    """The ``POST /rank/skills`` response."""

    ranked_ids: list[str] = Field(
        description="Ids of the skills the experience shows, best first, at most `max_skills`."
    )
    discarded_ids: list[str] = Field(description="Every other candidate id, in request order.")
    timings: dict[str, float] = Field(
        description="Wall-clock seconds: `llm_s` and `total_s`.",
        examples=[{"llm_s": 1.4, "total_s": 1.4}],
    )
    model: str = Field(description="Model that ranked the skills.", examples=["gemini-2.5-flash"])


class HealthResponse(BaseModel):
    """The ``GET /health`` response: readiness and which language packs are loaded."""

    status: str = Field(description="Always `ok` once the process answers.", examples=["ok"])
    taxonomy_loaded: bool = Field(description="The default language's taxonomy is loaded.")
    default_language: str = Field(description="Language used when a request names none.")
    supported_languages: list[str] = Field(description="Language packs this image ships.")
    loaded_languages: list[str] = Field(
        description="Language packs loaded so far; others load on their first request."
    )

    @classmethod
    def from_status(cls, status: HealthStatus) -> HealthResponse:
        return cls(
            status="ok",
            taxonomy_loaded=status.taxonomy_loaded,
            default_language=status.default_language,
            supported_languages=status.supported_languages,
            loaded_languages=status.loaded_languages,
        )
