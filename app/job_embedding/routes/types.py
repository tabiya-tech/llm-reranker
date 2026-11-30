"""Request and response of ``POST /embed``."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class EmbedRequest(BaseModel):
    """A ranked job document, as ``POST /rank`` returns it in ``ranked_document``.

    Only ``llm_classified_skills`` is read; any other key is accepted and ignored, so the document can be
    sent as it is.
    """

    model_config = ConfigDict(extra="allow")

    llm_classified_skills: dict[str, Any] | None = Field(
        None,
        description="The ranked skills of the job: `essential` and `optional` lists of `{label, ...}`. "
        "Their labels are the text that is embedded.",
        examples=[
            {"essential": [{"label": "bake goods"}], "optional": [{"label": "sell products"}]}
        ],
    )


class EmbedResponse(BaseModel):
    """The embedding of one ranked job, to be stored on its `ranked_jobs` document."""

    job_embedding: list[float] = Field(
        description="The vector to store as `job_embedding`: L2-normalised, and whitened only when "
        "`RERANKER_CONCAT_WHITENING_ENABLED` is on (then `llm_reranker_meta.embedding.whitening.enabled` is true)."
    )
    raw_embedding: list[float] | None = Field(
        None, description="The vector before whitening. Present only when whitening is on."
    )
    llm_reranker_meta: dict[str, Any] = Field(
        description="`{embedding: {model, dim, source, loaded_at, whitening?}}`: how the vector was made. "
        "Merge it into the document's `llm_reranker_meta`."
    )
