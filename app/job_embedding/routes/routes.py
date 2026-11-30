"""``POST /embed``."""

from __future__ import annotations

import logging
from typing import Annotated

from fastapi import APIRouter, Depends, FastAPI, HTTPException

from app.constants.errors import error_response_doc
from app.job_embedding.get_job_embedding_service import get_job_embedding_service
from app.job_embedding.routes.types import EmbedRequest, EmbedResponse
from app.job_embedding.service import JobEmbeddingService

logger = logging.getLogger(__name__)

router = APIRouter()


def add_job_embedding_routes(app: FastAPI) -> None:
    """Register ``POST /embed``."""
    app.include_router(router)


@router.post(
    "/embed",
    response_model=EmbedResponse,
    responses={
        422: error_response_doc(
            "The body is not a ranked job document (see `detail`).",
            "body.llm_classified_skills: Input should be a valid dictionary",
        ),
        503: error_response_doc(
            "The embedding is switched off, has no `GEMINI_API_KEY`, or the embedding call failed.",
            "Job embedding unavailable.",
        ),
    },
)
def embed_job(
    body: EmbedRequest,
    service: Annotated[JobEmbeddingService, Depends(get_job_embedding_service)],
) -> EmbedResponse:
    """Embed one ranked job: send the `ranked_document` of `POST /rank` as the JSON body.

    The text is the job's essential and optional skill labels, the same text the batch embeds. A plain
    `def`: FastAPI runs it in the threadpool, so the blocking embedding call does not hold up the event loop.
    """
    # Only what the embedding reads: a document that already carries a `job_embedding` must not pass the check below.
    skills = body.llm_classified_skills
    try:
        payload = service.attach(
            {"llm_classified_skills": skills.model_dump() if skills is not None else None}
        )
    except Exception:
        # Only reached with RERANKER_FAIL_ON_JOB_EMBEDDING_ERROR on: attach() re-raises instead of logging.
        logger.exception("job embedding failed")
        raise HTTPException(status_code=503, detail="Job embedding unavailable.") from None
    if "job_embedding" not in payload:
        # attach() logs why (switched off, no key, or the call failed) and returns the document as it was.
        raise HTTPException(status_code=503, detail="Job embedding unavailable.")
    return EmbedResponse(
        job_embedding=payload["job_embedding"],
        raw_embedding=payload.get("raw_embedding"),
        llm_reranker_meta=payload["llm_reranker_meta"],
    )
