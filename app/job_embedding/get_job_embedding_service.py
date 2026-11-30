"""Builds the job embedding service; ``get_job_embedding_service`` is the API's dependency provider."""

from __future__ import annotations

import threading

from app.config import get_settings
from app.job_embedding.gemini_client import GeminiEmbeddingClient
from app.job_embedding.service import JobEmbeddingService
from app.job_embedding.whitening_repository import WhiteningArtifactRepository

_job_embedding_service_singleton: JobEmbeddingService | None = None
_job_embedding_service_lock = threading.Lock()


def get_job_embedding_service() -> JobEmbeddingService:
    """The process-wide embedding service, built on first use.

    Building it never fails: without ``GEMINI_API_KEY`` it has no client and ``POST /embed`` answers 503.
    """
    global _job_embedding_service_singleton  # pylint: disable=global-statement

    if _job_embedding_service_singleton is None:
        with _job_embedding_service_lock:
            if _job_embedding_service_singleton is None:
                settings = get_settings()
                _job_embedding_service_singleton = JobEmbeddingService(
                    settings,
                    GeminiEmbeddingClient.from_settings(settings),
                    WhiteningArtifactRepository(),
                )
    return _job_embedding_service_singleton


def reset_job_embedding_service() -> None:
    """Forget the singleton (tests)."""
    global _job_embedding_service_singleton  # pylint: disable=global-statement

    with _job_embedding_service_lock:
        _job_embedding_service_singleton = None
